"""RAG service over simulated clinical notes using ChromaDB + SentenceTransformers.

Key guarantees:
- Strict patient isolation via metadata filter `where={"patient_id": patient_id}`
  plus defensive post-filter check.
- Preserves `note_id`, `date`, `note_type`, `patient_id`, and cosine similarity `score`.
- Separates retrieved notes (`score >= threshold`) from discarded notes (`score < threshold`).
- Explicitly handles `insufficient` (notes below threshold) and `no_history` (0 notes).

CLI usage:
    make index
    uv run python -m preconsulta.rag_service
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from preconsulta.config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    get_rag_threshold,
)
from preconsulta.data_utils import get_notes_path
from preconsulta.schemas import (
    ClinicalNoteHit,
    ClinicalNotesCorpus,
    RAGRetrievalResult,
)


class ClinicalRAGService:
    """Semantic retriever for clinical notes strictly scoped to a single `patient_id`."""

    def __init__(
        self,
        persist_dir: Path = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.model_name = model_name
        self._embedder: SentenceTransformer | None = None
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            try:
                self._embedder = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._embedder = SentenceTransformer(self.model_name)
        return self._embedder

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.embedder.encode(texts, normalize_embeddings=True)
        return [vec.tolist() for vec in vectors]

    def rebuild_index(self, notes_path: Path | None = None) -> int:
        """Rebuild the ChromaDB collection from scratch using the latest `clinical_notes.json`."""
        resolved_path = notes_path or get_notes_path()
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"Clinical notes not found at {resolved_path}. Run `make data-unzip` or `make data` first."
            )

        raw = json.loads(resolved_path.read_text(encoding="utf-8"))
        corpus = ClinicalNotesCorpus.model_validate(raw)
        notes = corpus.notes

        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass

        self._collection = self._client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        if not notes:
            return 0

        ids = [n.note_id for n in notes]
        documents = [f"{n.note_type}. {n.text}" for n in notes]
        metadatas: list[dict[str, Any]] = [
            {
                "note_id": n.note_id,
                "patient_id": n.patient_id,
                "date": n.date,
                "note_type": n.note_type,
                "raw_text": n.text,
            }
            for n in notes
        ]
        embeddings = self._embed(documents)

        self._collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(notes)

    def count_patient_notes(self, patient_id: str) -> int:
        """Return total number of indexed notes belonging to `patient_id`."""
        res = self._collection.get(where={"patient_id": patient_id}, include=[])
        return len(res.get("ids", []))

    def retrieve(
        self,
        patient_id: str,
        query: str,
        threshold: float | None = None,
        top_k: int = 10,
        queries_tried: list[str] | None = None,
    ) -> RAGRetrievalResult:
        """Retrieve relevant clinical notes strictly for `patient_id`."""
        thr = threshold if threshold is not None else get_rag_threshold()
        tried = list(queries_tried or [query])
        total_notes = self.count_patient_notes(patient_id)

        if total_notes == 0:
            return RAGRetrievalResult(
                patient_id=patient_id,
                query_used=query,
                queries_tried=tried,
                threshold=thr,
                total_patient_notes=0,
                retrieved_notes=[],
                discarded_notes=[],
                evidence_status="no_history",
            )

        n_results = min(top_k, total_notes)
        q_emb = self._embed([query])
        results = self._collection.query(
            query_embeddings=q_emb,
            n_results=n_results,
            where={"patient_id": patient_id},
            include=["metadatas", "distances", "documents"],
        )

        metas = results["metadatas"][0] if results.get("metadatas") else []
        dists = results["distances"][0] if results.get("distances") else []

        retrieved: list[ClinicalNoteHit] = []
        discarded: list[ClinicalNoteHit] = []

        for meta, dist in zip(metas, dists):
            # Defensive post-filter check for strict patient isolation
            if meta["patient_id"] != patient_id:
                continue
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            hit = ClinicalNoteHit(
                note_id=meta["note_id"],
                patient_id=meta["patient_id"],
                date=meta["date"],
                note_type=meta["note_type"],
                text=meta["raw_text"],
                score=round(similarity, 4),
            )
            if similarity >= thr:
                retrieved.append(hit)
            else:
                discarded.append(hit)

        retrieved.sort(key=lambda h: h.score, reverse=True)
        discarded.sort(key=lambda h: h.score, reverse=True)

        status = "sufficient" if retrieved else "insufficient"
        return RAGRetrievalResult(
            patient_id=patient_id,
            query_used=query,
            queries_tried=tried,
            threshold=thr,
            total_patient_notes=total_notes,
            retrieved_notes=retrieved,
            discarded_notes=discarded,
            evidence_status=status,
        )


_RAG_SERVICE_SINGLETON: ClinicalRAGService | None = None


def get_rag_service() -> ClinicalRAGService:
    """Return a cached singleton of `ClinicalRAGService`."""
    global _RAG_SERVICE_SINGLETON
    if _RAG_SERVICE_SINGLETON is None:
        _RAG_SERVICE_SINGLETON = ClinicalRAGService()
    return _RAG_SERVICE_SINGLETON


def main() -> None:
    service = ClinicalRAGService()
    count = service.rebuild_index()
    print(f"ChromaDB index rebuilt at: {CHROMA_DIR} ({count} notes indexed)")


if __name__ == "__main__":
    main()
