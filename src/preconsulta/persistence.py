"""Local NoSQL document persistence (TinyDB) for pre-consultation sessions and physician reviews."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid

from tinydb import Query, TinyDB

from preconsulta.config import DATA_PROCESSED_DIR, NOSQL_DB_PATH


class SessionStore:
    """TinyDB NoSQL document store for persisting sessions and HITL physician reviews."""

    def __init__(self, db_path: Path = NOSQL_DB_PATH) -> None:
        self.db_path = db_path
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        self.db = TinyDB(str(db_path), ensure_ascii=False, indent=2)
        self.sessions = self.db.table("preconsultas")

    def save_session(
        self,
        patient_id: str,
        intake: dict[str, Any],
        validation: dict[str, Any],
        ml_result: dict[str, Any] | None,
        rag_result: dict[str, Any] | None,
        summary: dict[str, Any] | None,
        verification: dict[str, Any] | None,
        trace_steps: list[str],
        session_id: str | None = None,
    ) -> str:
        """Insert or update a pre-consultation session document and return its `session_id`."""
        sid = session_id or f"SES-{uuid.uuid4().hex[:8].upper()}"
        doc = {
            "session_id": sid,
            "patient_id": patient_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "intake": intake,
            "validation": validation,
            "ml_result": ml_result,
            "rag_result": rag_result,
            "summary": summary,
            "verification": verification,
            "trace_steps": trace_steps,
            "physician_review": {
                "status": "pendiente",
                "comment": "",
                "updated_at": None,
            },
        }
        q = Query()
        if self.sessions.contains(q.session_id == sid):
            self.sessions.update(doc, q.session_id == sid)
        else:
            self.sessions.insert(doc)
        return sid

    def update_physician_review(
        self,
        session_id: str,
        status: str,
        comment: str = "",
    ) -> bool:
        """Update the physician Human-in-the-Loop review status for a session."""
        q = Query()
        updated = self.sessions.update(
            {
                "physician_review": {
                    "status": status,
                    "comment": comment,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            },
            q.session_id == session_id,
        )
        return len(updated) > 0

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Retrieve a single session by `session_id`."""
        q = Query()
        return self.sessions.get(q.session_id == session_id)

    def list_sessions_by_patient(self, patient_id: str) -> list[dict[str, Any]]:
        """List all sessions for a given `patient_id`, newest first."""
        q = Query()
        docs = self.sessions.search(q.patient_id == patient_id)
        return sorted(docs, key=lambda d: d.get("created_at", ""), reverse=True)

    def list_recent_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        """List the most recent pre-consultation sessions."""
        docs = self.sessions.all()
        docs.sort(key=lambda d: d.get("created_at", ""), reverse=True)
        return docs[:limit]
