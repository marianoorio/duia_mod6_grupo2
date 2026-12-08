"""Clinical summary and Reflection citation-verification schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SummarySentence(BaseModel):
    """Source-attributed sentence in the LLM-generated clinical summary."""

    text: str = Field(..., description="Concise clinical sentence in Spanish, without definitive diagnosis")
    sources: list[str] = Field(
        ...,
        description="Source tags: 'P' (Patient), 'M' (ML classifier), 'H' (History with no results), or exact note ID 'N-YYYY-XXXX'",
    )
    inference: bool = Field(
        default=False,
        description="True only when combining two or more distinct sources (e.g., current symptom + prior note)",
    )


class ClinicalSummary(BaseModel):
    """Structured summary for physician review."""

    sentences: list[SummarySentence] = Field(
        ...,
        description="Sentences in Spanish distinguishing patient statements, ML output, and retrieved history",
    )
    pending_confirmations: list[str] = Field(
        default_factory=list,
        description="Explicit list in Spanish of missing data, pending items, or clinical confirmations",
    )
    academic_disclaimer: str = Field(
        default="Resumen de apoyo previo a la consulta generado por IA con historias clínicas simuladas. No constituye un diagnóstico médico.",
        description="Explicit disclaimer stating this is not a medical diagnosis",
    )


class CitationVerificationResult(BaseModel):
    """Result of automated citation and faithfulness verification (Reflection node)."""

    passed: bool
    issues: list[str] = Field(default_factory=list)
    total_sentences: int = 0
    sentences_with_source: int = 0
    cited_note_ids: list[str] = Field(default_factory=list)
    invalid_note_ids: list[str] = Field(default_factory=list)
    ml_probability_reproduced: bool = False
    missing_items_covered: bool = False
    no_diagnosis_claim: bool = True
