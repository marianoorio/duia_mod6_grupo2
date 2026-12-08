"""ML prediction, explainability (SHAP / surrogate), and RAG retrieval schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from preconsulta.schemas.patient import ClinicalNoteRecord

BASE_FEATURE_COLUMNS = [
    "temperature",
    "spo2",
    "respiratory_rate",
    "heart_rate",
    "age",
    "productive_cough",
    "dyspnea",
    "pleuritic_pain",
    "copd",
]

# UI display metadata for clinical features (Spanish labels for Argentine clinical UI)
FEATURE_LABELS: dict[str, dict[str, Any]] = {
    "temperature": {"label": "Temperatura", "unit": "°C", "bool": False, "min": 35.0, "max": 41.0, "step": 0.1},
    "spo2": {"label": "Saturación SpO₂", "unit": "%", "bool": False, "min": 80, "max": 100, "step": 1},
    "respiratory_rate": {"label": "Frec. respiratoria", "unit": "rpm", "bool": False, "min": 10, "max": 40, "step": 1},
    "heart_rate": {"label": "Frec. cardíaca", "unit": "lpm", "bool": False, "min": 50, "max": 140, "step": 1},
    "age": {"label": "Edad", "unit": "años", "bool": False, "min": 18, "max": 95, "step": 1},
    "productive_cough": {"label": "Tos productiva", "unit": "", "bool": True},
    "dyspnea": {"label": "Disnea (falta de aire)", "unit": "", "bool": True},
    "pleuritic_pain": {"label": "Dolor pleurítico", "unit": "", "bool": True},
    "copd": {"label": "Antecedente de EPOC", "unit": "", "bool": True},
    # Derived feature (Feature Engineering)
    "symptom_score": {"label": "Carga sintomática (0–3)", "unit": "pts", "bool": False},
}


class ShapContribution(BaseModel):
    """Local SHAP contribution for a single clinical feature."""

    feature: str
    label: str
    value: float | bool | None
    missing: bool = False
    shap_value: float


class SurrogateRuleHit(BaseModel):
    """Interpretable decision-tree surrogate rule activated for this patient."""

    conditions: list[str]
    predicted_label: str
    leaf_probability: float
    leaf_samples: int
    tree_fidelity: float


class MLPredictionResult(BaseModel):
    """Structured output of the HistGradientBoosting classifier + local explainability."""

    model_name: str
    probability: float
    threshold: float
    above_threshold: bool
    base_probability: float
    shap_contributions: list[ShapContribution] = Field(default_factory=list)
    top_factors: list[ShapContribution] = Field(default_factory=list)
    surrogate_rule: SurrogateRuleHit | None = None
    missing_model_features: list[str] = Field(default_factory=list)


class ClinicalNoteHit(ClinicalNoteRecord):
    """Clinical note retrieved (or discarded below threshold) from ChromaDB."""

    score: float


class RAGRetrievalResult(BaseModel):
    """Complete result of patient-restricted semantic history retrieval."""

    patient_id: str
    query_used: str
    queries_tried: list[str] = Field(default_factory=list)
    threshold: float
    total_patient_notes: int
    retrieved_notes: list[ClinicalNoteHit] = Field(default_factory=list)
    discarded_notes: list[ClinicalNoteHit] = Field(default_factory=list)
    evidence_status: Literal["sufficient", "insufficient", "no_history"]
