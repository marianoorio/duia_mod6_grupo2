"""Public schema exports grouped by domain."""

from preconsulta.schemas.clinical import (
    BASE_FEATURE_COLUMNS,
    FEATURE_LABELS,
    ClinicalNoteHit,
    MLPredictionResult,
    RAGRetrievalResult,
    ShapContribution,
    SurrogateRuleHit,
)
from preconsulta.schemas.data_config import DataGenerationConfig
from preconsulta.schemas.patient import (
    ChatExtractionUpdate,
    ClinicalNoteRecord,
    ClinicalNotesCorpus,
    PatientIntake,
    SimulatedPatient,
)
from preconsulta.schemas.summary import (
    CitationVerificationResult,
    ClinicalSummary,
    SummarySentence,
)
from preconsulta.schemas.validation import (
    CLINICAL_RANGES,
    ValidationIssue,
    ValidationResult,
    validate_numeric_field,
    validate_patient_intake,
)

__all__ = [
    "BASE_FEATURE_COLUMNS",
    "CLINICAL_RANGES",
    "ChatExtractionUpdate",
    "CitationVerificationResult",
    "ClinicalNoteHit",
    "ClinicalNoteRecord",
    "ClinicalNotesCorpus",
    "ClinicalSummary",
    "DataGenerationConfig",
    "FEATURE_LABELS",
    "MLPredictionResult",
    "PatientIntake",
    "RAGRetrievalResult",
    "ShapContribution",
    "SimulatedPatient",
    "SummarySentence",
    "SurrogateRuleHit",
    "ValidationIssue",
    "ValidationResult",
    "validate_numeric_field",
    "validate_patient_intake",
]
