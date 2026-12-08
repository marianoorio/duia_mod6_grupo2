"""Patient intake, simulated EHR corpus, and chat extraction schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class PatientIntake(BaseModel):
    """Patient data collected prior to the medical consultation."""

    patient_id: str = Field(..., description="Unique patient identifier (e.g., P-0217)")
    name: str = Field(default="Simulated patient", description="Simulated patient display name")
    sex: Literal["F", "M"] = Field(default="F", description="Recorded biological sex")
    chief_complaint: str = Field(..., description="Chief complaint in the patient's own words")

    # Numeric clinical variables (may be None before validation)
    temperature: float | None = Field(default=None, description="Body temperature in °C")
    spo2: float | None = Field(default=None, description="Oxygen saturation SpO2 in %")
    respiratory_rate: float | None = Field(default=None, description="Respiratory rate in breaths/min (rpm)")
    heart_rate: float | None = Field(default=None, description="Heart rate in beats/min (lpm)")
    age: int | None = Field(default=None, description="Age in years")

    # Declared symptoms and medical history flags
    productive_cough: bool = Field(default=False, description="Productive cough (with phlegm)")
    dyspnea: bool = Field(default=False, description="Shortness of breath (dyspnea)")
    pleuritic_pain: bool = Field(default=False, description="Pleuritic chest pain on inspiration")
    copd: bool = Field(default=False, description="Declared history of COPD (EPOC)")

    # Additional contextual information
    symptoms_text: str = Field(default="", description="Brief symptom description")
    chronic_conditions: str = Field(default="Ninguna", description="Declared chronic conditions")
    medications: str = Field(default="Ninguna", description="Current regular medication")
    allergies: str | None = Field(default=None, description="Drug allergies (None = unknown / missing)")


class ClinicalNoteRecord(BaseModel):
    """Simulated clinical note stored in the patient EHR corpus."""

    note_id: str
    patient_id: str
    date: str
    note_type: str
    text: str


class SimulatedPatient(BaseModel):
    """Simulated patient profile in the EHR catalog."""

    patient_id: str
    name: str
    age: int
    sex: Literal["F", "M"]
    case_description: str


class ClinicalNotesCorpus(BaseModel):
    """Validated corpus of simulated patients and their clinical notes."""

    patients: list[SimulatedPatient]
    notes: list[ClinicalNoteRecord]


class ChatExtractionUpdate(BaseModel):
    """Structured extraction output from free-text patient messages in Chat mode."""

    chief_complaint: str | None = None
    symptoms_text: str | None = None
    sex: Literal["F", "M"] | None = None
    temperature: float | None = None
    spo2: float | None = None
    respiratory_rate: float | None = None
    heart_rate: float | None = None
    age: int | None = None
    productive_cough: bool | None = None
    dyspnea: bool | None = None
    pleuritic_pain: bool | None = None
    copd: bool | None = None
    chronic_conditions: str | None = None
    medications: str | None = None
    allergies: str | None = None
    allergies_unknown: bool = False
    heart_rate_unavailable: bool = False
    reply_to_patient: str = Field(
        ...,
        description="Brief, empathetic reply in Argentine/neutral Spanish asking ONE follow-up question or requesting correction of an out-of-range value. Never diagnose.",
    )
    collection_complete: bool = Field(
        default=False,
        description="True when the patient has provided available details or confirmed submission",
    )
