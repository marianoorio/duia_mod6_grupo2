"""LangChain @tool wrappers invoked by the LangGraph pre-consultation workflow."""

from __future__ import annotations

from langchain_core.tools import tool

from preconsulta.ml_service import get_ml_service
from preconsulta.rag_service import get_rag_service
from preconsulta.schemas import PatientIntake, validate_patient_intake


@tool("validate_patient_data")
def validate_patient_data_tool(intake_json: str) -> str:
    """Validate physiological ranges, detect decimal typos (e.g., 3.76 -> 37.6 °C), and list missing fields."""
    intake = PatientIntake.model_validate_json(intake_json)
    result = validate_patient_intake(intake)
    return result.model_dump_json()


@tool("predict_pneumonia_risk")
def predict_pneumonia_risk_tool(intake_json: str, adapter_name: str | None = None) -> str:
    """Run the selected ML pneumonia predictor adapter and compute local feature attributions."""
    intake = PatientIntake.model_validate_json(intake_json)
    ml = get_ml_service(adapter_name)
    result = ml.predict_intake(intake)
    return result.model_dump_json()


@tool("search_patient_history")
def search_patient_history_tool(
    patient_id: str,
    query: str,
    threshold: float | None = None,
) -> str:
    """Retrieve relevant clinical notes from ChromaDB strictly scoped to `patient_id`."""
    rag = get_rag_service()
    result = rag.retrieve(patient_id=patient_id, query=query, threshold=threshold)
    return result.model_dump_json()
