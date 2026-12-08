"""Quick test presets and persistent wizard/workflow session-state helpers."""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

from app.components.state_machine import render_state_machine
from preconsulta.config import get_groq_api_key
from preconsulta.graph import run_preconsulta, stream_preconsulta
from preconsulta.schemas import PatientIntake, SimulatedPatient

QUICK_PRESETS: dict[str, dict[str, Any]] = {
    "P-0217 · Caso típico con antecedentes pertinentes": {
        "patient_id": "P-0217",
        "chief_complaint": "Tos con flema, fiebre alta y dolor en el pecho hace 5 días",
        "temperature": 38.9,
        "spo2": 91.0,
        "respiratory_rate": 26.0,
        "heart_rate": 104.0,
        "productive_cough": True,
        "dyspnea": True,
        "pleuritic_pain": True,
        "copd": True,
        "symptoms_text": "Tos productiva, fiebre 38.9 °C, falta de aire y dolor torácico derecho al inspirar.",
        "chronic_conditions": "EPOC",
        "medications": "Tiotropio inhalado diario",
        "allergies": "",
        "chat_seed": "Hola, hace 5 días tengo tos con flema, fiebre de 38.9 °C, falta de aire y dolor en el pecho al respirar. Tengo EPOC y uso tiotropio.",
    },
    "P-0388 · Dato faltante (FC) y sin antecedentes": {
        "patient_id": "P-0388",
        "chief_complaint": "Tos seca y febrícula hace 3 días",
        "temperature": 37.6,
        "spo2": 97.0,
        "respiratory_rate": 18.0,
        "heart_rate": None,
        "productive_cough": False,
        "dyspnea": False,
        "pleuritic_pain": False,
        "copd": False,
        "symptoms_text": "Tos seca leve, febrícula y dolor de garganta.",
        "chronic_conditions": "Ninguna",
        "medications": "Ninguna",
        "allergies": "No sé",
        "chat_seed": "Hola, hace 3 días tengo tos seca, febrícula de 37.6 °C y dolor de garganta. Saturación 97%, frecuencia respiratoria 18. No me medí el pulso y no sé si tengo alergias.",
    },
    "P-0415 · Evidencia insuficiente en cuadro de riesgo alto": {
        "patient_id": "P-0415",
        "chief_complaint": "Fiebre de 38,7 °C, tos con flema y falta de aire hace 4 días",
        "temperature": 38.7,
        "spo2": 92.0,
        "respiratory_rate": 24.0,
        "heart_rate": 98.0,
        "productive_cough": True,
        "dyspnea": True,
        "pleuritic_pain": False,
        "copd": False,
        "symptoms_text": "Fiebre alta, tos productiva y disnea progresiva al caminar.",
        "chronic_conditions": "Ninguna",
        "medications": "Ninguna",
        "allergies": "Ninguna",
        "chat_seed": "Hola, tengo fiebre de 38.7 °C, tos con flema y falta de aire hace 4 días. SpO2 92%, 24 respiraciones por minuto y 98 de pulso.",
    },
    "P-0217 · Restricción incumplida (signos vitales fuera de rango)": {
        "patient_id": "P-0217",
        "chief_complaint": "Fiebre y tos",
        "temperature": 3.76,
        "spo2": 150.0,
        "respiratory_rate": 22.0,
        "heart_rate": 92.0,
        "productive_cough": True,
        "dyspnea": False,
        "pleuritic_pain": False,
        "copd": True,
        "symptoms_text": "Error de coma decimal en temperatura (3.76) y SpO2 imposible (150%).",
        "chronic_conditions": "EPOC",
        "medications": "Tiotropio",
        "allergies": "Ninguna",
        "chat_seed": "Hola, tengo fiebre y tos, me tomé la temperatura y me dio 3.76 °C y la saturación 150%.",
    },
    "P-0502 · Aislamiento entre pacientes (alergia a penicilina)": {
        "patient_id": "P-0502",
        "chief_complaint": "Fiebre, tos productiva y dolor torácico hace 4 días",
        "temperature": 38.5,
        "spo2": 92.0,
        "respiratory_rate": 25.0,
        "heart_rate": 102.0,
        "productive_cough": True,
        "dyspnea": True,
        "pleuritic_pain": True,
        "copd": False,
        "symptoms_text": "Fiebre 38.5 °C, tos con flema, disnea y dolor pleurítico.",
        "chronic_conditions": "Hipertensión arterial, Diabetes tipo 2",
        "medications": "Losartán 50 mg/día, Metformina 850 mg c/12h",
        "allergies": "",
        "chat_seed": "Hola, hace 4 días tengo fiebre de 38.5 °C, tos con flema, falta de aire y dolor en el pecho. Tomo losartán y metformina.",
    },
    "P-0611 · Adulta joven (<40) con asma y 2 faltantes": {
        "patient_id": "P-0611",
        "chief_complaint": "Fiebre de 38,3 °C, tos con flema y falta de aire hace 3 días",
        "temperature": 38.3,
        "spo2": 94.0,
        "respiratory_rate": 22.0,
        "heart_rate": None,
        "productive_cough": True,
        "dyspnea": True,
        "pleuritic_pain": False,
        "copd": False,
        "symptoms_text": "Fiebre, tos productiva y sensación de falta de aire.",
        "chronic_conditions": "Asma leve",
        "medications": "Salbutamol a demanda",
        "allergies": "",
        "chat_seed": "Hola, tengo 29 años, asma leve y uso salbutamol. Hace 3 días estoy con fiebre de 38.3 °C, tos con flema y falta de aire.",
    },
    "P-0720 · Paciente nuevo sin notas previas": {
        "patient_id": "P-0720",
        "chief_complaint": "Fiebre de 38,4 °C, tos con flema y cansancio hace 4 días",
        "temperature": 38.4,
        "spo2": 93.0,
        "respiratory_rate": 23.0,
        "heart_rate": 96.0,
        "productive_cough": True,
        "dyspnea": True,
        "pleuritic_pain": False,
        "copd": False,
        "symptoms_text": "Fiebre, tos productiva, disnea leve.",
        "chronic_conditions": "Ninguna conocida",
        "medications": "Ninguna",
        "allergies": "Ninguna",
        "chat_seed": "Hola, es mi primera consulta. Hace 4 días tengo fiebre de 38.4 °C, tos con flema, cansancio y algo de falta de aire.",
    },
    "P-0388 · Bajo riesgo (bajo umbral, sin fiebre)": {
        "patient_id": "P-0388",
        "chief_complaint": "Congestión nasal y molestia leve de garganta hace 2 días",
        "temperature": 36.6,
        "spo2": 99.0,
        "respiratory_rate": 16.0,
        "heart_rate": 72.0,
        "productive_cough": False,
        "dyspnea": False,
        "pleuritic_pain": False,
        "copd": False,
        "symptoms_text": "Resfrío leve afebril, sin tos productiva ni dificultad respiratoria.",
        "chronic_conditions": "Ninguna",
        "medications": "Ninguna",
        "allergies": "Ninguna",
        "chat_seed": "Hola, hace 2 días tengo congestión nasal y molestia leve de garganta. Sin fiebre (36.6 °C), SpO2 99%, sin falta de aire.",
    },
}


def init_empty_wizard_data(patient_id: str, patients_by_id: dict[str, SimulatedPatient]) -> dict[str, Any]:
    """Return a clean empty wizard dictionary for a selected patient."""
    pat = patients_by_id.get(patient_id)
    return {
        "patient_id": patient_id,
        "age": pat.age if pat else 40,
        "sex": pat.sex if pat else "F",
        "temperature": 37.0,
        "spo2": 97.0,
        "respiratory_rate": 18.0,
        "heart_rate_missing": False,
        "heart_rate": 80.0,
        "productive_cough": False,
        "dyspnea": False,
        "pleuritic_pain": False,
        "copd": False,
        "chief_complaint": "",
        "symptoms_text": "",
        "chronic_conditions": "",
        "medications": "",
        "allergies": "",
    }


def apply_preset(preset: dict[str, Any], patients_by_id: dict[str, SimulatedPatient]) -> None:
    """Populate persistent `st.session_state['wizard_data']` from a preset dictionary."""
    patient = patients_by_id.get(preset["patient_id"])
    st.session_state["wizard_data"] = {
        "patient_id": preset["patient_id"],
        "age": patient.age if patient else 50,
        "sex": patient.sex if patient else "F",
        "temperature": float(preset["temperature"]),
        "spo2": float(preset["spo2"]),
        "respiratory_rate": float(preset["respiratory_rate"]),
        "heart_rate_missing": preset["heart_rate"] is None,
        "heart_rate": float(preset["heart_rate"]) if preset["heart_rate"] is not None else 80.0,
        "productive_cough": bool(preset["productive_cough"]),
        "dyspnea": bool(preset["dyspnea"]),
        "pleuritic_pain": bool(preset["pleuritic_pain"]),
        "copd": bool(preset["copd"]),
        "chief_complaint": preset["chief_complaint"],
        "symptoms_text": preset["symptoms_text"],
        "chronic_conditions": preset["chronic_conditions"],
        "medications": preset["medications"],
        "allergies": preset["allergies"],
    }
    st.session_state["pending_chat_seed"] = preset.get("chat_seed", "")


def wizard_data_to_intake(patients_by_id: dict[str, SimulatedPatient]) -> PatientIntake:
    """Build a `PatientIntake` model from `st.session_state['wizard_data']`."""
    data = st.session_state["wizard_data"]
    pid = data["patient_id"]
    pat = patients_by_id[pid]
    hr = None if data["heart_rate_missing"] else float(data["heart_rate"])
    return PatientIntake(
        patient_id=pid,
        name=pat.name,
        sex=data["sex"],
        chief_complaint=data["chief_complaint"],
        temperature=float(data["temperature"]),
        spo2=float(data["spo2"]),
        respiratory_rate=float(data["respiratory_rate"]),
        heart_rate=hr,
        age=int(data["age"]),
        productive_cough=bool(data["productive_cough"]),
        dyspnea=bool(data["dyspnea"]),
        pleuritic_pain=bool(data["pleuritic_pain"]),
        copd=bool(data["copd"]),
        symptoms_text=data["symptoms_text"],
        chronic_conditions=data["chronic_conditions"] or "Ninguna",
        medications=data["medications"] or "Ninguna",
        allergies=(data["allergies"] or "").strip() or None,
    )


def execute_workflow(
    intake: PatientIntake,
    ml_adapter: str,
    sm_placeholder: Any | None = None,
    step_delay_s: float = 0.5,
) -> bool:
    """Run the real LangGraph workflow, streaming each node into `sm_placeholder` if provided.

    Returns True on success, or False on failure while preserving the previous valid state.
    """
    use_llm = bool(st.session_state.get("use_llm_toggle", bool(get_groq_api_key())))
    prev_state = st.session_state.get("last_graph_state")
    prev_adapter = st.session_state.get("active_ml_adapter", "hgb")
    st.session_state["last_intake"] = intake
    st.session_state.pop("workflow_error", None)

    try:
        if sm_placeholder is None:
            state = run_preconsulta(
                intake=intake,
                use_llm=use_llm,
                persist=True,
                ml_adapter=ml_adapter,
            )
            st.session_state["last_graph_state"] = state
            st.session_state["active_ml_adapter"] = ml_adapter
            st.session_state["last_executed_ml_adapter"] = ml_adapter
            return True

        final_state: dict[str, Any] = {}
        for _, partial_state in stream_preconsulta(
            intake=intake,
            use_llm=use_llm,
            persist=True,
            ml_adapter=ml_adapter,
        ):
            final_state = partial_state
            st.session_state["last_graph_state"] = final_state
            render_state_machine(final_state, container=sm_placeholder)
            if step_delay_s > 0:
                time.sleep(step_delay_s)

        st.session_state["active_ml_adapter"] = ml_adapter
        st.session_state["last_executed_ml_adapter"] = ml_adapter
        return True
    except Exception as exc:
        st.session_state["last_graph_state"] = prev_state
        st.session_state["active_ml_adapter"] = prev_adapter
        if sm_placeholder is not None:
            render_state_machine(prev_state, container=sm_placeholder)
        st.session_state["workflow_error"] = (
            f"Error al usar el modelo `{ml_adapter}` ({type(exc).__name__}): {exc}"
        )
        return False
