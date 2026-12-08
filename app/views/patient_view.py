"""Patient intake wizard view with Form and Groq Chat modes (no probabilities or diagnoses shown)."""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

from app.components.state_machine import render_state_machine
from app.presets import (
    QUICK_PRESETS,
    apply_preset,
    execute_workflow,
    init_empty_wizard_data,
    wizard_data_to_intake,
)
from preconsulta.config import get_groq_api_key
from preconsulta.graph import process_patient_chat_turn
from preconsulta.schemas import SimulatedPatient, validate_numeric_field

FORM_STEP_TITLES = [
    "Paciente o escenario",
    "Modalidad de carga",
    "Edad, sexo y signos vitales",
    "Síntomas y antecedentes",
    "Detalles y envío",
]

CHAT_STEP_TITLES = [
    "Paciente o escenario",
    "Modalidad de carga",
    "Chat con asistente de preconsulta",
]


def _render_progress_bar(current_step: int, step_titles: list[str]) -> None:
    """Render a dynamic N-segment progress bar at the top of the wizard."""
    total_steps = len(step_titles)
    bars = []
    for step_idx in range(1, total_steps + 1):
        cls = "wizard-step-bar"
        if step_idx < current_step:
            cls += " done"
        elif step_idx == current_step:
            cls += " active"
        bars.append(f'<div class="{cls}"></div>')

    st.markdown(
        f'<div class="wizard-progress-wrap">'
        f'<div class="wizard-progress-label">{current_step} de {total_steps} · {step_titles[current_step - 1]}</div>'
        f'<div class="wizard-progress" style="grid-template-columns: repeat({total_steps}, 1fr);">{"".join(bars)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_chat_step(data: dict[str, Any]) -> None:
    """Render conversational patient intake powered by Groq Structured Output."""
    if "patient_chat_history" not in st.session_state or not st.session_state["patient_chat_history"]:
        st.session_state["patient_chat_history"] = [
            {
                "role": "assistant",
                "content": (
                    "¡Hola! Contame qué síntomas tenés, desde hace cuántos días y, si los mediste, "
                    "tu temperatura, saturación SpO₂, frecuencia respiratoria/cardíaca o antecedentes."
                ),
            }
        ]

    chat_box = st.container(height=230, border=True)
    with chat_box:
        for msg in st.session_state["patient_chat_history"]:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

    default_seed = (
        st.session_state.get("pending_chat_seed", "")
        if len(st.session_state["patient_chat_history"]) == 1
        else ""
    )

    with st.form("patient_chat_form", clear_on_submit=True):
        c_in, c_btn = st.columns([5.0, 1.2], gap="small", vertical_alignment="bottom")
        user_msg = c_in.text_input(
            "Mensaje al asistente",
            value=default_seed,
            placeholder="Ej: Tengo fiebre de 38.6 °C, tos con flema y SpO2 de 92%...",
            label_visibility="collapsed",
        )
        submitted = c_btn.form_submit_button("Enviar", type="secondary", width="stretch")

    if submitted and user_msg.strip():
        clean_msg = user_msg.strip()
        st.session_state.pop("pending_chat_seed", None)
        st.session_state["patient_chat_history"].append({"role": "user", "content": clean_msg})
        updated, reply, collection_complete, changed = process_patient_chat_turn(
            data,
            st.session_state["patient_chat_history"],
            clean_msg,
        )
        if "heart_rate" in changed and updated.get("heart_rate") is not None:
            updated["heart_rate_missing"] = False
        if updated.get("allergies") is None:
            updated["allergies"] = ""
        st.session_state["wizard_data"] = updated
        st.session_state["chat_collection_complete"] = bool(collection_complete)
        st.session_state["patient_chat_history"].append({"role": "assistant", "content": reply})
        st.rerun()

    hr_txt = "No medida" if data.get("heart_rate_missing") else f"{data.get('heart_rate', '—')} lpm"
    st.caption(
        f"Ficha actual · Edad: `{data.get('age', '—')}` · Sexo: `{data.get('sex', '—')}` · "
        f"Temp: `{data.get('temperature', '—')} °C` · SpO₂: `{data.get('spo2', '—')}%` · "
        f"FR: `{data.get('respiratory_rate', '—')} rpm` · FC: `{hr_txt}` · "
        f"Motivo: `{data.get('chief_complaint') or 'pendiente'}`"
    )


def render_patient_view(
    patients: list[SimulatedPatient],
    patients_by_id: dict[str, SimulatedPatient],
) -> None:
    """Render the patient intake wizard (Form or Groq Chat)."""
    st.subheader("Preconsulta del Paciente")
    st.caption(
        "Completá tus síntomas y signos vitales antes de la consulta. "
        "Esta vista valida rangos fisiológicos sin mostrar probabilidades ni diagnósticos."
    )

    has_api_key = bool(get_groq_api_key())
    if not has_api_key and st.session_state.get("wizard_input_mode") == "Chat conversacional":
        st.session_state["wizard_input_mode"] = "Formulario guiado"

    input_mode = st.session_state.get("wizard_input_mode", "Formulario guiado")
    step_titles = CHAT_STEP_TITLES if (input_mode == "Chat conversacional" and has_api_key) else FORM_STEP_TITLES
    total_steps = len(step_titles)

    step = min(int(st.session_state.get("wizard_step", 1)), total_steps)
    st.session_state["wizard_step"] = step
    data = st.session_state["wizard_data"]

    _render_progress_bar(step, step_titles)

    with st.container(height=360, border=False):
        if step == 1:
            mode = st.radio(
                "¿Cómo querés iniciar la preconsulta?",
                ["Cargar escenario de prueba", "Comenzar vacío"],
                horizontal=True,
                key="wiz_start_mode",
            )
            if mode == "Cargar escenario de prueba":
                preset_keys = list(QUICK_PRESETS.keys())
                st.selectbox("Seleccioná un escenario:", preset_keys, key="wiz_preset_choice")
            else:
                st.caption("Se iniciará una ficha vacía (paciente nuevo sin historial previo). Pulsá **Siguiente →** para continuar.")

        elif step == 2:
            if has_api_key:
                options = ["Formulario guiado", "Chat conversacional"]
                chosen_mode = st.radio(
                    "¿Cómo querés completar los datos?",
                    options,
                    index=1 if input_mode == "Chat conversacional" else 0,
                    horizontal=True,
                    key="wiz_input_mode_radio",
                )
                st.session_state["wizard_input_mode"] = chosen_mode
                st.caption(
                    "Podés completar los campos paso a paso en el **Formulario guiado** "
                    "o conversar con el asistente en **Chat conversacional**."
                )
            else:
                st.radio(
                    "¿Cómo querés completar los datos?",
                    ["Formulario guiado"],
                    horizontal=True,
                    key="wiz_input_mode_radio",
                )
                st.session_state["wizard_input_mode"] = "Formulario guiado"
                st.info(
                    "El **Chat conversacional** solo está disponible cuando `GROQ_API_KEY` está configurada en `.env`."
                )

        elif input_mode == "Chat conversacional" and has_api_key and step == 3:
            _render_chat_step(data)

        elif step == 3:
            col1, col2 = st.columns(2)
            with col1:
                data["age"] = st.number_input("Edad (años)", min_value=0, max_value=130, step=1, value=int(data["age"]))
                data["sex"] = st.selectbox("Sexo biológico", ["F", "M"], index=0 if data["sex"] == "F" else 1)
                data["temperature"] = st.number_input(
                    "Temperatura (°C)",
                    min_value=0.0,
                    max_value=450.0,
                    step=0.1,
                    format="%.2f",
                    value=float(data["temperature"]),
                )
                temp_issue = validate_numeric_field("temperature", data["temperature"])
                if temp_issue.status == "error":
                    st.error(temp_issue.message)

            with col2:
                data["respiratory_rate"] = st.number_input(
                    "Frec. respiratoria (rpm)",
                    min_value=0.0,
                    max_value=120.0,
                    step=1.0,
                    format="%.0f",
                    value=float(data["respiratory_rate"]),
                )
                fr_issue = validate_numeric_field("respiratory_rate", data["respiratory_rate"])
                if fr_issue.status == "error":
                    st.error(fr_issue.message)

                data["spo2"] = st.number_input(
                    "Saturación SpO₂ (%)",
                    min_value=0.0,
                    max_value=200.0,
                    step=1.0,
                    format="%.0f",
                    value=float(data["spo2"]),
                )
                spo2_issue = validate_numeric_field("spo2", data["spo2"])
                if spo2_issue.status == "error":
                    st.error(spo2_issue.message)

                hr_disabled = bool(st.session_state.get("wiz_hr_missing", data["heart_rate_missing"]))
                data["heart_rate"] = st.number_input(
                    "Frec. cardíaca (lpm)",
                    min_value=0.0,
                    max_value=300.0,
                    step=1.0,
                    format="%.0f",
                    disabled=hr_disabled,
                    value=float(data["heart_rate"]),
                )
                data["heart_rate_missing"] = st.checkbox(
                    "No medí frecuencia cardíaca",
                    value=bool(data["heart_rate_missing"]),
                    key="wiz_hr_missing",
                )
                if not data["heart_rate_missing"]:
                    hr_issue = validate_numeric_field("heart_rate", data["heart_rate"])
                    if hr_issue.status == "error":
                        st.error(hr_issue.message)

        elif step == 4:
            st.markdown("**Marcá los síntomas o antecedentes que correspondan:**")
            c1, c2 = st.columns(2)
            with c1:
                data["productive_cough"] = st.checkbox("Tos productiva", value=bool(data["productive_cough"]))
                data["dyspnea"] = st.checkbox("Disnea (falta de aire)", value=bool(data["dyspnea"]))
            with c2:
                data["pleuritic_pain"] = st.checkbox("Dolor pleurítico", value=bool(data["pleuritic_pain"]))
                data["copd"] = st.checkbox("Antecedente de EPOC", value=bool(data["copd"]))

        elif step == 5:
            data["chief_complaint"] = st.text_input("Motivo de consulta", value=data["chief_complaint"])
            data["symptoms_text"] = st.text_area("Detalle adicional de síntomas", height=80, value=data["symptoms_text"])
            c1, c2, c3 = st.columns(3)
            with c1:
                data["chronic_conditions"] = st.text_input("Enfermedades crónicas", value=data["chronic_conditions"])
            with c2:
                data["medications"] = st.text_input("Medicación habitual", value=data["medications"])
            with c3:
                data["allergies"] = st.text_input(
                    "Alergias a medicamentos (vacío si desconoce)",
                    value=data["allergies"],
                )

    st.divider()
    nav_prev, nav_reset, _, nav_next = st.columns([1.2, 1.2, 2.4, 1.5], gap="small")
    with nav_prev:
        if step > 1 and st.button("← Anterior", width="stretch"):
            st.session_state["wizard_step"] = step - 1
            st.rerun()
    with nav_reset:
        if st.button("Reiniciar", icon=":material/restart_alt:", key="pat_restart", width="stretch"):
            st.session_state["wizard_step"] = 1
            st.session_state["wizard_input_mode"] = "Formulario guiado"
            st.session_state["physician_wizard_step"] = 1
            st.session_state["inspector_mode"] = "Estado"
            apply_preset(next(iter(QUICK_PRESETS.values())), patients_by_id)
            st.session_state.pop("patient_chat_history", None)
            st.session_state["chat_collection_complete"] = False
            st.session_state.pop("last_intake", None)
            st.session_state.pop("last_graph_state", None)
            st.session_state.pop("last_executed_ml_adapter", None)
            st.session_state.pop("workflow_error", None)
            st.session_state.pop("pending_chat_seed", None)
            for k in list(st.session_state.keys()):
                if k.startswith("rev_comment_"):
                    st.session_state.pop(k, None)
            st.rerun()

    send_clicked = False
    with nav_next:
        if step < total_steps:
            if st.button("Siguiente →", type="primary", width="stretch"):
                if step == 1:
                    start_mode = st.session_state.get("wiz_start_mode", "Cargar escenario de prueba")
                    if start_mode == "Cargar escenario de prueba":
                        chosen = st.session_state.get("wiz_preset_choice", next(iter(QUICK_PRESETS.keys())))
                        apply_preset(QUICK_PRESETS[chosen], patients_by_id)
                    else:
                        default_empty_pid = "P-0720" if "P-0720" in patients_by_id else patients[0].patient_id
                        st.session_state["wizard_data"] = init_empty_wizard_data(default_empty_pid, patients_by_id)
                        st.session_state.pop("pending_chat_seed", None)
                    st.session_state.pop("patient_chat_history", None)
                    st.session_state["chat_collection_complete"] = False
                    st.session_state.pop("last_intake", None)
                    st.session_state.pop("last_graph_state", None)
                st.session_state["wizard_step"] = step + 1
                st.rerun()
        else:
            in_chat_mode = input_mode == "Chat conversacional" and has_api_key
            send_disabled = in_chat_mode and not bool(st.session_state.get("chat_collection_complete", False))
            send_clicked = st.button(
                "Enviar al equipo médico",
                type="primary",
                disabled=send_disabled,
                help="Completá la conversación con el asistente para habilitar el envío." if send_disabled else None,
                width="stretch",
            )

    countdown_slot = st.empty()

    st.divider()
    with st.container(border=True):
        st.caption("Estado del flujo agéntico (LangGraph)")
        sm_slot = st.empty()
        render_state_machine(st.session_state.get("last_graph_state"), container=sm_slot)

    if send_clicked:
        intake = wizard_data_to_intake(patients_by_id)
        ok = execute_workflow(
            intake,
            st.session_state.get("active_ml_adapter", "hgb"),
            sm_placeholder=sm_slot,
            step_delay_s=0.5,
        )
        if not ok:
            err = st.session_state.pop("workflow_error", "Error al ejecutar el flujo.")
            countdown_slot.error(err)
        else:
            for sec in (3, 2, 1):
                countdown_slot.info(f"Redirigiendo a la vista **Médico** en **{sec}**...")
                time.sleep(1)
            st.session_state["physician_wizard_step"] = 1
            st.session_state["active_nav_tab"] = "Médico"
            st.rerun()
