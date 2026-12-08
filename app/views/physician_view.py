"""3-step physician review wizard view + bottom 40% architecture/XAI/performance inspector."""

from __future__ import annotations

import json
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from app.components.chips import format_source_chips
from app.components.gauge import render_probability_ring_html
from app.components.state_machine import render_state_machine
from preconsulta.config import METRICS_PATH, get_gemini_api_key
from preconsulta.ml_service import (
    AVAILABLE_ML_ADAPTERS,
    HGBPredictorAdapter,
    XGBPredictorAdapter,
    get_ml_service,
)
from preconsulta.persistence import SessionStore
from preconsulta.schemas import PatientIntake

PHYSICIAN_STEPS = [
    "Resumen clínico",
    "Declaración y clasificación",
    "Historial clínico",
]


def _render_physician_progress(current_step: int) -> None:
    """Render a 3-segment `- - -` progress bar with `X de 3` label."""
    bars = []
    for idx in range(1, 4):
        cls = "wizard-step-bar"
        if idx < current_step:
            cls += " done"
        elif idx == current_step:
            cls += " active"
        bars.append(f'<div class="{cls}"></div>')

    st.markdown(
        f'<div class="wizard-progress-wrap">'
        f'<div class="wizard-progress-label">{current_step} de 3 · {PHYSICIAN_STEPS[current_step - 1]}</div>'
        f'<div class="wizard-progress-3">{"".join(bars)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_hitl_review_bar(session_id: str | None) -> None:
    """Compact Human-in-the-Loop review controls persisted in TinyDB."""
    if not session_id:
        return
    st.markdown("#### Revisión del profesional")
    store = SessionStore()
    col_obs, col_ok, col_edit, col_rej = st.columns(
        [5.5, 1.5, 1.5, 1.5],
        gap="small",
        vertical_alignment="bottom",
    )
    review_comment = col_obs.text_input(
        "Observación clínica (opcional)",
        key=f"rev_comment_{session_id}",
    )
    if col_ok.button("Aprobar", icon=":material/check_circle:", key=f"btn_ok_{session_id}", width="stretch"):
        store.update_physician_review(session_id, "revisado", review_comment)
        st.success("Revisión registrada: preconsulta aprobada.")
    if col_edit.button("Editar", icon=":material/edit:", key=f"btn_edit_{session_id}", width="stretch"):
        store.update_physician_review(session_id, "requiere_edicion", review_comment)
        st.warning("Revisión registrada: marcada para edición clínica.")
    if col_rej.button("Rechazar", icon=":material/cancel:", key=f"btn_obj_{session_id}", width="stretch"):
        store.update_physician_review(session_id, "prediccion_incorrecta", review_comment)
        st.error("Revisión registrada: predicción rechazada por el profesional.")


def _render_state_machine(state: dict[str, Any]) -> None:
    """Render the full LangGraph state machine with 500ms staggered green animations."""
    trace_blob = " ".join(state.get("trace_steps", []))
    is_blocked = state.get("summary_mode") == "blocked_clarification"

    nodes = [
        ("input", "Entrada", True, False),
        ("validate_intake", "validate_intake", "validate_intake" in trace_blob, False),
    ]
    if is_blocked:
        nodes.extend(
            [
                ("request_clarification", "request_clarification", True, True),
                ("persist_session", "persist_session", "persist_session" in trace_blob, False),
            ]
        )
    else:
        nodes.extend(
            [
                ("run_ml_prediction", "run_ml_prediction", "run_ml_prediction" in trace_blob, False),
                ("retrieve_history", "retrieve_history", "retrieve_history" in trace_blob, False),
                ("generate_summary", "generate_summary", "generate_summary" in trace_blob, False),
                ("verify_citations", "verify_citations", "verify_citations" in trace_blob, False),
                ("persist_session", "persist_session", "persist_session" in trace_blob, False),
            ]
        )

    parts: list[str] = []
    for idx, (_, label, reached, blocked) in enumerate(nodes):
        cls = "sm-node"
        delay_ms = idx * 500
        if blocked:
            cls += " blocked"
        elif reached:
            cls += " done"
        style = f' style="animation-delay: {delay_ms}ms;"' if (reached or blocked) else ""
        parts.append(f'<div class="{cls}"{style}>{label}</div>')
        if idx < len(nodes) - 1:
            parts.append('<span class="sm-arrow">→</span>')

    st.markdown(f'<div class="sm-pipeline">{"".join(parts)}</div>', unsafe_allow_html=True)
    if state.get("trace_steps"):
        with st.expander("Detalle de pasos ejecutados"):
            for step in state["trace_steps"]:
                st.write(f"- {step}")


def _render_treeshap_panel(intake: PatientIntake, active_adapter: str) -> None:
    """Render TreeSHAP bar chart only if the active model adapter exposes it."""
    try:
        service = get_ml_service(active_adapter)
        if not isinstance(service, (HGBPredictorAdapter, XGBPredictorAdapter)):
            st.info("TreeSHAP solo está disponible para modelos de árboles (`HistGradientBoosting` y `XGBoost`).")
            return
        res = service.predict_intake(intake)
    except Exception as exc:
        st.error(f"Error al usar el modelo `{active_adapter}` ({type(exc).__name__}): {exc}")
        return
    contribs = sorted(res.shap_contributions, key=lambda c: c.shap_value)
    labels = [f"{c.label} ({'faltante' if c.missing else c.value})" for c in contribs]
    vals = [c.shap_value for c in contribs]
    colors = ["#B3261E" if v > 0 else "#1F5F8B" for v in vals]

    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker_color=colors))
    fig.update_layout(
        height=310,
        margin=dict(l=10, r=20, t=10, b=20),
        xaxis_title="Aporte TreeSHAP (log-odds)",
        yaxis=dict(dtick=1),
    )
    st.caption(f"Modelo: **{res.model_name}** · Umbral: `{res.threshold:.2f}`")
    st.plotly_chart(fig, width="stretch")


def _render_performance_panel(active_adapter: str, ml_res: dict[str, Any] | None) -> None:
    """Render confusion matrix & test metrics matching the reference card."""
    if active_adapter == "gemini":
        st.info("Gemini es un evaluador LLM zero-shot: no cuenta con matriz de confusión estática sobre el conjunto de test.")
        return
    if not METRICS_PATH.exists():
        st.warning("No se encontró `models/metrics.json`. Ejecutá `make train`.")
        return

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if active_adapter == "logreg":
        m = metrics["baseline_logistic_regression"]
        model_desc = "Regresión Logística (Baseline)"
        thr_val = float(m.get("threshold", metrics.get("threshold", 0.24)))
    elif active_adapter == "xgb":
        xgb_sec = metrics.get("xgboost", {})
        m = xgb_sec["test_metrics"]
        model_desc = xgb_sec["model_name"]
        thr_val = float(xgb_sec.get("threshold", metrics.get("threshold", 0.21)))
    else:
        m = metrics["gradient_boosting_final"]["test_metrics"]
        model_desc = metrics["gradient_boosting_final"]["model_name"]
        thr_val = float(metrics["gradient_boosting_final"].get("threshold", metrics.get("threshold", 0.21)))

    if ml_res is None:
        pos_cls = "cm-cell"
        neg_cls = "cm-cell"
    else:
        pred_pos = bool(ml_res["above_threshold"])
        pos_cls = "cm-cell highlight-col" if pred_pos else "cm-cell"
        neg_cls = "cm-cell highlight-col" if not pred_pos else "cm-cell"

    cm_html = f"""
    <div class="cm-grid">
        <div></div>
        <div class="cm-header">Predice neumonía</div>
        <div class="cm-header">Predice no</div>
        <div class="cm-row-label">Tuvo neumonía</div>
        <div class="{pos_cls}"><div class="cm-val">{m['tp']}</div><div class="cm-sub">verdaderos positivos</div></div>
        <div class="{neg_cls}"><div class="cm-val err">{m['fn']}</div><div class="cm-sub">falsos negativos</div></div>
        <div class="cm-row-label">No tuvo</div>
        <div class="{pos_cls}"><div class="cm-val err">{m['fp']}</div><div class="cm-sub">falsos positivos</div></div>
        <div class="{neg_cls}"><div class="cm-val">{m['tn']}</div><div class="cm-sub">verdaderos negativos</div></div>
    </div>
    """
    st.markdown(cm_html, unsafe_allow_html=True)
    st.write(
        f"Sensibilidad **{m['sensitivity_recall']:.2f}** · "
        f"Especificidad **{m['specificity']:.2f}** · "
        f"VPP **{m['precision_vpp']:.2f}**"
    )
    if ml_res is None:
        st.caption("Este paciente no fue clasificado (flujo bloqueado por validación de entrada); se muestran las métricas globales del modelo en test.")
    else:
        col_name = "Predice neumonía" if pred_pos else "Predice no"
        fn_note = f"En esa columna están los {m['fn']} falsos negativos del test." if not pred_pos else f"En esa columna están los {m['tp']} verdaderos positivos del test."
        st.caption(f"El recuadro marca la columna de este paciente ({col_name}). {fn_note}")
    st.caption(f"{model_desc} · umbral {thr_val:.2f} · test n = {m['n']} · AUROC {m['auroc']:.2f}")


def _render_bottom_inspector(intake: PatientIntake, state: dict[str, Any]) -> None:
    """Bottom 40% section: model selector + status/explain/performance view."""
    if "inspector_mode" not in st.session_state:
        st.session_state["inspector_mode"] = "Estado"

    active_adapter = st.session_state.get(
        "last_executed_ml_adapter",
        st.session_state.get("active_ml_adapter", "hgb"),
    )

    with st.container(border=True):
        col_label, _, col_modes = st.columns([4.5, 2.5, 3.0], gap="small", vertical_alignment="center")

        with col_label:
            st.markdown('<span class="inspector-anchor"></span>', unsafe_allow_html=True)
            st.caption(f"Modelo ejecutado: **{AVAILABLE_ML_ADAPTERS.get(active_adapter, active_adapter)}**")

        with col_modes:
            has_error = bool(st.session_state.get("workflow_error"))
            if has_error:
                st.session_state["inspector_mode"] = "Estado"
            m_cols = st.columns([0.9, 1.2, 1.1], gap="small", vertical_alignment="center")
            for idx, mode_name in enumerate(["Estado", "Explicabilidad", "Desempeño"]):
                is_sel = st.session_state["inspector_mode"] == mode_name
                label = f"**{mode_name}**" if is_sel else mode_name
                if m_cols[idx].button(
                    label,
                    type="tertiary",
                    disabled=has_error and mode_name != "Estado",
                    key=f"insp_mode_{mode_name}",
                    width="stretch",
                ):
                    st.session_state["inspector_mode"] = mode_name
                    st.rerun()

        if st.session_state.get("workflow_error"):
            st.error(st.session_state["workflow_error"])

        mode = st.session_state["inspector_mode"]
        if mode == "Estado":
            sm_slot = st.empty()
            render_state_machine(state, container=sm_slot)
        elif mode == "Explicabilidad":
            if state.get("ml_result") is None:
                st.info("El flujo fue bloqueado antes de ejecutar el modelo ML.")
            else:
                _render_treeshap_panel(intake, active_adapter)
        else:
            _render_performance_panel(active_adapter, state.get("ml_result"))


def render_physician_view() -> None:
    """Render the 3-step physician review wizard (60%) + inspector section (40%)."""
    st.subheader("Revisión del Profesional Médico")

    intake: PatientIntake | None = st.session_state.get("last_intake")
    state: dict[str, Any] | None = st.session_state.get("last_graph_state")

    if intake is None or state is None:
        st.info("Completá el formulario en la vista **Paciente** y pulsá **Enviar al equipo médico**.")
        return

    if state.get("summary_mode") == "blocked_clarification":
        st.error(state.get("clarification_response", "Datos inválidos."))
        _render_bottom_inspector(intake, state)
        return

    if state.get("summary") is None or state.get("ml_result") is None:
        st.error("La ejecución previa quedó incompleta por un error del modelo. Seleccioná otro modelo y re-ejecutá.")
        _render_bottom_inspector(intake, state)
        return

    step = int(st.session_state.get("physician_wizard_step", 1))
    _render_physician_progress(step)

    summary = state["summary"]
    ml_res = state["ml_result"]
    rag_res = state["rag_result"]

    # Top 60%: fixed-height scrollable wizard area
    with st.container(height=360, border=False):
        if step == 1:
            st.markdown('<div class="summary-card">', unsafe_allow_html=True)
            st.markdown(
                f"**Resumen clínico verificable** · Modo: `{state['summary_mode']}` · "
                f"Sesión: `{state.get('session_id', '—')}`"
            )
            for sent in summary["sentences"]:
                chips_html = format_source_chips(sent["sources"], sent.get("inference", False))
                st.markdown(f"- {sent['text']} {chips_html}", unsafe_allow_html=True)

            if summary.get("pending_confirmations"):
                st.markdown("**Falta confirmar en consulta:**")
                for item in summary["pending_confirmations"]:
                    st.markdown(f"  - {item}")
            st.caption(summary.get("academic_disclaimer", ""))
            st.markdown("</div>", unsafe_allow_html=True)

        elif step == 2:
            col_p, col_m = st.columns(2)
            with col_p:
                st.markdown("#### Declarado por el paciente")
                st.write(f"**Paciente:** `{intake.patient_id}` ({intake.age} años, {intake.sex})")
                st.write(f"**Motivo:** {intake.chief_complaint}")
                st.write(
                    f"**Vitales:** Temp `{intake.temperature}` °C · SpO₂ `{intake.spo2}` % · "
                    f"FR `{intake.respiratory_rate}` rpm · FC `{intake.heart_rate if intake.heart_rate is not None else 'No medida'}`"
                )
                st.write(f"**Crónicas:** {intake.chronic_conditions}")
                st.write(f"**Medicación:** {intake.medications}")
                st.write(f"**Alergias:** {intake.allergies or 'Desconoce'}")

            with col_m:
                st.markdown("#### Clasificación")
                st.markdown(
                    render_probability_ring_html(
                        probability=float(ml_res["probability"]),
                        threshold=float(ml_res["threshold"]),
                        above_threshold=bool(ml_res["above_threshold"]),
                    ),
                    unsafe_allow_html=True,
                )
                st.caption(ml_res["model_name"])
                for factor in ml_res["top_factors"]:
                    sign = "+" if factor["shap_value"] >= 0 else ""
                    val_txt = "faltante" if factor["missing"] else factor["value"]
                    st.write(f"- {factor['label']} (`{val_txt}`): `{sign}{factor['shap_value']:.4f}`")

        elif step == 3:
            st.markdown("#### Historial RAG")
            st.caption(
                f"Estado: `{rag_res['evidence_status']}` · "
                f"Recuperadas: `{len(rag_res['retrieved_notes'])}/{rag_res['total_patient_notes']}`"
            )
            for note in rag_res["retrieved_notes"]:
                st.markdown(
                    f'<div class="note-card"><b>{note["note_id"]}</b> ({note["date"]} · {note["note_type"]}) '
                    f'— score <code>{note["score"]:.3f}</code><br>{note["text"]}</div>',
                    unsafe_allow_html=True,
                )
            if not rag_res["retrieved_notes"]:
                st.info("Sin notas por encima del umbral.")
            if rag_res.get("discarded_notes"):
                with st.expander(f"Notas descartadas ({len(rag_res['discarded_notes'])})"):
                    for note in rag_res["discarded_notes"]:
                        st.write(f"- `{note['note_id']}` ({note['date']} · {note['note_type']}): `{note['score']:.3f}`")

    nav_prev, _, nav_next = st.columns([1.2, 3.6, 1.5])
    with nav_prev:
        if step > 1 and st.button("← Anterior", key="phys_prev", width="stretch"):
            st.session_state["physician_wizard_step"] = step - 1
            st.rerun()
    with nav_next:
        if step < 3 and st.button("Siguiente →", key="phys_next", type="primary", width="stretch"):
            st.session_state["physician_wizard_step"] = step + 1
            st.rerun()

    st.divider()
    _render_hitl_review_bar(state.get("session_id"))

    st.divider()
    # Bottom 40%: architecture state, TreeSHAP, and performance inspector
    _render_bottom_inspector(intake, state)
