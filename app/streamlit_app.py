"""Thin Streamlit entrypoint for the Pneumonia Pre-Consultation Assistant.

Usage:
    make app
"""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

# Ensure repository root is on sys.path when invoked via `streamlit run app/streamlit_app.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.components.footer import render_footer
from app.components.navbar import render_top_navbar
from app.presets import execute_workflow
from app.views.explainability_view import render_explainability_view
from app.views.patient_view import render_patient_view
from app.views.physician_view import render_physician_view
from preconsulta.config import get_gemini_api_key
from preconsulta.data_utils import load_patient_catalog
from preconsulta.ml_service import AVAILABLE_ML_ADAPTERS

st.set_page_config(
    page_title="Preconsulta Neumonía · Asistente Clínico IA",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"
if _CSS_PATH.exists():
    st.markdown(f"<style>{_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _render_global_model_selector() -> None:
    """Render the shared ML/LLM model selector between navbar and Patient/Doctor pages."""
    adapter_keys = [k for k in AVAILABLE_ML_ADAPTERS if k != "gemini" or get_gemini_api_key()]
    current = st.session_state.get("active_ml_adapter", "hgb")
    if current not in adapter_keys:
        current = adapter_keys[0]

    col_lbl, col_sel, col_retrigger, _ = st.columns(
        [1.4, 4.2, 0.6, 3.8],
        gap="small",
        vertical_alignment="center",
    )
    col_lbl.caption("Modelo activo:")
    chosen = col_sel.selectbox(
        "Modelo activo",
        adapter_keys,
        index=adapter_keys.index(current),
        format_func=lambda k: AVAILABLE_ML_ADAPTERS[k],
        label_visibility="collapsed",
        key="global_model_select",
    )
    st.session_state["active_ml_adapter"] = chosen

    last_intake = st.session_state.get("last_intake")
    last_state = st.session_state.get("last_graph_state")
    last_executed = st.session_state.get("last_executed_ml_adapter")
    if last_intake is not None and last_state is not None and last_executed and last_executed != chosen:
        if col_retrigger.button(
            "",
            icon=":material/refresh:",
            type="tertiary",
            help="Re-ejecutar con el modelo seleccionado",
            key="global_retrigger_btn",
        ):
            execute_workflow(last_intake, chosen)
            st.rerun()


def main() -> None:
    patients = load_patient_catalog()
    patients_by_id = render_top_navbar(patients)
    if not patients:
        render_footer()
        return

    active_tab = st.session_state.get("active_nav_tab", "Paciente")
    if active_tab in {"Paciente", "Médico"}:
        _render_global_model_selector()

    if active_tab == "Paciente":
        render_patient_view(patients, patients_by_id)
    elif active_tab == "Médico":
        render_physician_view()
    else:
        render_explainability_view()

    render_footer()


if __name__ == "__main__":
    main()
