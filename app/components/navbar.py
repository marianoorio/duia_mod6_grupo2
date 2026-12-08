"""Clean floating top navbar component (centered tabs, vertically centered brand)."""

from __future__ import annotations

import streamlit as st

from app.presets import QUICK_PRESETS, apply_preset
from preconsulta.config import get_groq_api_key, get_ml_adapter
from preconsulta.schemas import SimulatedPatient


def render_top_navbar(patients: list[SimulatedPatient]) -> dict[str, SimulatedPatient]:
    """Render the top navbar with vertically centered brand and horizontally centered tabs."""
    patients_by_id = {p.patient_id: p for p in patients}

    if not patients:
        st.error("No se encontraron datos crudos. Ejecutá `make data-unzip` o `make data`.")
        return {}

    if "wizard_data" not in st.session_state:
        apply_preset(next(iter(QUICK_PRESETS.values())), patients_by_id)
    if "wizard_step" not in st.session_state:
        st.session_state["wizard_step"] = 1
    if "active_ml_adapter" not in st.session_state:
        st.session_state["active_ml_adapter"] = get_ml_adapter()
    if "active_nav_tab" not in st.session_state:
        st.session_state["active_nav_tab"] = "Paciente"
    if "use_llm_toggle" not in st.session_state:
        st.session_state["use_llm_toggle"] = bool(get_groq_api_key())

    col_brand, col_nav, _ = st.columns([2.2, 3.6, 2.2], vertical_alignment="center")

    with col_brand:
        st.markdown(
            '<div class="brand-inline">'
            '<div class="brand-avatar">PN</div>'
            '<span class="brand-title">Preconsulta Neumonía</span>'
            "</div>",
            unsafe_allow_html=True,
        )

    with col_nav:
        nav_items = [
            ("Paciente", "Paciente"),
            ("Médico", "Médico"),
            ("Simulación", "Simulación"),
        ]
        nav_cols = st.columns(len(nav_items), vertical_alignment="center")
        for idx, (tab_key, label) in enumerate(nav_items):
            is_active = st.session_state["active_nav_tab"] == tab_key
            if nav_cols[idx].button(
                label,
                key=f"nav_btn_{tab_key}",
                type="primary" if is_active else "tertiary",
                width="stretch",
            ):
                if tab_key == "Médico":
                    st.session_state["physician_wizard_step"] = 1
                st.session_state["active_nav_tab"] = tab_key
                st.rerun()

    return patients_by_id
