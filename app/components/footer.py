"""Fixed bottom status footer with green/red hexagon indicators."""

from __future__ import annotations

import streamlit as st

from preconsulta.config import CHROMA_DIR, MODEL_PATH, get_groq_api_key
from preconsulta.data_utils import get_latest_raw_dir


def _hex_svg(color: str) -> str:
    """Return an inline hexagon SVG icon in the given stroke color."""
    return (
        f'<svg class="hex-icon" viewBox="0 0 24 24" fill="none" stroke="{color}" '
        f'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        f'<polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2"></polygon>'
        f'<circle cx="12" cy="12" r="2.2" fill="{color}"></circle>'
        f"</svg>"
    )


def render_footer() -> None:
    """Render the fixed footer bar showing raw data, ML model, RAG index, and online/offline mode."""
    raw_dir = get_latest_raw_dir()
    has_data = raw_dir is not None
    has_model = MODEL_PATH.exists()
    has_rag = CHROMA_DIR.exists()
    is_online = bool(get_groq_api_key())

    green = "#22C55E"
    red = "#EF4444"

    data_label = f"Datos: {raw_dir.name}" if has_data else "Datos: faltante"
    ml_label = "Modelo ML: listo" if has_model else "Modelo ML: faltante"
    rag_label = "Índice RAG: listo" if has_rag else "Índice RAG: faltante"
    mode_label = "Modo: online (Groq)" if is_online else "Modo: offline"

    footer_html = f"""
    <div class="app-footer">
        <div class="footer-right">
            <span class="footer-item">{_hex_svg(green if has_data else red)} {data_label}</span>
            <span class="footer-sep">|</span>
            <span class="footer-item">{_hex_svg(green if has_model else red)} {ml_label}</span>
            <span class="footer-sep">|</span>
            <span class="footer-item">{_hex_svg(green if has_rag else red)} {rag_label}</span>
            <span class="footer-sep">|</span>
            <span class="footer-item">{_hex_svg(green if is_online else red)} {mode_label}</span>
        </div>
    </div>
    """
    st.markdown(footer_html, unsafe_allow_html=True)
