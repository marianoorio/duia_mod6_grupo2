"""Reusable LangGraph state-machine pipeline visualizer with circular letter nodes."""

from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st

NODE_LETTERS: dict[str, str] = {
    "Entrada": "E",
    "validate_intake": "V",
    "request_clarification": "A",
    "run_ml_prediction": "M",
    "retrieve_history": "R",
    "generate_summary": "G",
    "verify_citations": "C",
    "persist_session": "P",
}


def _format_step_line(step_text: str) -> str:
    """Prefix a trace step with its node circle letter in lighter grey."""
    node_key = step_text.split(":", 1)[0].split(" ", 1)[0].strip()
    letter = NODE_LETTERS.get(node_key, "•")
    return f'<span class="sm-step-key">{letter}</span> {escape(step_text)}'


def render_state_machine_html(state: dict[str, Any] | None) -> str:
    """Build HTML for circular letter nodes and non-collapsible execution detail."""
    if state is None:
        nodes = [
            ("Entrada", False, False, True),
            ("validate_intake", False, False, False),
            ("run_ml_prediction", False, False, False),
            ("retrieve_history", False, False, False),
            ("generate_summary", False, False, False),
            ("verify_citations", False, False, False),
            ("persist_session", False, False, False),
        ]
        detail_html = '<div class="sm-detail-box"><span class="sm-wait">Esperando entrada del paciente...</span></div>'
    else:
        trace_steps: list[str] = state.get("trace_steps", [])
        trace_blob = " ".join(trace_steps)
        is_blocked = state.get("summary_mode") == "blocked_clarification" or "request_clarification" in trace_blob
        nodes = [
            ("Entrada", True, False, False),
            ("validate_intake", "validate_intake" in trace_blob, False, False),
        ]
        if is_blocked:
            nodes.extend(
                [
                    ("request_clarification", True, True, False),
                    ("persist_session", "persist_session" in trace_blob, False, False),
                ]
            )
        else:
            nodes.extend(
                [
                    ("run_ml_prediction", "run_ml_prediction" in trace_blob, False, False),
                    ("retrieve_history", "retrieve_history" in trace_blob, False, False),
                    ("generate_summary", "generate_summary" in trace_blob, False, False),
                    ("verify_citations", "verify_citations" in trace_blob, False, False),
                    ("persist_session", "persist_session" in trace_blob, False, False),
                ]
            )

        if trace_steps:
            items = "".join(f"<li>{_format_step_line(step)}</li>" for step in trace_steps)
            detail_html = f'<div class="sm-detail-box"><ul class="sm-detail-list">{items}</ul></div>'
        else:
            detail_html = '<div class="sm-detail-box"><span class="sm-wait">Procesando entrada...</span></div>'

    parts: list[str] = []
    for idx, (label, reached, blocked, idle_current) in enumerate(nodes):
        letter = NODE_LETTERS.get(label, "?")
        cls = "sm-circle"
        if blocked:
            cls += " blocked-static"
        elif reached:
            cls += " done-static"
        elif idle_current:
            cls += " current-idle"

        parts.append(f'<div class="{cls}" title="{label}">{letter}</div>')
        if idx < len(nodes) - 1:
            parts.append('<span class="sm-arrow">→</span>')

    return f'<div class="sm-pipeline">{"".join(parts)}</div>{detail_html}'


def render_state_machine(state: dict[str, Any] | None, container: Any | None = None) -> None:
    """Render the state machine and non-collapsible detail into `container` or current context."""
    target = container if container is not None else st
    target.markdown(render_state_machine_html(state), unsafe_allow_html=True)
