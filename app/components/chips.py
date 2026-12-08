"""Source-attribution chip rendering helpers."""

from __future__ import annotations


def format_source_chips(sources: list[str], inference: bool) -> str:
    """Render HTML badges for `[P]`, `[M]`, `[N-YYYY-XXXX]`, `[H]`, and cross-source inference."""
    chips: list[str] = []
    for src in sources:
        if src == "P":
            chips.append('<span class="source-chip chip-p">Paciente [P]</span>')
        elif src == "M":
            chips.append('<span class="source-chip chip-m">Clasificador [M]</span>')
        else:
            chips.append(f'<span class="source-chip chip-r">{src}</span>')
    if inference:
        chips.append('<span class="chip-inf">inferencia cruzada</span>')
    return " ".join(chips)
