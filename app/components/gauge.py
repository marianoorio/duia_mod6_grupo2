"""Circular SVG probability ring component."""

from __future__ import annotations


def render_probability_ring_html(
    probability: float,
    threshold: float,
    above_threshold: bool,
) -> str:
    """Return an HTML/SVG circular progress ring filled proportionally to `probability`."""
    pct = max(0.0, min(1.0, float(probability)))
    radius = 48
    circumference = 2 * 3.14159265 * radius
    dash_offset = circumference * (1.0 - pct)

    ring_color = "#22C55E" if above_threshold else "#64748B"
    status_text = f"Sobre umbral ({threshold:.2f})" if above_threshold else f"Bajo umbral ({threshold:.2f})"

    return f"""
    <div class="prob-ring-wrap">
        <svg width="124" height="124" viewBox="0 0 124 124">
            <circle
                cx="62" cy="62" r="{radius}"
                fill="none"
                stroke="rgba(128, 128, 128, 0.22)"
                stroke-width="6"
            />
            <circle
                cx="62" cy="62" r="{radius}"
                fill="none"
                stroke="{ring_color}"
                stroke-width="6"
                stroke-linecap="round"
                stroke-dasharray="{circumference:.2f}"
                stroke-dashoffset="{dash_offset:.2f}"
                transform="rotate(-90 62 62)"
            />
            <text
                x="62" y="60"
                text-anchor="middle"
                dominant-baseline="middle"
                font-size="22"
                font-weight="700"
                fill="currentColor"
            >{probability:.2f}</text>
            <text
                x="62" y="80"
                text-anchor="middle"
                dominant-baseline="middle"
                font-size="11"
                fill="{ring_color}"
                font-weight="600"
            >{pct * 100:.0f}%</text>
        </svg>
        <div class="prob-ring-caption" style="color: {ring_color};">{status_text}</div>
    </div>
    """
