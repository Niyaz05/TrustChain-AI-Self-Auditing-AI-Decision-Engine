"""Shared Plotly theme for TrustChain AI.

The Streamlit app and the benchmark report generator both render Plotly
figures. Registering one template keeps every chart on the same dark
canvas, type ramp, and grid rhythm as the rest of the interface.

Palette follows the OpenDesign craft rules: neutral ink, one accent for
primary data, categorical hues only where a series must be distinguished,
semantic colours only for pass / warn / fail.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

CHART_TEMPLATE = "trustchain"

FONT_SANS = (
    'Inter, "SF Pro Text", -apple-system, BlinkMacSystemFont, "Segoe UI", '
    'Roboto, "Helvetica Neue", Arial, sans-serif'
)

# Categorical series — distinguishable, but within the product palette.
VARIANT_COLORS = {
    "A": "#8792A3",
    "B": "#F5B942",
    "C": "#8FB4FF",
    "D": "#3DD68C",
    "E": "#B18CFF",
    "F": "#4ECDC4",
}

ACCENT = "#8FB4FF"
SUCCESS = "#3DD68C"
WARN = "#F5B942"
DANGER = "#FF7B7B"
MUTED = "#8792A3"
GRID = "rgba(255, 255, 255, 0.06)"
AXIS = "rgba(255, 255, 255, 0.18)"
SURFACE = "#161B24"
BORDER = "rgba(255, 255, 255, 0.16)"
FG = "#D5DCE6"


def register_plotly_theme() -> None:
    """Register the ``trustchain`` Plotly template (idempotent)."""
    if CHART_TEMPLATE in pio.templates:
        return
    pio.templates[CHART_TEMPLATE] = go.layout.Template(
        layout=go.Layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_SANS, size=12, color=FG),
            title=dict(font=dict(size=14, color="#F2F5F9"), x=0, xanchor="left"),
            colorway=[ACCENT, SUCCESS, WARN, "#B18CFF", "#4ECDC4", MUTED],
            margin=dict(l=48, r=24, t=48, b=40),
            xaxis=dict(
                gridcolor=GRID,
                zerolinecolor=AXIS,
                linecolor=AXIS,
                tickfont=dict(size=11, color=MUTED),
                title=dict(font=dict(size=11, color=MUTED)),
            ),
            yaxis=dict(
                gridcolor=GRID,
                zerolinecolor=AXIS,
                linecolor=AXIS,
                tickfont=dict(size=11, color=MUTED),
                title=dict(font=dict(size=11, color=MUTED)),
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                x=0,
                font=dict(size=11, color=MUTED),
            ),
            hoverlabel=dict(
                bgcolor=SURFACE,
                bordercolor=BORDER,
                font=dict(family=FONT_SANS, size=12, color="#F2F5F9"),
            ),
        )
    )


register_plotly_theme()
