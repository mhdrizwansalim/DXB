from html import escape
from pathlib import Path

import streamlit as st


def apply_theme(rtl: bool) -> None:
    """Load the shared dashboard theme and apply the active text direction."""
    stylesheet = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
    direction = "rtl" if rtl else "ltr"
    text_align = "right" if rtl else "left"
    st.html(
        f"""
        <style>
        {stylesheet}
        html, body, [data-testid="stAppViewContainer"],
        [data-testid="stSidebar"], [data-testid="stHeader"] {{
            direction: {direction};
        }}
        .block-container, [data-testid="stSidebar"] {{
            text-align: {text_align};
        }}
        </style>
        """,
    )


def render_hero(title: str, subtitle: str, historical_label: str, rtl: bool) -> None:
    direction_class = "hero-rtl" if rtl else "hero-ltr"
    st.html(
        f"""
        <section class="hero-panel {direction_class}">
          <div class="hero-copy">
            <div class="eyebrow">DUBAI · SMART MOBILITY</div>
            <h1>{escape(title)}</h1>
            <p>{escape(subtitle)}</p>
            <span class="status-pill"><span class="status-dot"></span>
              {escape(historical_label)}
            </span>
          </div>
        </section>
        """
    )


def render_metric(label: str, value: str, context: str, accent: str = "gold") -> None:
    st.html(
        f"""
        <div class="metric-card metric-{escape(accent)}">
          <div class="metric-topline"><span>{escape(label)}</span><i></i></div>
          <div class="metric-value" dir="auto">{escape(value)}</div>
          <div class="metric-context">{escape(context)}</div>
        </div>
        """
    )


def render_notice(title: str, body: str, kind: str = "info") -> None:
    st.html(
        f"""
        <div class="notice notice-{escape(kind)}">
          <strong>{escape(title)}</strong>
          <span>{escape(body)}</span>
        </div>
        """
    )


def style_figure(figure, rtl: bool = False):
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(7,20,38,0.28)",
        font={"family": "Cairo, sans-serif", "color": "#edf2f4", "size": 12},
        title={"font": {"color": "#f4e7bd", "size": 16}},
        margin={"l": 22, "r": 22, "t": 54, "b": 24},
        legend={"orientation": "h", "y": 1.12, "x": 1 if rtl else 0, "xanchor": "right" if rtl else "left"},
        hoverlabel={"bgcolor": "#10243a", "bordercolor": "#d4af37", "font": {"color": "#ffffff"}},
    )
    figure.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="rgba(212,175,55,0.25)",
        tickfont={"color": "#b9c5cf"},
    )
    figure.update_yaxes(
        showgrid=True,
        gridcolor="rgba(181,198,211,0.09)",
        zeroline=False,
        tickfont={"color": "#b9c5cf"},
    )
    return figure
