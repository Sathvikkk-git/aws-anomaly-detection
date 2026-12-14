"""Shared look and cached data for the app pages."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import BENCH_CSV, BASE_CSV, BENCH_DIR, TABLE_DIR
from engine import Engine

# ----------------------------------------------------------------------------- style
C = dict(page="#0d0d0d", surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
         grid="#2c2c2a", axis="#383835", s1="#3987e5", s2="#d95926", truth="#52514e",
         good="#0ca30c", warn="#fab219", crit="#d03b3b")
STATUS_COL = {"Healthy": C["good"], "Watch": C["warn"], "Faulty": C["crit"]}
STATUS_ICON = {"Healthy": "●", "Watch": "▲", "Faulty": "■"}
CSS = f"""
<style>
.block-container {{ padding-top: 1.6rem; max-width: 1500px; }}
.card {{ background:{C['surface']}; border:1px solid rgba(255,255,255,.10); border-radius:12px;
        padding:14px 16px; height:100%; }}
.card .lbl {{ color:{C['muted']}; font-size:.78rem; text-transform:uppercase; letter-spacing:.04em; }}
.card .big {{ color:{C['ink']}; font-size:1.9rem; font-weight:650; line-height:1.15; }}
.card .sub {{ color:{C['ink2']}; font-size:.85rem; }}
.chip {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:.78rem;
        font-weight:600; background:#2c2c2a; color:{C['ink']}; }}
.alert {{ border-left:3px solid {C['s2']}; background:{C['surface']}; border-radius:8px;
         padding:8px 12px; margin-bottom:8px; }}
.alert.withdrawn {{ border-left-color:{C['truth']}; opacity:.6; }}
.alert .t {{ color:{C['muted']}; font-size:.78rem; }}
.alert .h {{ color:{C['ink']}; font-weight:600; }}
.reason {{ background:{C['surface']}; border-radius:8px; padding:8px 12px; margin:6px 0;
          color:{C['ink']}; border:1px solid rgba(255,255,255,.08); }}
.reason b {{ color:{C['s2']}; }}
.small {{ color:{C['muted']}; font-size:.82rem; }}
</style>"""


def card(label, big, sub="", color=None):
    col = f"color:{color}" if color else ""
    st.markdown(f'<div class="card"><div class="lbl">{label}</div>'
                f'<div class="big" style="{col}">{big}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


def base_layout(fig, height):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=C["ink2"], size=12), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor=C["grid"], linecolor=C["axis"], zeroline=False)
    fig.update_yaxes(gridcolor=C["grid"], linecolor=C["axis"], zeroline=False)
    return fig


# ----------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading models ...")
def get_engine():
    return Engine()


@st.cache_data(show_spinner=False)
def load_bench():
    return pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])


@st.cache_data(show_spinner=False)
def load_base():
    return pd.read_csv(BASE_CSV, parse_dates=["timestamp"])


@st.cache_data(show_spinner=False)
def load_table(name):
    p = TABLE_DIR / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_hourly():
    return pd.read_csv(BENCH_DIR / "sensor_health_hourly.csv", parse_dates=["timestamp"])


def add_bands(fig, ts, mask, row):
    m = mask.to_numpy()
    t = ts.to_numpy()
    i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j + 1 < len(m) and m[j + 1]:
                j += 1
            fig.add_vrect(x0=t[i] - np.timedelta64(30, "m"), x1=t[j] + np.timedelta64(30, "m"),
                          fillcolor=C["truth"], opacity=0.35, line_width=0, row=row, col=1)
            i = j + 1
        else:
            i += 1


