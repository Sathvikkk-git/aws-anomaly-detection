"""App page: neighbour stations (only shown when data/neighbours/ exists)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import spatial
from common import BENCH_CSV, SENSORS, SHORT, UNITS, TABLE_DIR

if not spatial.available():
    raise ImportError("no neighbour data")

STATION = dict(name="Mahabaleshwar (this station)", lat=17.923, lon=73.658)


def render():
    from ui import C, base_layout, add_bands, load_bench, get_engine
    from engine import NAME
    st.markdown("## 🗺️ Neighbour stations")
    st.caption("The station is compared with 6 nearby locations (same Open-Meteo source). "
               "When this station drifts away from what its neighbours imply, it is the sensor, "
               "not the weather.")
    meta = spatial.meta()
    left, right = st.columns([1, 1.6])
    with left:
        # Drawn map (no map tiles, so it also works offline). Distances by haversine.
        lat0, lon0 = np.radians(STATION["lat"]), np.radians(STATION["lon"])
        la, lo = np.radians(meta["req_lat"]), np.radians(meta["req_lon"])
        meta["distance_km"] = (2 * 6371 * np.arcsin(np.sqrt(
            np.sin((la - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(la) * np.sin((lo - lon0) / 2) ** 2
        ))).round(0)
        fig = go.Figure()
        for _, r in meta.iterrows():
            fig.add_trace(go.Scatter(x=[STATION["lon"], r["req_lon"]], y=[STATION["lat"], r["req_lat"]],
                                     mode="lines", line=dict(color=C["truth"], width=1.5),
                                     hoverinfo="skip", showlegend=False))
            fig.add_annotation(x=(STATION["lon"] + r["req_lon"]) / 2,
                               y=(STATION["lat"] + r["req_lat"]) / 2,
                               text=f"{r['distance_km']:.0f} km", showarrow=False,
                               font=dict(size=10, color=C["muted"]))
        fig.add_trace(go.Scatter(x=meta["req_lon"], y=meta["req_lat"], mode="markers+text",
                                 marker=dict(size=13, color=C["s1"],
                                             line=dict(color=C["page"], width=2)),
                                 text=meta["name"].str.title(), textposition="top center",
                                 textfont=dict(color=C["ink"]), name="neighbours",
                                 hovertemplate="%{text}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[STATION["lon"]], y=[STATION["lat"]], mode="markers+text",
                                 marker=dict(size=17, color=C["s2"], symbol="diamond",
                                             line=dict(color=C["page"], width=2)),
                                 text=["Mahabaleshwar"], textposition="bottom center",
                                 textfont=dict(color=C["ink"]), name="this station"))
        base_layout(fig, 440).update_layout(showlegend=False, hovermode="closest")
        fig.update_xaxes(title="longitude (°E)", range=[73.3, 74.1])
        fig.update_yaxes(title="latitude (°N)", range=[17.3, 18.2], scaleanchor="x",
                         scaleratio=1 / np.cos(np.radians(17.9)))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        show = meta[["name", "distance_km", "req_lat", "req_lon", "elevation_m"]].copy()
        show["name"] = show["name"].str.title()
        show.columns = [c.replace("_", " ") for c in show.columns]
        st.dataframe(show, hide_index=True, use_container_width=True)
    with right:
        bench = load_bench()
        eng = get_engine()
        col = st.radio("Sensor", SENSORS, format_func=lambda c: NAME[c], horizontal=True)
        ev = bench[bench["split"] == "test"]
        start = st.date_input("Window start", value=pd.Timestamp("2019-04-01"),
                              min_value=ev["timestamp"].min().date(),
                              max_value=ev["timestamp"].max().date() - pd.Timedelta(days=21))
        w = bench[(bench["timestamp"] >= pd.Timestamp(start)) &
                  (bench["timestamp"] < pd.Timestamp(start) + pd.Timedelta(days=21))]
        w = w.reset_index(drop=True)
        m = eng.det[col]
        if "spatial_model" not in m:
            st.warning("Re-run scripts/run_modeling.py to train the neighbour check.")
            return
        _, pred = spatial.raw_score(m["spatial_model"], w, col)
        nb = spatial.neighbour_values(w["timestamp"], col)
        fig = go.Figure()
        for n in nb:
            fig.add_trace(go.Scatter(x=w["timestamp"], y=nb[n], line=dict(color=C["truth"],
                                     width=1), name="neighbours", legendgroup="nb",
                                     showlegend=n == nb.columns[0], hovertemplate=f"{n}: "
                                     "%{y:.1f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=w["timestamp"], y=pred, line=dict(color=C["ink2"], width=2,
                                 dash="dot"), name="expected from neighbours"))
        fig.add_trace(go.Scatter(x=w["timestamp"], y=w[col], line=dict(color=C["s1"], width=2),
                                 name="this station"))
        add_bands(fig, w["timestamp"], w[f"fault_{SHORT[col]}"] != "normal", None)
        base_layout(fig, 430)
        fig.update_yaxes(title=f"{NAME[col]} ({UNITS[col]})")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("Grey bands = injected faults. The gap between the blue line and the dotted "
                   "line is what the neighbour check scores.")
        t = TABLE_DIR / "model_spatial_check.csv"
        if t.exists():
            st.markdown("#### What the neighbour check added (test period)")
            st.dataframe(pd.read_csv(t), hide_index=True, use_container_width=True)
