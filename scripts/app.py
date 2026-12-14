"""AWS Sensor Health — live app.

    streamlit run scripts/app.py

Pages
  Control room       replays 2018-2020 hour by hour; the saved models run on every
                     new reading as it arrives (alerts, fault type, health gauges).
  Break the sensor   inject any fault into clean data and watch the system find it.
  Incident explorer  every incident in the test period with its explanation.
  Results            how well each detector works (test 2019-01 .. 2020-06).

Everything runs on the models saved in models/ (run scripts/run_modeling.py first).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BENCH_CSV, BASE_CSV, BENCH_DIR, TABLE_DIR, FIG_DIR, SENSORS, SHORT, UNITS,
                    FAULT_TYPES)
from engine import (Engine, inject_fault, incidents_from, NAME, MODEL_NAME, CONTEXT_H,
                    FAULT_DEFAULTS)
from sensor_health import HEALTHY, WATCH

# Measured on Feb-Apr 2019 replays: a verdict changes later for 14-16 % of hours when
# they are brand new, 2-6 % at 6 h old and ~1 % at 36 h old (centred windows need
# hours on both sides). So alerts are raised at 6 h and confirmed at 36 h.
ALERT_DELAY_H = 6
CONFIRM_H = 36

st.set_page_config(page_title="AWS Sensor Health", page_icon="🛰️", layout="wide")

from ui import (C, STATUS_COL, STATUS_ICON, CSS, card, base_layout, add_bands, get_engine,
                load_bench, load_base, load_table, load_hourly)

st.markdown(CSS, unsafe_allow_html=True)
eng = get_engine()
bench = load_bench()


def render_explanation(ex):
    u = UNITS[ex["sensor"]]
    if ex["flagged"]:
        st.markdown(f"**{NAME[ex['sensor']]} · {ex['time']:%d %b %Y, %H:%M}** — reading "
                    f"**{ex['value']:.1f} {u}** · probable fault **{ex['fault_type']}** "
                    f"({ex['confidence']:.0%} confidence) · detector: {ex['detector']}")
    else:
        st.markdown(f"**{NAME[ex['sensor']]} · {ex['time']:%d %b %Y, %H:%M}** — not flagged")
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("**Why it was flagged**")
        if not ex["reasons"]:
            st.markdown('<div class="reason">No rule or model fired for this hour.</div>',
                        unsafe_allow_html=True)
        for kind, text in ex["reasons"]:
            tag = "QC rule" if kind == "rule" else "ML model"
            st.markdown(f'<div class="reason"><b>{tag}</b> · {text}</div>', unsafe_allow_html=True)
        d = ex["drivers"]
        st.markdown(f"**What the other sensors imply** — the cross-sensor regression expects "
                    f"{ex['expected_xreg']:.1f} {u}. Starting from the average "
                    f"{d['base']:.1f} {u}, these inputs moved it most (SHAP):")
        fig = go.Figure(go.Bar(
            x=[v for _, v in d["items"]][::-1], y=[k for k, _ in d["items"]][::-1],
            orientation="h", marker_color=[C["s1"] if v >= 0 else C["s2"]
                                           for _, v in d["items"]][::-1],
            hovertemplate="%{y}: %{x:+.2f} " + u + "<extra></extra>"))
        base_layout(fig, 190).update_layout(hovermode="closest", showlegend=False)
        fig.update_xaxes(title=f"effect on expected value ({u})")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.markdown("**Which fault type, and why**")
        probs = ex["type_probabilities"]
        fig = go.Figure(go.Bar(
            x=list(probs.values())[::-1], y=list(probs.keys())[::-1], orientation="h",
            marker_color=[C["s2"] if k == ex["fault_type"] else C["truth"]
                          for k in probs][::-1],
            text=[f"{v:.0%}" for v in probs.values()][::-1], textposition="outside",
            hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
        base_layout(fig, 200).update_layout(hovermode="closest", showlegend=False)
        fig.update_xaxes(range=[0, 1.15], tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        if ex["evidence"]:
            st.markdown("Evidence the diagnosis model used most (SHAP):")
            for e in ex["evidence"]:
                v = f"{e['value']:.0f}" if e["unit"] == "h" else f"{e['value']:+.2f}"
                st.markdown(f"- {e['feature']}: **{v} {e['unit']}** — more extreme than "
                            f"{e['unusual_pct']:.0f}% of normal hours")


def explain_at(df_source, col, ts, until=None):
    """Explain hour ts using 14 days of history and up to 3 days after (or `until`)."""
    end = ts + pd.Timedelta(hours=72)
    if until is not None:
        end = min(end, until)
    w = df_source[(df_source["timestamp"] >= ts - pd.Timedelta(hours=CONTEXT_H)) &
                  (df_source["timestamp"] <= end)].reset_index(drop=True)
    res = eng.analyse(w, sensors=[col])
    i = int(np.flatnonzero(w["timestamp"] == ts)[0])
    return eng.explain(w, res, col, i)


# ----------------------------------------------------------------------------- pages
def page_control_room():
    st.markdown("## 🛰️ Control room")
    st.caption("Replays the station hour by hour. At every new hour the saved detectors and the "
               "diagnosis model run on the readings received so far — nothing is pre-computed. "
               "Data: Open-Meteo modelled weather with injected faults (2018 validation, "
               "2019–20 test).")
    ss = st.session_state
    ss.setdefault("cr_cursor", None)
    ss.setdefault("cr_playing", False)
    ss.setdefault("cr_incidents", [])
    ev = bench[bench["split"] != "train"]

    with st.sidebar:
        st.markdown("### Replay")
        start = st.date_input("Start from", value=pd.Timestamp("2019-03-01"),
                              min_value=ev["timestamp"].min().date() + pd.Timedelta(days=15),
                              max_value=ev["timestamp"].max().date() - pd.Timedelta(days=2))
        speed = st.select_slider("Speed (hours per tick)", options=[1, 2, 3, 6, 12, 24], value=3)
        if st.button("▶  Play" if not ss.cr_playing else "⏸  Pause", use_container_width=True,
                     type="primary"):
            ss.cr_playing = not ss.cr_playing
            if ss.cr_cursor is None:
                ss.cr_cursor = None
            st.rerun()
        b2, b3 = st.columns(2)
        step = b2.button("⏭  Step", use_container_width=True)
        if b3.button("↺  Reset", use_container_width=True) or ss.cr_cursor is None or \
                ss.get("cr_start") != start:
            ss.cr_cursor = int(np.flatnonzero(bench["timestamp"] >= pd.Timestamp(start))[0])
            ss.cr_incidents, ss.cr_start, ss.cr_playing = [], start, ss.cr_playing and not step
        truth = st.toggle("Show answer key (injected faults)", value=False)
        st.markdown(f'<div class="small">The models look at hours on <b>both sides</b> of each '
                    f'reading, so the newest verdicts can still change. Measured: 15 % of '
                    f'brand-new verdicts change, ~4 % at 6 h, ~1 % at 36 h. So an alert is raised '
                    f'when an hour is {ALERT_DELAY_H} h old (hollow markers = waiting) and '
                    f'confirmed at {CONFIRM_H} h. Withdrawn alerts stay in the log, greyed out.'
                    f'</div>', unsafe_allow_html=True)
    if step:
        ss.cr_cursor += speed

    @st.fragment(run_every=1.2 if ss.cr_playing else None)
    def live():
        if ss.cr_playing:
            ss.cr_cursor = min(ss.cr_cursor + speed, len(bench) - 1)
        cur = ss.cr_cursor
        now = bench["timestamp"].iloc[cur]
        disp_h = 7 * 24
        win = bench.iloc[max(0, cur - CONTEXT_H - disp_h):cur + 1].reset_index(drop=True)
        t0 = time.time()
        res = eng.analyse(win)
        ms = (time.time() - t0) * 1000
        update_incidents(res, now)
        shown = win["timestamp"] >= now - pd.Timedelta(hours=disp_h)

        # ---- top row: clock + station + 3 sensors
        cols = st.columns([1.2, 1, 1, 1, 1])
        with cols[0]:
            card("Station clock", f"{now:%d %b %Y}", f"{now:%H:%M} · analysed in {ms:.0f} ms")
        worst = ("Healthy", 100.0)
        for c, col in zip(cols[1:4], SENSORS):
            settled = res[col][res[col]["timestamp"] <= now - pd.Timedelta(hours=ALERT_DELAY_H)]
            shi, status = eng.health({col: settled}, col, 24)
            if shi < worst[1]:
                worst = (status, shi)
            v = win[col].iloc[-1]
            vtxt = "no reading" if pd.isna(v) else f"{v:.1f} {UNITS[col]}"
            with c:
                card(f"{NAME[col]}", f"{shi:.0f}",
                     f'<span style="color:{STATUS_COL[status]}">{STATUS_ICON[status]} {status}'
                     f'</span> · now {vtxt}<br>24 h health, to {ALERT_DELAY_H} h ago',
                     STATUS_COL[status])
        with cols[4]:
            live_inc = [i for i in ss.cr_incidents if i["status"] != "withdrawn"]
            card("Station health", f"{worst[1]:.0f}",
                 f'<span style="color:{STATUS_COL[worst[0]]}">{STATUS_ICON[worst[0]]} '
                 f'{worst[0]}</span> · {len(live_inc)} alerts so far', STATUS_COL[worst[0]])

        left, right = st.columns([2.3, 1])
        with left:
            fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                                subplot_titles=[f"{NAME[c]} ({UNITS[c]})" for c in SENSORS])
            for r_i, col in enumerate(SENSORS, start=1):
                r = res[col][shown]
                fig.add_trace(go.Scatter(x=r["timestamp"], y=r["value"], mode="lines",
                                         line=dict(color=C["s1"], width=2), name="reading",
                                         showlegend=r_i == 1), r_i, 1)
                fill = r["value"].mean()
                for newer, name, mk in [(False, "flagged", dict(color=C["s2"], size=8,
                                                                line=dict(color=C["page"], width=1.5))),
                                        (True, "waiting for context", dict(
                                            color="rgba(0,0,0,0)", size=8,
                                            line=dict(color=C["s2"], width=1.5)))]:
                    young = r["timestamp"] > now - pd.Timedelta(hours=ALERT_DELAY_H)
                    f = r[r["flag"] & (young if newer else ~young)]
                    fig.add_trace(go.Scatter(
                        x=f["timestamp"], y=f["value"].fillna(fill), mode="markers", marker=mk,
                        name=name, showlegend=r_i == 1,
                        customdata=np.c_[f["fault_type"], (f["confidence"] * 100).round()],
                        hovertemplate="%{customdata[0]} (%{customdata[1]}%)<extra>" + name +
                                      "</extra>"), r_i, 1)
                if truth:
                    tr = win.loc[shown, f"fault_{SHORT[col]}"]
                    add_bands(fig, win.loc[shown, "timestamp"], tr != "normal", r_i)
            fig.add_vrect(x0=now - pd.Timedelta(hours=CONFIRM_H), x1=now, fillcolor="#ffffff",
                          opacity=0.035, line_width=0, row="all", col=1)
            fig.add_vrect(x0=now - pd.Timedelta(hours=ALERT_DELAY_H), x1=now, fillcolor="#ffffff",
                          opacity=0.05, line_width=0, row="all", col=1)
            base_layout(fig, 560)
            fig.update_annotations(font=dict(size=12, color=C["ink2"]), x=0, xanchor="left")
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False},
                            key=f"cr_chart_{cur}")
        with right:
            st.markdown("**Alert feed**")
            if not ss.cr_incidents:
                st.markdown('<div class="small">No alerts yet.</div>', unsafe_allow_html=True)
            for inc in ss.cr_incidents[::-1][:8]:
                cls = "alert withdrawn" if inc["status"] == "withdrawn" else "alert"
                tk = ""
                if truth:
                    tk = f" · truth: <b>{inc['truth']}</b>"
                st.markdown(
                    f'<div class="{cls}"><div class="t">{inc["start"]:%d %b %H:%M} · '
                    f'{inc["status"]}</div><div class="h">{NAME[inc["sensor"]]}: '
                    f'{inc["fault_type"]} · {inc["confidence"]:.0%}</div>'
                    f'<div class="t">{inc["hours"]} h flagged{tk}</div></div>',
                    unsafe_allow_html=True)
            if truth and ss.cr_incidents:
                done = [i for i in ss.cr_incidents if i["status"] == "confirmed"]
                if done:
                    hit = np.mean([i["truth"] != "none" for i in done])
                    right_type = np.mean([i["truth"] == i["fault_type"] for i in done])
                    st.markdown(f'<div class="small">Confirmed alerts: {len(done)} · real faults '
                                f'{hit:.0%} · fault type right {right_type:.0%}</div>',
                                unsafe_allow_html=True)
        return win, res, now

    win, res, now = live()

    if not ss.cr_playing and ss.cr_incidents:
        st.markdown("### Why? — explain an alert")
        opts = {f'{i["start"]:%d %b %H:%M} · {NAME[i["sensor"]]} · {i["fault_type"]}': i
                for i in ss.cr_incidents[::-1]}
        pick = st.selectbox("Alert", list(opts), label_visibility="collapsed")
        inc = opts[pick]
        with st.spinner("Explaining ..."):
            ts = bench["timestamp"].iloc[inc["peak_abs"]]
            render_explanation(explain_at(bench, inc["sensor"], ts, until=now))
    elif ss.cr_playing:
        st.caption("Pause to explain any alert.")


def update_incidents(res, now):
    """Keep a log of alerts; mark them confirmed / withdrawn as more data arrives."""
    ss = st.session_state
    confirm_after = pd.Timedelta(hours=CONFIRM_H)
    for col in SENSORS:
        r = res[col]
        offset = int(np.flatnonzero(bench["timestamp"] == r["timestamp"].iloc[0])[0])
        recent = r[(r["timestamp"] >= now - pd.Timedelta(hours=7 * 24)) &
                   (r["timestamp"] <= now - pd.Timedelta(hours=ALERT_DELAY_H))]
        for inc in incidents_from(recent, col):
            match = None
            for old in ss.cr_incidents:
                if old["sensor"] == col and inc["start"] <= old["end"] + pd.Timedelta(hours=2) \
                        and inc["end"] >= old["start"] - pd.Timedelta(hours=2):
                    match = old
                    break
            if match is None:
                inc["status"] = "provisional"
                inc["peak_abs"] = offset + inc["peak_row"]
                ss.cr_incidents.append(inc)
                match = inc
            else:
                match["start"] = min(match["start"], inc["start"])
                match["end"] = max(match["end"], inc["end"])
                match.update(hours=max(match["hours"], inc["hours"]),
                             fault_type=inc["fault_type"], confidence=inc["confidence"],
                             peak_abs=offset + inc["peak_row"])
                if match["status"] == "withdrawn":
                    match["status"] = "provisional"
        # status updates for this sensor's incidents inside the window
        for old in ss.cr_incidents:
            if old["sensor"] != col or old["status"] == "confirmed":
                continue
            span = r[(r["timestamp"] >= old["start"]) & (r["timestamp"] <= old["end"]) &
                     (r["timestamp"] <= now - pd.Timedelta(hours=ALERT_DELAY_H))]
            if len(span) and not span["flag"].any():
                old["status"] = "withdrawn"
            elif old["end"] < now - confirm_after:
                old["status"] = "confirmed"
            tr = bench.loc[(bench["timestamp"] >= old["start"]) & (bench["timestamp"] <= old["end"]),
                           f"fault_{SHORT[col]}"]
            tv = tr[tr != "normal"]
            old["truth"] = tv.value_counts().index[0] if len(tv) else "none"


def page_playground():
    st.markdown("## 🧪 Break the sensor")
    st.caption("Pick a clean stretch of data, break one sensor in any way you like, and watch the "
               "saved models find it — or hide the fault and let the system guess it.")
    base = load_base()
    ss = st.session_state
    left, right = st.columns([1, 2.6])
    with left:
        day = st.date_input("10-day window starting", value=pd.Timestamp("2019-07-10"),
                            min_value=pd.Timestamp("2018-01-20"), max_value=pd.Timestamp("2020-05-25"))
        col = st.selectbox("Sensor", SENSORS, format_func=lambda c: NAME[c])
        ftype = st.selectbox("Fault type", FAULT_TYPES)
        start_h = st.slider("Fault starts after (hours)", 0, 220, 96, step=1)
        dur_default = {"spike": 1, "stuck": 24, "drift": 120, "offset": 48, "noise": 24,
                       "dropout": 8}[ftype]
        dur = 1 if ftype == "spike" else st.slider("Duration (hours)", 2, 168, dur_default)
        mag = None
        if ftype in FAULT_DEFAULTS[col]:
            dflt = FAULT_DEFAULTS[col][ftype]
            label = "Noise level (sd)" if ftype == "noise" else \
                ("Total drift" if ftype == "drift" else "Size")
            mag = st.slider(f"{label} ({UNITS[col]})", -3 * dflt if ftype != "noise" else 0.1,
                            3 * dflt, float(dflt), step=float(dflt) / 10)
        go_btn = st.button("💥 Break it & detect", type="primary", use_container_width=True)
        surprise = st.button("🎲 Surprise me (hidden fault)", use_container_width=True)
    if surprise:
        rng = np.random.default_rng()
        col = SENSORS[rng.integers(3)]
        ftype = FAULT_TYPES[rng.integers(6)]
        dur = 1 if ftype == "spike" else int(rng.integers(*{"stuck": (6, 49), "drift": (48, 169),
                                                            "offset": (12, 97), "noise": (6, 49),
                                                            "dropout": (1, 25)}[ftype]))
        mag = None if ftype not in FAULT_DEFAULTS[col] else \
            float(FAULT_DEFAULTS[col][ftype] * rng.uniform(0.6, 1.4) *
                  (1 if ftype == "noise" else rng.choice([-1, 1])))
        start_h = int(rng.integers(24, 230 - dur)) if dur < 200 else 24
        ss.pg = dict(col=col, ftype=ftype, dur=dur, mag=mag, start_h=start_h, day=day,
                     hidden=True)
    elif go_btn:
        ss.pg = dict(col=col, ftype=ftype, dur=dur, mag=mag, start_h=start_h, day=day,
                     hidden=False)
    if "pg" not in ss:
        with right:
            st.info("Choose a fault on the left and press **Break it & detect**.")
        return
    p = ss.pg
    t0 = pd.Timestamp(p["day"])
    w = base[(base["timestamp"] >= t0 - pd.Timedelta(hours=CONTEXT_H)) &
             (base["timestamp"] < t0 + pd.Timedelta(days=10))].reset_index(drop=True)
    w = w.drop(columns=[c for c in w.columns if c.startswith(("fault_", "event_"))])
    first = int(np.flatnonzero(w["timestamp"] >= t0)[0])
    s_idx = first + p["start_h"]
    broken = inject_fault(w, p["col"], p["ftype"], s_idx, p["dur"], p["mag"])
    clean_res = eng.analyse(w, sensors=[p["col"]])[p["col"]]
    res = eng.analyse(broken, sensors=[p["col"]])
    r = res[p["col"]]
    truth = broken[f"fault_{SHORT[p['col']]}"] != "normal"
    show = broken["timestamp"] >= t0
    fault_flags = r.loc[truth, "flag"]
    share = float(fault_flags.mean())
    detected = share >= 0.2
    first_flag = r.loc[truth & r["flag"], "timestamp"]
    delay = (first_flag.iloc[0] - r.loc[truth, "timestamp"].iloc[0]).total_seconds() / 3600 \
        if len(first_flag) else None
    if len(first_flag):
        ft_votes = r.loc[truth & r["flag"], "fault_type"].value_counts()
        pred_type = ft_votes.index[0]
        conf = float(r.loc[truth & r["flag"] & (r["fault_type"] == pred_type), "confidence"].mean())
    else:
        pred_type, conf = "—", 0.0
    false_alarms = int((r["flag"] & ~truth & show).sum())
    base_fa = int((clean_res["flag"] & show).sum())
    shi_b = 100 * (1 - r.loc[show, "penalty"].mean())
    shi_c = 100 * (1 - clean_res.loc[show, "penalty"].mean())

    with right:
        hidden = p["hidden"] and not ss.get("pg_reveal", False)
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            card("Detected?", "Yes ✓" if detected else ("Partly" if share > 0 else "No ✗"),
                 f"{share:.0%} of faulty hours flagged",
                 C["good"] if detected else (C["warn"] if share > 0 else C["crit"]))
        with k2:
            card("Time to first flag", "—" if delay is None else f"{delay:.0f} h",
                 "after the fault started")
        with k3:
            right_type = pred_type == p["ftype"]
            card("AI's diagnosis", pred_type, f"{conf:.0%} confidence" +
                 ("" if hidden else (" · correct ✓" if right_type else f" · truth: {p['ftype']}")),
                 None if hidden else (C["good"] if right_type else C["crit"]))
        with k4:
            card("Health index (10 days)", f"{shi_b:.0f}",
                 f"{shi_c:.0f} before the fault · {false_alarms} flags outside the fault")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=w.loc[show, "timestamp"], y=w.loc[show, p["col"]],
                                 line=dict(color=C["truth"], width=1.5, dash="dot"),
                                 name="true value (before breaking)"))
        fig.add_trace(go.Scatter(x=broken.loc[show, "timestamp"], y=broken.loc[show, p["col"]],
                                 line=dict(color=C["s1"], width=2), name="what the sensor sent"))
        f = r[r["flag"] & show]
        fig.add_trace(go.Scatter(
            x=f["timestamp"], y=f["value"].fillna(w.loc[f.index, p["col"]]), mode="markers",
            marker=dict(color=C["s2"], size=9, line=dict(color=C["page"], width=1.5)),
            name="flagged by the system",
            customdata=np.c_[f["fault_type"], (f["confidence"] * 100).round()],
            hovertemplate="%{customdata[0]} (%{customdata[1]}%)<extra></extra>"))
        if not hidden:
            add_bands(fig, broken.loc[show, "timestamp"], truth[show], None)
        base_layout(fig, 360)
        fig.update_yaxes(title=f"{NAME[p['col']]} ({UNITS[p['col']]})")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        if p["hidden"]:
            if not ss.get("pg_reveal", False):
                if st.button("Reveal the injected fault"):
                    ss.pg_reveal = True
                    st.rerun()
            else:
                mag = "" if p["mag"] is None else f", size {p['mag']:+.1f} {UNITS[p['col']]}"
                st.success(f"Injected: **{p['ftype']}** on **{NAME[p['col']]}**, "
                           f"{p['dur']} h{mag}.")
        if len(first_flag):
            i_peak = int(r.loc[truth & r["flag"], "confidence"].idxmax())
            with st.expander("Why? — explanation for the strongest flag inside the fault",
                             expanded=True):
                render_explanation(eng.explain(broken, res, p["col"], i_peak))
    if surprise or go_btn:
        ss.pg_reveal = False


def page_explorer():
    st.markdown("## 🔎 Incident explorer — test period 2019-01 → 2020-06")
    h = load_hourly()
    h = h[h["split"] == "test"]
    col = st.radio("Sensor", SENSORS, format_func=lambda c: NAME[c], horizontal=True)
    sh = SHORT[col]
    r = pd.DataFrame({"timestamp": h["timestamp"], "flag": h[f"{sh}_flag"] == 1,
                      "fault_type": h[f"{sh}_pred_type"], "confidence": h[f"{sh}_confidence"]})
    r = r.reset_index(drop=True)
    incs = incidents_from(r, col)
    tv = h[f"{sh}_true_type"].reset_index(drop=True)
    rows = []
    for inc in incs:
        span = tv[(r["timestamp"] >= inc["start"]) & (r["timestamp"] <= inc["end"])]
        t = span[span != "normal"]
        rows.append(dict(start=inc["start"], hours=inc["hours"], predicted=inc["fault_type"],
                         confidence=round(inc["confidence"], 2),
                         injected=t.value_counts().index[0] if len(t) else "none (false alarm)",
                         peak=r["timestamp"].iloc[inc["peak_row"]]))
    tab = pd.DataFrame(rows)
    st.caption(f"{len(tab)} incidents (flagged hours ≤ 2 h apart). Select one to see why.")
    sel = st.dataframe(tab.drop(columns="peak"), use_container_width=True, height=280,
                       on_select="rerun", selection_mode="single-row", hide_index=True)
    picked = sel.selection.rows[0] if sel.selection.rows else 0
    if len(tab):
        with st.spinner("Explaining ..."):
            render_explanation(explain_at(bench, col, tab["peak"].iloc[picked]))


def page_results():
    st.markdown("## 📊 Results — test period 2019-01 → 2020-06")
    det = load_table("model_detection_metrics.csv")
    choice = load_table("model_final_detector_choice.csv")
    te = det[det["split"] == "test"].copy()
    hyb = te[te["model"] == "hybrid"].set_index("sensor")
    cols = st.columns(3)
    for c, col in zip(cols, SENSORS):
        k = choice.set_index("sensor").loc[col, "hybrid_ml_model"]
        with c:
            card(NAME[col], f"F1 {hyb.loc[col, 'f1']:.2f}",
                 f"final detector: rules + {MODEL_NAME.get(k, k)}" if k != "none" else
                 "final detector: rules only")
    st.markdown("#### Every detector compared (F1, test)")
    piv = te.pivot(index="model", columns="sensor", values="f1")[SENSORS]
    order = [m for m in ["rules", "iforest", "autoenc", "xreg", "lstm_ae", "transformer",
                         "spatial", "ensemble", "hybrid"] if m in piv.index]
    piv = piv.loc[order]
    fig = go.Figure()
    shades = [C["s1"], "#7fb2ef", "#c4dbf8"]
    for s, col in enumerate(SENSORS):
        fig.add_trace(go.Bar(x=[MODEL_NAME.get(m, m) if m not in ("rules", "hybrid") else m
                                for m in piv.index], y=piv[col], name=NAME[col],
                             marker_color=shades[s],
                             hovertemplate="%{x}: F1 %{y:.2f}<extra>" + NAME[col] + "</extra>"))
    base_layout(fig, 340).update_layout(barmode="group", hovermode="closest")
    fig.update_yaxes(range=[0, 1], title="F1 (test)")
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    show = te[["sensor", "model", "precision", "recall", "f1", "pr_auc",
               "false_alarms_per_1000h", "event_recall"]].copy()
    show["sensor"] = show["sensor"].map(NAME)
    st.dataframe(show, use_container_width=True, hide_index=True)
    for name, title in [("model_diagnosis_metrics.csv", "Fault diagnosis"),
                        ("model_health_index_eval.csv", "Sensor Health Index vs truth"),
                        ("model_deep_training.csv", "Deep-learning models (training)"),
                        ("model_spatial_check.csv", "Neighbour-station check")]:
        t = load_table(name)
        if t is not None:
            st.markdown(f"#### {title}")
            st.dataframe(t, use_container_width=True, hide_index=True)
    figs = sorted(FIG_DIR.glob("m0*.png"))
    if figs:
        st.markdown("#### Figures")
        pick = st.selectbox("Figure", figs, format_func=lambda p: p.stem)
        st.image(str(pick))


PAGES = {"🛰️ Control room": page_control_room, "🧪 Break the sensor": page_playground,
         "🔎 Incident explorer": page_explorer, "📊 Results": page_results}
try:
    import spatial_page                       # added when neighbour data exists
    PAGES["🗺️ Neighbour stations"] = spatial_page.render
except Exception:
    pass
with st.sidebar:
    st.markdown("# AWS Sensor Health")
    page = st.radio("Page", list(PAGES), label_visibility="collapsed")
PAGES[page]()
