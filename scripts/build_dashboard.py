"""Step M5: build the offline monitoring dashboard.

    python scripts/build_dashboard.py

Writes outputs/dashboard/aws_dashboard.html — one self-contained file (data, styles
and chart code inside, no internet or installs needed). Open it in any browser.

Reads (produced by run_modeling.py):
  data/benchmark/sensor_health_hourly.csv, sensor_health_daily.csv
  outputs/tables/model_detection_metrics.csv, model_diagnosis_metrics.csv,
  model_final_detector_choice.csv, model_health_index_eval.csv
"""
import json

import numpy as np
import pandas as pd

from common import BENCH_DIR, TABLE_DIR, ROOT, SENSORS, SHORT, UNITS

OUT_DIR = ROOT / "outputs" / "dashboard"
TYPES = ["normal", "spike", "stuck", "drift", "offset", "noise", "dropout"]
CODE = {t: i for i, t in enumerate(TYPES)}
MERGE_GAP_H = 2   # flagged hours at most 2 h apart belong to the same incident


PARTNER_NAME = {"xreg": "regression", "transformer": "Transformer", "lstm_ae": "LSTM autoencoder",
                "spatial": "neighbour check", "iforest": "Isolation Forest",
                "autoenc": "autoencoder", "ensemble": "ensemble"}

def incidents(h, sh):
    """Group consecutive flagged hours into incidents."""
    idx = np.flatnonzero(h[f"{sh}_flag"].to_numpy() == 1)
    out = []
    if len(idx) == 0:
        return out
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > MERGE_GAP_H) + 1)
    pred, conf, true = (h[f"{sh}_pred_type"].to_numpy(), h[f"{sh}_confidence"].to_numpy(),
                        h[f"{sh}_true_type"].to_numpy())
    for g in groups:
        span = np.arange(g[0], g[-1] + 1)
        flagged = g
        p = pd.Series(pred[flagged]).value_counts().index[0]
        t_all = pd.Series(true[span])
        t_fault = t_all[t_all != "normal"]
        t = t_fault.value_counts().index[0] if len(t_fault) else "normal"
        out.append([int(g[0]), int(g[-1]), int(len(flagged)), CODE[p],
                    round(float(conf[flagged].mean()), 3), CODE[t]])
    return out


def main():
    h = pd.read_csv(BENCH_DIR / "sensor_health_hourly.csv", parse_dates=["timestamp"])
    d = pd.read_csv(BENCH_DIR / "sensor_health_daily.csv", parse_dates=["date"])
    assert h["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()

    det = pd.read_csv(TABLE_DIR / "model_detection_metrics.csv")
    diag = pd.read_csv(TABLE_DIR / "model_diagnosis_metrics.csv").set_index("sensor")
    choice = pd.read_csv(TABLE_DIR / "model_final_detector_choice.csv").set_index("sensor")
    shi_ev = pd.read_csv(TABLE_DIR / "model_health_index_eval.csv").set_index("sensor")

    data = {
        "t0": h["timestamp"].iloc[0].strftime("%Y-%m-%dT%H:%M:%S"),
        "n": len(h),
        "valEnd": int((h["split"] == "val").sum()),   # index of first test hour
        "types": TYPES,
        "d0": d["date"].iloc[0].strftime("%Y-%m-%d"),
        "sensors": [],
    }
    test = det[det["split"] == "test"]
    for col in SENSORS:
        sh = SHORT[col]
        v = h[f"{sh}_value"].round(2)
        k = choice.loc[col, "hybrid_ml_model"]
        perf = test[test["sensor"] == col].set_index("model")
        data["sensors"].append({
            "key": sh, "name": col.replace("_", " ").capitalize(), "unit": UNITS[col],
            "v": [None if pd.isna(x) else float(x) for x in v],
            "f": h[f"{sh}_flag"].astype(int).tolist(),
            "p": h[f"{sh}_pred_type"].map(CODE).astype(int).tolist(),
            "c": (h[f"{sh}_confidence"] * 100).round().astype(int).tolist(),
            "tt": h[f"{sh}_true_type"].map(CODE).astype(int).tolist(),
            "shi": d[f"{sh}_shi"].tolist(),
            "shi7": d[f"{sh}_shi_7d"].tolist(),
            "th": d[f"{sh}_true_health"].tolist(),
            "inc": incidents(h, sh),
            "perf": {
                "final": "rules only" if k == "none" else f"rules + {PARTNER_NAME.get(k, k)}",
                "models": {m: {c: round(float(perf.loc[m, c]), 4) for c in
                               ["precision", "recall", "f1", "false_alarms_per_1000h",
                                "event_recall"]} for m in perf.index},
                "diag_hours": round(float(diag.loc[col, "A_accuracy"]), 4),
                "diag_events": round(float(diag.loc[col, "C_event_accuracy"]), 4),
                "diag_n_events": int(diag.loc[col, "C_events_flagged"]),
                "shi_r": float(shi_ev.loc[col, "spearman_r"]),
                "shi_caught": float(shi_ev.loc[col, "unhealthy_days_caught"]),
                "shi_false": int(shi_ev.loc[col, "false_warning_days"]),
                "shi_mae": float(shi_ev.loc[col, "mae_points"]),
            },
        })

    html = TEMPLATE.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "aws_dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"Dashboard written: {out} ({out.stat().st_size / 1e6:.1f} MB)")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AWS Sensor Health Dashboard</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s2: #eb6834; --truth: #c3c2b7;
  --good: #0ca30c; --warning: #fab219; --critical: #d03b3b;
  --band-good: rgba(12,163,12,0.07); --band-warn: rgba(250,178,25,0.11); --band-crit: rgba(208,59,59,0.07);
  --chip: #f0efec;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --s1: #3987e5; --s2: #d95926; --truth: #52514e;
    --band-good: rgba(12,163,12,0.12); --band-warn: rgba(250,178,25,0.12); --band-crit: rgba(208,59,59,0.14);
    --chip: #2c2c2a;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --truth: #52514e;
  --band-good: rgba(12,163,12,0.12); --band-warn: rgba(250,178,25,0.12); --band-crit: rgba(208,59,59,0.14);
  --chip: #2c2c2a;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
.wrap { max-width: 1240px; margin: 0 auto; padding: 20px 16px 48px; }
header { display: flex; gap: 16px; align-items: flex-start; justify-content: space-between; flex-wrap: wrap; }
h1 { font-size: 22px; margin: 0 0 4px; font-weight: 650; }
h2 { font-size: 15px; margin: 0; font-weight: 600; }
.sub { color: var(--ink-2); margin: 0; max-width: 820px; }
.note { margin-top: 10px; padding: 8px 12px; border: 1px solid var(--border); border-radius: 8px;
  background: var(--surface); color: var(--ink-2); font-size: 13px; max-width: 900px; }
.note b { color: var(--ink); }
button, select, input { font: inherit; color: var(--ink); }
.btn { background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 6px 12px; cursor: pointer; }
.btn:hover { background: var(--chip); }
.filters { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; margin: 18px 0 14px; }
.seg { display: inline-flex; flex-wrap: wrap; max-width: 100%; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: var(--surface); }
.seg button { border: 0; background: transparent; padding: 6px 12px; cursor: pointer; }
.seg button + button { border-left: 1px solid var(--border); }
.seg button[aria-pressed="true"] { background: var(--chip); font-weight: 600; }
.flabel { color: var(--muted); font-size: 12px; margin-right: 6px; }
.fgroup { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }
select, input[type=date] { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 5px 8px; }
label.chk { display: inline-flex; gap: 6px; align-items: center; color: var(--ink-2); cursor: pointer; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 14px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
.tile .lab { color: var(--ink-2); font-size: 12.5px; }
.tile .val { font-size: 26px; font-weight: 600; margin-top: 2px; }
.tile .hint { color: var(--muted); font-size: 12px; }
.tile.hero .val { font-size: 48px; line-height: 1.05; }
.status { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; color: var(--ink); }
.status svg { width: 16px; height: 16px; flex: none; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 14px 10px; margin-bottom: 14px; }
.card-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 6px; }
.card .cap { color: var(--muted); font-size: 12.5px; }
.legend { display: flex; gap: 14px; flex-wrap: wrap; color: var(--ink-2); font-size: 12.5px; }
.key { display: inline-flex; align-items: center; gap: 6px; }
.key i { display: inline-block; }
.k-line { width: 16px; height: 2px; border-radius: 1px; }
.k-dot { width: 9px; height: 9px; border-radius: 50%; }
.k-bar { width: 14px; height: 8px; border-radius: 2px; }
.chart { position: relative; width: 100%; }
.chart canvas { display: block; width: 100%; }
.tip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; padding: 8px 10px; font-size: 12.5px; box-shadow: 0 4px 16px rgba(0,0,0,0.12);
  min-width: 170px; display: none; z-index: 5; }
.tip .t { color: var(--muted); margin-bottom: 4px; }
.tip .r { display: flex; align-items: center; gap: 8px; justify-content: space-between; }
.tip .r b { font-weight: 600; color: var(--ink); }
.tip .r span { color: var(--ink-2); }
.grid2 { display: grid; grid-template-columns: minmax(0, 1fr); gap: 14px; }
.grid2 > *, .card { min-width: 0; }
@media (max-width: 560px) { .tile.hero .val { font-size: 40px; } .fgroup input[type=date] { width: 9.5em; } }
@media (min-width: 980px) { .grid2 { grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); } }
.tablewrap { max-height: 360px; overflow: auto; border-top: 1px solid var(--grid); }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--grid); white-space: nowrap; }
th { color: var(--ink-2); font-weight: 600; position: sticky; top: 0; background: var(--surface); white-space: normal; vertical-align: bottom; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
tr.clickable { cursor: pointer; }
tr.clickable:hover td { background: var(--chip); }
.muted { color: var(--muted); }
details summary { cursor: pointer; color: var(--ink-2); font-size: 13px; margin: 6px 0; }
.explain { color: var(--ink-2); font-size: 13px; }
.explain code { background: var(--chip); padding: 1px 5px; border-radius: 4px; }
.empty { color: var(--muted); padding: 14px 0; }
footer { color: var(--muted); font-size: 12px; margin-top: 18px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>AWS Sensor Health Dashboard</h1>
      <p class="sub">Anomaly detection, probable fault diagnosis and Sensor Health Index for hourly weather-station data, Mahabaleshwar, Jan 2018 – Jun 2020.</p>
      <div class="note"><b>Data note:</b> values are Open-Meteo <b>modelled</b> hourly weather for the Mahabaleshwar coordinates, not the HACPL station's own sensor record. Every fault shown is <b>injected by code</b> with a known type, so detections can be checked against the truth. 2018 = validation year (thresholds chosen); 2019–2020 = test.</div>
    </div>
    <button class="btn" id="themeBtn" type="button" aria-label="Switch light or dark theme">Theme</button>
  </header>

  <div class="filters" role="group" aria-label="Filters">
    <div class="fgroup"><span class="flabel">Date range</span>
      <select id="preset" aria-label="Date range preset">
        <option value="test">Test period (2019 – Jun 2020)</option>
        <option value="val">Validation year (2018)</option>
        <option value="all">All (2018 – Jun 2020)</option>
        <option value="last90">Last 90 days</option>
        <option value="last30">Last 30 days</option>
        <option value="custom">Custom…</option>
      </select>
      <input type="date" id="from" aria-label="From date">
      <span class="muted">to</span>
      <input type="date" id="to" aria-label="To date">
    </div>
    <div class="fgroup"><span class="flabel">Sensor</span><div class="seg" id="sensorSeg"></div></div>
    <label class="chk"><input type="checkbox" id="truthChk" checked> Show injected (true) faults</label>
  </div>

  <div class="tiles" id="tiles"></div>

  <div class="card">
    <div class="card-head">
      <h2 id="readTitle">Readings</h2>
      <div class="legend">
        <span class="key"><i class="k-line" style="background:var(--s1)"></i>Reading</span>
        <span class="key"><i class="k-dot" style="background:var(--s2)"></i>Flagged by detector</span>
      </div>
    </div>
    <div class="cap">Drag across the chart to zoom into a period; double-click to go back to the preset.</div>
    <div class="chart" id="readChart"><canvas height="260"></canvas><div class="tip"></div></div>
  </div>

  <div class="card">
    <div class="card-head">
      <h2>Fault timeline by type</h2>
      <div class="legend">
        <span class="key"><i class="k-bar" style="background:var(--s2)"></i>Detected — predicted type</span>
        <span class="key" id="truthKey"><i class="k-bar" style="background:var(--truth)"></i>Injected — true type</span>
      </div>
    </div>
    <div class="cap">Each row is one fault type. An orange mark in a row means the detector flagged that hour and the diagnosis model named that type.</div>
    <div class="chart" id="laneChart"><canvas height="200"></canvas><div class="tip"></div></div>
  </div>

  <div class="grid2">
    <div class="card">
      <div class="card-head">
        <h2>Sensor Health Index (daily)</h2>
        <div class="legend">
          <span class="key"><i class="k-line" style="background:var(--s1)"></i>Health index</span>
          <span class="key" id="truthKey2"><i class="k-line" style="background:var(--muted)"></i>True health (from labels)</span>
        </div>
      </div>
      <div class="cap">0–100 per day. Bands: Healthy ≥ 90 · Watch 70–90 · Faulty &lt; 70.</div>
      <div class="chart" id="shiChart"><canvas height="240"></canvas><div class="tip"></div></div>
      <details><summary>Show daily health table</summary><div class="tablewrap" id="shiTable"></div></details>
    </div>
    <div class="card">
      <div class="card-head"><h2>Detected incidents</h2><span class="cap" id="incCount"></span></div>
      <div class="cap">Flagged hours up to 2 h apart are grouped into one incident. Click a row to zoom to it.</div>
      <div class="tablewrap" id="incTable"></div>
    </div>
  </div>

  <div class="card">
    <div class="card-head"><h2>Model performance on the test period (Jan 2019 – Jun 2020)</h2><span class="cap">Fixed results from the saved evaluation; not affected by the filters.</span></div>
    <div class="tablewrap" style="max-height:none" id="perfTable"></div>
    <details><summary>All detectors compared (selected sensor)</summary><div class="tablewrap" style="max-height:none" id="modelTable"></div></details>
    <details open><summary>How the Sensor Health Index is computed</summary>
      <div class="explain">
        <p>1. Every hour flagged by the final detector gets a fault type and confidence from the diagnosis model (missing readings are always <i>dropout</i>, confidence 1).<br>
        2. Hourly penalty = severity of that type × confidence. Severity: stuck, dropout <code>1.0</code> · drift, offset <code>0.8</code> · noise <code>0.6</code> · spike <code>0.5</code>.<br>
        3. Daily index = 100 × (1 − average hourly penalty over the day). Status: Healthy ≥ 90, Watch 70–90, Faulty &lt; 70.<br>
        4. Checked against "true health", the same formula applied to the injected labels.</p>
      </div>
    </details>
  </div>
  <footer>Generated by scripts/build_dashboard.py from the saved model outputs. Works offline; no data leaves this file.</footer>
</div>

<script>
const DATA = /*__DATA__*/null;
const HOUR = 3600e3, DAY = 86400e3;
const T0 = new Date(DATA.t0).getTime();
const D0 = new Date(DATA.d0 + "T00:00:00").getTime();
const N = DATA.n;
const TYPES = DATA.types;
const LANE_TYPES = TYPES.slice(1);
const state = { s: 0, a: DATA.valEnd, b: N - 1, preset: "test", truth: true };

const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const fmtDate = t => new Date(t).toLocaleDateString("en-GB", { day: "2-digit", month: "short", year: "numeric" });
const fmtDT = t => new Date(t).toLocaleString("en-GB", { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
const isoDay = t => { const d = new Date(t); return d.getFullYear() + "-" + String(d.getMonth() + 1).padStart(2, "0") + "-" + String(d.getDate()).padStart(2, "0"); };
const tOf = i => T0 + i * HOUR;
const iOf = t => Math.max(0, Math.min(N - 1, Math.round((t - T0) / HOUR)));
const dayIdx = i => Math.floor((tOf(i) - D0) / DAY);
const S = () => DATA.sensors[state.s];
const el = (tag, attrs = {}, text) => { const e = document.createElement(tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };

const ICON = {
  Healthy: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="var(--good)"/><path d="M4.5 8.2l2.3 2.3 4.7-4.9" stroke="#fff" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  Watch: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.5l7 12.5H1z" fill="var(--warning)"/><path d="M8 6v4" stroke="#0b0b0b" stroke-width="1.7" stroke-linecap="round"/><circle cx="8" cy="12" r="0.95" fill="#0b0b0b"/></svg>',
  Faulty: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="var(--critical)"/><path d="M5.3 5.3l5.4 5.4M10.7 5.3l-5.4 5.4" stroke="#fff" stroke-width="1.8" stroke-linecap="round"/></svg>'
};
const statusOf = v => v >= 90 ? "Healthy" : v >= 70 ? "Watch" : "Faulty";
function statusNode(v) { const s = el("span", { class: "status" }); s.innerHTML = ICON[statusOf(v)]; s.appendChild(document.createTextNode(statusOf(v))); return s; }

/* ---------------- filters ---------------- */
function applyPreset(p) {
  state.preset = p;
  if (p === "test") { state.a = DATA.valEnd; state.b = N - 1; }
  else if (p === "val") { state.a = 0; state.b = DATA.valEnd - 1; }
  else if (p === "all") { state.a = 0; state.b = N - 1; }
  else if (p === "last90") { state.b = N - 1; state.a = Math.max(0, N - 90 * 24); }
  else if (p === "last30") { state.b = N - 1; state.a = Math.max(0, N - 30 * 24); }
}
function setRange(a, b, fromUser) {
  state.a = Math.max(0, Math.min(a, b)); state.b = Math.min(N - 1, Math.max(a, b));
  if (state.b - state.a < 24) state.b = Math.min(N - 1, state.a + 24);
  if (fromUser) { state.preset = "custom"; document.getElementById("preset").value = "custom"; }
  render();
}
function buildFilters() {
  const seg = document.getElementById("sensorSeg");
  DATA.sensors.forEach((s, i) => {
    const b = el("button", { type: "button", "aria-pressed": i === state.s ? "true" : "false" }, s.name);
    b.addEventListener("click", () => { state.s = i; [...seg.children].forEach((c, j) => c.setAttribute("aria-pressed", j === i ? "true" : "false")); render(); });
    seg.appendChild(b);
  });
  const preset = document.getElementById("preset"), from = document.getElementById("from"), to = document.getElementById("to");
  from.min = to.min = isoDay(tOf(0)); from.max = to.max = isoDay(tOf(N - 1));
  preset.addEventListener("change", () => { if (preset.value !== "custom") { applyPreset(preset.value); render(); } });
  const onDate = () => { if (!from.value || !to.value) return; setRange(iOf(new Date(from.value + "T00:00:00").getTime()), iOf(new Date(to.value + "T23:00:00").getTime()), true); };
  from.addEventListener("change", onDate); to.addEventListener("change", onDate);
  document.getElementById("truthChk").addEventListener("change", e => { state.truth = e.target.checked; render(); });
}

/* ---------------- tiles ---------------- */
function tile(label, value, hint, hero) {
  const t = el("div", { class: "tile" + (hero ? " hero" : "") });
  t.appendChild(el("div", { class: "lab" }, label));
  const v = el("div", { class: "val" }); if (value instanceof Node) v.appendChild(value); else v.textContent = value;
  t.appendChild(v); if (hint) { const h = el("div", { class: "hint" }); if (hint instanceof Node) h.appendChild(hint); else h.textContent = hint; t.appendChild(h); }
  return t;
}
function renderTiles() {
  const s = S(), box = document.getElementById("tiles"); box.replaceChildren();
  let flagged = 0, tp = 0, fault = 0;
  for (let i = state.a; i <= state.b; i++) { const f = s.f[i], tr = s.tt[i] !== 0; flagged += f; if (tr) fault++; if (f && tr) tp++; }
  const d1 = dayIdx(state.a), d2 = dayIdx(state.b); let sum = 0, nd = 0, watch = 0, faulty = 0;
  for (let d = d1; d <= d2; d++) { const v = s.shi[d]; if (v == null) continue; sum += v; nd++; if (v < 70) faulty++; else if (v < 90) watch++; }
  const avg = nd ? sum / nd : NaN;
  const inc = s.inc.filter(r => r[1] >= state.a && r[0] <= state.b).length;
  box.appendChild(tile("Average health index", isNaN(avg) ? "–" : avg.toFixed(1), isNaN(avg) ? "" : statusNode(avg), true));
  box.appendChild(tile("Days in Watch / Faulty", watch + " / " + faulty, "out of " + nd + " days"));
  box.appendChild(tile("Flagged hours", flagged.toLocaleString(), ((flagged / (state.b - state.a + 1)) * 100).toFixed(1) + "% of hours in range"));
  box.appendChild(tile("Detected incidents", inc.toLocaleString(), "grouped flagged hours"));
  box.appendChild(tile("Precision in range", flagged ? (100 * tp / flagged).toFixed(0) + "%" : "–", "flagged hours that are truly faulty"));
  box.appendChild(tile("Recall in range", fault ? (100 * tp / fault).toFixed(0) + "%" : "–", "faulty hours that were flagged"));
}

/* ---------------- canvas helpers ---------------- */
function setupCanvas(id) {
  const box = document.getElementById(id), cv = box.querySelector("canvas"), tip = box.querySelector(".tip");
  const h = +cv.getAttribute("height"), w = box.clientWidth, dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); cv.style.height = h + "px";
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { box, cv, tip, ctx, w, h };
}
function niceTicks(lo, hi, n) {
  const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
  return out;
}
function timeTicks(ta, tb, maxN) {
  const span = tb - ta, out = [];
  const steps = [[DAY, "d"], [2 * DAY, "d"], [7 * DAY, "d"], [14 * DAY, "d"], [30 * DAY, "m"], [61 * DAY, "m"], [91 * DAY, "m"], [182 * DAY, "m"], [365 * DAY, "y"]];
  const [step, unit] = steps.find(s => span / s[0] <= maxN) || steps[steps.length - 1];
  if (unit === "d") { let t = new Date(isoDay(ta) + "T00:00:00").getTime(); while (t <= tb) { if (t >= ta) out.push([t, new Date(t).toLocaleDateString("en-GB", { day: "2-digit", month: "short" })]); t += step; } }
  else { const months = Math.round(step / (30 * DAY)) || 12; const d = new Date(ta); let y = d.getFullYear(), m = d.getMonth() + 1;
    if (m > 11) { m = 0; y++; } while (true) { const t = new Date(y, m, 1).getTime(); if (t > tb) break; if (m % months === 0 || months === 1) out.push([t, new Date(t).toLocaleDateString("en-GB", { month: "short", year: "numeric" })]); m++; if (m > 11) { m = 0; y++; } } }
  return out;
}
function drawXAxis(ctx, L, R, yBase, ta, tb, w) {
  ctx.fillStyle = css("--muted"); ctx.font = "11.5px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "top";
  const X = t => L + (t - ta) / (tb - ta) * (R - L);
  for (const [t, lab] of timeTicks(ta, tb, Math.max(3, Math.floor((R - L) / 95)))) { ctx.fillText(lab, X(t), yBase + 6); }
  ctx.strokeStyle = css("--axis"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L, yBase + 0.5); ctx.lineTo(R, yBase + 0.5); ctx.stroke();
}
function showTip(tip, x, y, w, title, rows) {
  tip.replaceChildren(el("div", { class: "t" }, title));
  for (const [val, lab, color] of rows) {
    const r = el("div", { class: "r" }); const left = el("span", { class: "key" });
    if (color) { const k = el("i", { class: "k-line" }); k.style.background = color; left.appendChild(k); }
    left.appendChild(document.createTextNode(lab)); r.appendChild(left); r.appendChild(el("b", {}, val)); tip.appendChild(r);
  }
  tip.style.display = "block";
  const tw = tip.offsetWidth; tip.style.left = Math.min(Math.max(x + 14, 0), w - tw) + "px"; tip.style.top = Math.max(0, y - 10) + "px";
  if (x + 14 + tw > w) tip.style.left = Math.max(0, x - tw - 14) + "px";
}

/* ---------------- readings chart ---------------- */
let readGeom = null;
function renderReadings() {
  const s = S(), c = setupCanvas("readChart"), { ctx, w, h } = c;
  document.getElementById("readTitle").textContent = s.name + " readings (" + s.unit + ")";
  const L = 52, R = w - 12, T = 10, B = h - 26, a = state.a, b = state.b;
  let lo = Infinity, hi = -Infinity;
  for (let i = a; i <= b; i++) { const v = s.v[i]; if (v != null) { if (v < lo) lo = v; if (v > hi) hi = v; } }
  if (!isFinite(lo)) { lo = 0; hi = 1; }
  const pad = (hi - lo) * 0.06 || 1; lo -= pad; hi += pad;
  const ticks = niceTicks(lo, hi, 5); const ta = tOf(a), tb = tOf(b);
  const X = i => L + (i - a) / Math.max(1, b - a) * (R - L), Y = v => B - (v - lo) / (hi - lo) * (B - T);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1; ctx.fillStyle = css("--muted"); ctx.font = "11.5px system-ui, sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const t of ticks) { const y = Math.round(Y(t)) + 0.5; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(R, y); ctx.stroke(); ctx.fillText(t, L - 6, y); }
  if (state.truth) {  // shaded spans where a fault was injected
    ctx.fillStyle = css("--truth"); ctx.globalAlpha = 0.35; let st = -1;
    for (let i = a; i <= b + 1; i++) { const on = i <= b && s.tt[i] !== 0; if (on && st < 0) st = i; if (!on && st >= 0) { const x1 = X(st) - 0.5, x2 = X(i - 1) + 0.5; ctx.fillRect(x1, T, Math.max(1.5, x2 - x1), B - T); st = -1; } }
    ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = css("--s1"); ctx.lineWidth = 1.5; ctx.lineJoin = "round"; ctx.lineCap = "round";
  const n = b - a + 1, cols = R - L;
  if (n > cols * 2) {  // dense: min/max per pixel column
    ctx.beginPath();
    for (let px = 0; px < cols; px++) {
      const i1 = a + Math.floor(px / cols * n), i2 = Math.min(b, a + Math.floor((px + 1) / cols * n));
      let mn = Infinity, mx = -Infinity; for (let i = i1; i <= i2; i++) { const v = s.v[i]; if (v != null) { if (v < mn) mn = v; if (v > mx) mx = v; } }
      if (isFinite(mn)) { ctx.moveTo(L + px + 0.5, Y(mx)); ctx.lineTo(L + px + 0.5, Math.max(Y(mn), Y(mx) + 1)); }
    }
    ctx.stroke();
  } else {
    ctx.lineWidth = 2; ctx.beginPath(); let pen = false;
    for (let i = a; i <= b; i++) { const v = s.v[i]; if (v == null) { pen = false; continue; } if (!pen) { ctx.moveTo(X(i), Y(v)); pen = true; } else ctx.lineTo(X(i), Y(v)); }
    ctx.stroke();
  }
  // flagged markers (missing values drawn on the baseline)
  const surf = css("--surface"), s2 = css("--s2"), rr = n > 3000 ? 3 : 4;
  for (let i = a; i <= b; i++) {
    if (!s.f[i]) continue; const v = s.v[i]; const x = X(i), y = v == null ? B - 4 : Y(v);
    ctx.beginPath(); ctx.arc(x, y, rr + 1.5, 0, 6.283); ctx.fillStyle = surf; ctx.fill();
    ctx.beginPath(); ctx.arc(x, y, rr, 0, 6.283); ctx.fillStyle = s2; ctx.fill();
  }
  drawXAxis(ctx, L, R, B, ta, tb, w);
  readGeom = { L, R, T, B, a, b, X, Y, c };
}
function readingsInteract() {
  const box = document.getElementById("readChart"), cv = box.querySelector("canvas"), tip = box.querySelector(".tip");
  let drag = null, overlay = null;
  const idxAt = x => { const g = readGeom; return Math.round(g.a + (x - g.L) / (g.R - g.L) * (g.b - g.a)); };
  cv.addEventListener("pointermove", e => {
    const g = readGeom; if (!g) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (x < g.L || x > g.R) { tip.style.display = "none"; return; }
    renderReadings(); const ctx = g.c.ctx;
    if (drag != null) { ctx.fillStyle = css("--s1"); ctx.globalAlpha = 0.12; ctx.fillRect(Math.min(drag, x), g.T, Math.abs(x - drag), g.B - g.T); ctx.globalAlpha = 1; }
    const i = Math.max(g.a, Math.min(g.b, idxAt(x))), s = S(), v = s.v[i];
    ctx.strokeStyle = css("--muted"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(Math.round(g.X(i)) + 0.5, g.T); ctx.lineTo(Math.round(g.X(i)) + 0.5, g.B); ctx.stroke();
    const rows = [[v == null ? "missing" : v + " " + s.unit, "Reading", css("--s1")]];
    rows.push([s.f[i] ? TYPES[s.p[i]] + " (" + s.c[i] + "%)" : "no", "Flagged", s.f[i] ? css("--s2") : null]);
    if (state.truth) rows.push([TYPES[s.tt[i]], "Injected fault", null]);
    showTip(tip, x, y, g.c.w, fmtDT(tOf(i)), rows);
  });
  cv.addEventListener("pointerleave", () => { tip.style.display = "none"; if (drag == null) renderReadings(); });
  cv.addEventListener("pointerdown", e => { const r = cv.getBoundingClientRect(); drag = e.clientX - r.left; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointerup", e => {
    if (drag == null) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left;
    if (Math.abs(x - drag) > 6) setRange(idxAt(Math.min(drag, x)), idxAt(Math.max(drag, x)), true);
    drag = null;
  });
  cv.addEventListener("dblclick", () => { const p = state.preset === "custom" ? "test" : state.preset; document.getElementById("preset").value = p; applyPreset(p); render(); });
}

/* ---------------- fault lanes ---------------- */
let laneGeom = null;
function renderLanes() {
  const s = S(), c = setupCanvas("laneChart"), { ctx, w, h } = c;
  const L = 70, R = w - 12, T = 6, B = h - 26, a = state.a, b = state.b, rows = LANE_TYPES.length, rh = (B - T) / rows;
  const X = i => L + (i - a) / Math.max(1, b - a) * (R - L);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "12px system-ui, sans-serif"; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  LANE_TYPES.forEach((t, k) => {
    const y = T + k * rh; ctx.fillStyle = css("--ink-2"); ctx.fillText(t, L - 8, y + rh / 2);
    ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L, Math.round(y + rh) + 0.5); ctx.lineTo(R, Math.round(y + rh) + 0.5); ctx.stroke();
  });
  const pxPer = (R - L) / Math.max(1, b - a), mw = Math.max(2, pxPer);
  if (state.truth) { ctx.fillStyle = css("--truth");
    for (let i = a; i <= b; i++) { const tt = s.tt[i]; if (!tt) continue; const y = T + (tt - 1) * rh; ctx.fillRect(X(i) - mw / 2, y + rh * 0.52, mw, rh * 0.3); } }
  ctx.fillStyle = css("--s2");
  for (let i = a; i <= b; i++) { if (!s.f[i]) continue; const y = T + (s.p[i] - 1) * rh; ctx.fillRect(X(i) - mw / 2, y + rh * 0.16, mw, rh * 0.32); }
  drawXAxis(ctx, L, R, B, tOf(a), tOf(b), w);
  laneGeom = { L, R, T, B, a, b, rh, c, X };
}
function lanesInteract() {
  const box = document.getElementById("laneChart"), cv = box.querySelector("canvas"), tip = box.querySelector(".tip");
  cv.addEventListener("pointermove", e => {
    const g = laneGeom; if (!g) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (x < g.L || x > g.R || y > g.B) { tip.style.display = "none"; return; }
    renderLanes(); const i = Math.max(g.a, Math.min(g.b, Math.round(g.a + (x - g.L) / (g.R - g.L) * (g.b - g.a)))), s = S();
    const ctx = g.c.ctx; ctx.strokeStyle = css("--muted"); ctx.beginPath(); ctx.moveTo(Math.round(g.X(i)) + 0.5, g.T); ctx.lineTo(Math.round(g.X(i)) + 0.5, g.B); ctx.stroke();
    const rows = [[s.f[i] ? TYPES[s.p[i]] + " (" + s.c[i] + "%)" : "not flagged", "Detected", s.f[i] ? css("--s2") : null]];
    if (state.truth) rows.push([TYPES[s.tt[i]], "Injected", null]);
    showTip(tip, x, y, g.c.w, fmtDT(tOf(i)), rows);
  });
  cv.addEventListener("pointerleave", () => { tip.style.display = "none"; renderLanes(); });
}

/* ---------------- health index chart ---------------- */
let shiGeom = null;
function renderSHI() {
  const s = S(), c = setupCanvas("shiChart"), { ctx, w, h } = c;
  const L = 40, R = w - 64, T = 8, B = h - 26, d1 = dayIdx(state.a), d2 = Math.min(dayIdx(state.b), s.shi.length - 1);
  const X = d => L + (d - d1) / Math.max(1, d2 - d1) * (R - L), Y = v => B - v / 100 * (B - T);
  ctx.clearRect(0, 0, w, h);
  const bands = [[90, 100, "--band-good", "Healthy"], [70, 90, "--band-warn", "Watch"], [0, 70, "--band-crit", "Faulty"]];
  ctx.font = "11.5px system-ui, sans-serif"; ctx.textBaseline = "middle";
  for (const [lo, hi, v, lab] of bands) { ctx.fillStyle = css(v); ctx.fillRect(L, Y(hi), R - L, Y(lo) - Y(hi)); ctx.fillStyle = css("--ink-2"); ctx.textAlign = "left"; ctx.fillText(lab, R + 8, (Y(lo) + Y(hi)) / 2); }
  ctx.fillStyle = css("--muted"); ctx.textAlign = "right";
  for (const t of [0, 70, 90, 100]) { ctx.fillText(t, L - 6, Y(t)); }
  const line = (arr, color, wdt) => { ctx.strokeStyle = color; ctx.lineWidth = wdt; ctx.lineJoin = "round"; ctx.beginPath(); let pen = false;
    for (let d = d1; d <= d2; d++) { const v = arr[d]; if (v == null) { pen = false; continue; } if (!pen) { ctx.moveTo(X(d), Y(v)); pen = true; } else ctx.lineTo(X(d), Y(v)); } ctx.stroke(); };
  if (state.truth) line(s.th, css("--muted"), 1.25);
  line(s.shi, css("--s1"), 2);
  drawXAxis(ctx, L, R, B, D0 + d1 * DAY, D0 + d2 * DAY, w);
  shiGeom = { L, R, T, B, d1, d2, X, Y, c };
}
function shiInteract() {
  const box = document.getElementById("shiChart"), cv = box.querySelector("canvas"), tip = box.querySelector(".tip");
  cv.addEventListener("pointermove", e => {
    const g = shiGeom; if (!g) return; const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (x < g.L || x > g.R) { tip.style.display = "none"; return; }
    renderSHI(); const d = Math.max(g.d1, Math.min(g.d2, Math.round(g.d1 + (x - g.L) / (g.R - g.L) * (g.d2 - g.d1)))), s = S(), v = s.shi[d];
    const ctx = g.c.ctx; ctx.strokeStyle = css("--muted"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(Math.round(g.X(d)) + 0.5, g.T); ctx.lineTo(Math.round(g.X(d)) + 0.5, g.B); ctx.stroke();
    ctx.beginPath(); ctx.arc(g.X(d), g.Y(v), 6, 0, 6.283); ctx.fillStyle = css("--surface"); ctx.fill(); ctx.beginPath(); ctx.arc(g.X(d), g.Y(v), 4, 0, 6.283); ctx.fillStyle = css("--s1"); ctx.fill();
    const rows = [[v.toFixed(1) + " · " + statusOf(v), "Health index", css("--s1")], [s.shi7[d].toFixed(1), "7-day average", null]];
    if (state.truth) rows.push([s.th[d].toFixed(1), "True health", css("--muted")]);
    showTip(tip, x, y, g.c.w, fmtDate(D0 + d * DAY), rows);
  });
  cv.addEventListener("pointerleave", () => { tip.style.display = "none"; renderSHI(); });
}

/* ---------------- tables ---------------- */
function table(head, rows, numCols, onClick) {
  const t = el("table"), thead = el("thead"), tr = el("tr");
  head.forEach((h, j) => tr.appendChild(el("th", numCols.includes(j) ? { class: "num" } : {}, h))); thead.appendChild(tr); t.appendChild(thead);
  const tb = el("tbody");
  rows.forEach((r, k) => { const row = el("tr", onClick ? { class: "clickable", tabindex: "0" } : {});
    r.forEach((c, j) => { const td = el("td", numCols.includes(j) ? { class: "num" } : {}); if (c instanceof Node) td.appendChild(c); else td.textContent = c; row.appendChild(td); });
    if (onClick) { row.addEventListener("click", () => onClick(k)); row.addEventListener("keydown", e => { if (e.key === "Enter") onClick(k); }); }
    tb.appendChild(row); });
  t.appendChild(tb); return t;
}
function renderIncidents() {
  const s = S(), list = s.inc.filter(r => r[1] >= state.a && r[0] <= state.b);
  document.getElementById("incCount").textContent = list.length + " in range";
  const box = document.getElementById("incTable"); box.replaceChildren();
  if (!list.length) { box.appendChild(el("div", { class: "empty" }, "No incidents in this range.")); return; }
  const head = ["Start", "Flagged h", "Predicted fault", "Confidence"]; if (state.truth) head.push("Injected fault", "Match");
  const rows = list.map(r => { const row = [fmtDT(tOf(r[0])), r[2], TYPES[r[3]], Math.round(r[4] * 100) + "%"];
    if (state.truth) { row.push(r[5] === 0 ? "none (false alarm)" : TYPES[r[5]]); row.push(r[5] === 0 ? "✗" : r[3] === r[5] ? "✓" : "type differs"); } return row; });
  box.appendChild(table(head, rows, [1, 3], k => { const r = list[k], padH = Math.max(24, (r[1] - r[0]) * 2); setRange(r[0] - padH, r[1] + padH, true); }));
}
function renderSHITable() {
  const s = S(), d1 = dayIdx(state.a), d2 = Math.min(dayIdx(state.b), s.shi.length - 1), rows = [];
  for (let d = d1; d <= d2; d++) { const r = [fmtDate(D0 + d * DAY), s.shi[d].toFixed(1), statusNode(s.shi[d]), s.shi7[d].toFixed(1)]; if (state.truth) r.push(s.th[d].toFixed(1)); rows.push(r); }
  const head = ["Date", "Health index", "Status", "7-day avg"]; if (state.truth) head.push("True health");
  document.getElementById("shiTable").replaceChildren(table(head, rows, [1, 3, 4]));
}
function renderPerf() {
  const pct = v => (v * 100).toFixed(0) + "%";
  const rows = DATA.sensors.map(s => { const p = s.perf, m = p.models.hybrid;
    return [s.name, p.final, m.precision.toFixed(2), m.recall.toFixed(2), m.f1.toFixed(2), (m.false_alarms_per_1000h / 10).toFixed(1) + "%", pct(m.event_recall), pct(p.diag_events), p.shi_r.toFixed(2), pct(p.shi_caught), p.shi_false]; });
  document.getElementById("perfTable").replaceChildren(table(["Sensor", "Final detector", "Precision", "Recall", "F1", "False alarms", "Events caught", "Diagnosis correct / event", "Health index vs truth (r)", "Unhealthy days caught", "False-warning days"], rows, [2, 3, 4, 5, 6, 7, 8, 9, 10]));
  const s = S(), names = { rules: "QC rules", iforest: "Isolation Forest", autoenc: "Autoencoder", xreg: "Cross-variable regression", lstm_ae: "LSTM autoencoder", transformer: "Transformer", spatial: "Neighbour-station check", ensemble: "Ensemble", hybrid: "Hybrid (final)" };
  const mrows = Object.entries(s.perf.models).map(([k, m]) => [names[k] || k, m.precision.toFixed(2), m.recall.toFixed(2), m.f1.toFixed(2), (m.false_alarms_per_1000h / 10).toFixed(1) + "%", pct(m.event_recall)]);
  document.getElementById("modelTable").replaceChildren(el("div", { class: "cap" }, s.name + " — false alarms = share of normal hours flagged; an event is caught if ≥ 20% of its hours are flagged."), table(["Detector", "Precision", "Recall", "F1", "False alarms", "Events caught"], mrows, [1, 2, 3, 4, 5]));
}

/* ---------------- render all ---------------- */
function render() {
  document.getElementById("from").value = isoDay(tOf(state.a)); document.getElementById("to").value = isoDay(tOf(state.b));
  ["truthKey", "truthKey2"].forEach(id => document.getElementById(id).style.display = state.truth ? "" : "none");
  renderTiles(); renderReadings(); renderLanes(); renderSHI(); renderIncidents(); renderSHITable(); renderPerf();
}
function initTheme() {
  const root = document.documentElement, btn = document.getElementById("themeBtn");
  let saved = null; try { saved = localStorage.getItem("aws-dash-theme"); } catch (e) {}
  if (saved) root.setAttribute("data-theme", saved);
  btn.addEventListener("click", () => {
    const dark = root.getAttribute("data-theme") ? root.getAttribute("data-theme") === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark"; root.setAttribute("data-theme", next);
    try { localStorage.setItem("aws-dash-theme", next); } catch (e) {}
    render();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
}
buildFilters(); initTheme(); readingsInteract(); lanesInteract(); shiInteract(); render();
let rt; window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(render, 120); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
