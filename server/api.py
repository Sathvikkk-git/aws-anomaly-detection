"""Web API for the AWS Sensor Health frontend (web/).

    python server/api.py            # then open http://localhost:8000

FastAPI wraps the same inference engine the rest of the project uses
(scripts/engine.py): it loads the saved models from models/ and never refits.
The frontend in web/ is plain HTML, CSS and JavaScript and talks to these
endpoints with fetch():

  GET  /api/meta                       sensors, final detectors, neighbours, settings
  GET  /api/live?t=...&view_h=168      run every model on the readings up to time t
  POST /api/explain                    why one hour was flagged (rules, SHAP)
  POST /api/break                      inject a fault into clean data and detect it
  GET  /api/incidents?sensor=...       all incidents in the test period
  GET  /api/neighbours?sensor=&start=  station vs its 6 neighbours (21 days)
  GET  /api/forecast?t=&source=        24 h forecast from raw or corrected readings
  GET  /api/results                    evaluation tables
"""
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from common import (BENCH_CSV, BASE_CSV, BENCH_DIR, TABLE_DIR, SENSORS, SHORT, UNITS,  # noqa: E402
                    FAULT_TYPES)
from engine import (Engine, inject_fault, incidents_from, NAME, MODEL_NAME,  # noqa: E402
                    CONTEXT_H, FAULT_DEFAULTS)
from sensor_health import HEALTHY, WATCH  # noqa: E402
import spatial  # noqa: E402
from forecast import Forecaster  # noqa: E402

# Measured on Feb-Apr 2019 replays: a verdict changes later for 14-16 % of hours when
# brand new, 2-6 % at 6 h old and ~1 % at 36 h (centred windows need hours on both sides).
ALERT_DELAY_H = 6
CONFIRM_H = 36
STATION = dict(name="Mahabaleshwar", lat=17.923, lon=73.658)
DURATIONS = {"spike": (1, 1), "stuck": (6, 48), "drift": (48, 168), "offset": (12, 96),
             "noise": (6, 48), "dropout": (1, 24)}

app = FastAPI(title="AWS Sensor Health API", version="1.0")
eng = Engine()
fc = Forecaster()
bench = pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])
base = pd.read_csv(BASE_CSV, parse_dates=["timestamp"])
base = base.drop(columns=[c for c in base.columns if c.startswith(("fault_", "event_"))])


# ----------------------------------------------------------------------------- helpers
def clean(o):
    """Make numpy / pandas values JSON-safe (NaN -> null, timestamps -> ISO strings)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(o).strftime("%Y-%m-%dT%H:%M")
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(o) or math.isinf(o) else round(float(o), 4)
    return o


def ok(payload):
    return JSONResponse(clean(payload))


def ts_list(s):
    return [t.strftime("%Y-%m-%dT%H:%M") for t in pd.to_datetime(s)]


def num(s, nd=2):
    return [None if pd.isna(v) else round(float(v), nd) for v in s]


def parse_time(t):
    try:
        return pd.Timestamp(t)
    except Exception:
        raise HTTPException(400, f"Could not read the time '{t}'. Use YYYY-MM-DDTHH:MM.")


def status_of(shi):
    return "Healthy" if shi >= HEALTHY else ("Watch" if shi >= WATCH else "Faulty")


def explanation_json(ex):
    return dict(sensor=ex["sensor"], name=NAME[ex["sensor"]], unit=UNITS[ex["sensor"]],
                time=ex["time"], value=ex["value"], flagged=ex["flagged"],
                fault_type=ex["fault_type"], confidence=ex["confidence"],
                expected=ex["expected"], expected_xreg=ex["expected_xreg"],
                detector=ex["detector"],
                reasons=[dict(kind=k, text=t) for k, t in ex["reasons"]],
                drivers=dict(base=ex["drivers"]["base"],
                             items=[dict(name=n, value=v) for n, v in ex["drivers"]["items"]]),
                type_probabilities=[dict(type=k, p=v) for k, v in ex["type_probabilities"].items()],
                evidence=ex["evidence"])


def explain_at(source, col, ts, until=None):
    end = ts + pd.Timedelta(hours=72)
    if until is not None:
        end = min(end, until)
    w = source[(source["timestamp"] >= ts - pd.Timedelta(hours=CONTEXT_H)) &
               (source["timestamp"] <= end)].reset_index(drop=True)
    idx = np.flatnonzero(w["timestamp"] == ts)
    if not len(idx):
        raise HTTPException(404, "No reading at that time.")
    res = eng.analyse(w, sensors=[col])
    return explanation_json(eng.explain(w, res, col, int(idx[0])))


def check_sensor(sensor):
    if sensor not in SENSORS:
        raise HTTPException(400, f"Unknown sensor '{sensor}'. Use one of {SENSORS}.")


# ----------------------------------------------------------------------------- endpoints
def forecast_examples():
    """Moments inside real injected faults (the biggest one of each kind), so the forecast
    page can show what a broken input does."""
    out = []
    for col in SENSORS:
        sh = SHORT[col]
        dev = (bench[col] - base[col]).abs()
        for ftype in ("drift", "offset", "stuck", "spike", "dropout"):
            m = (bench[f"fault_{sh}"] == ftype) & (bench["split"] == "test") & \
                (bench["timestamp"] >= "2019-03-01")
            if not m.any():
                continue
            ids = bench.loc[m, f"event_{sh}"]
            score = dev[m].groupby(ids).mean() if ftype != "dropout" else \
                ids.groupby(ids).size()
            ev = bench.loc[bench[f"event_{sh}"] == score.idxmax()]
            if ftype == "spike":               # a few hours after the single bad hour
                origin = ev.index[0] + 3
            else:
                origin = ev.index[len(ev) - 1 if ftype == "dropout" else int(0.75 * (len(ev) - 1))]
            if origin + 25 >= len(bench):
                continue
            out.append(dict(t=bench["timestamp"].iloc[origin], sensor=col,
                            label=f"{NAME[col]} {ftype}, {bench['timestamp'].iloc[origin]:%d %b %Y}"))
    return out


EXAMPLES = forecast_examples()


@app.get("/api/meta")
def meta():
    ev = bench[bench["split"] != "train"]
    nb = spatial.meta() if spatial.available() else pd.DataFrame()
    return ok(dict(
        station=STATION,
        sensors=[dict(key=c, name=NAME[c], unit=UNITS[c],
                      detector=MODEL_NAME.get(eng.partner(c), eng.partner(c)))
                 for c in SENSORS],
        fault_types=FAULT_TYPES, fault_defaults=FAULT_DEFAULTS, durations=DURATIONS,
        replay=dict(start=ev["timestamp"].min() + pd.Timedelta(days=15),
                    end=ev["timestamp"].max(), default="2019-01-05T00:00"),
        playground=dict(start="2018-01-20", end="2020-05-25", default="2019-07-10"),
        forecast=dict(default="2019-03-01T12:00", horizon_h=24, examples=EXAMPLES,
                      end=bench["timestamp"].iloc[-26]),
        alert_delay_h=ALERT_DELAY_H, confirm_h=CONFIRM_H,
        bands=dict(healthy=HEALTHY, watch=WATCH),
        neighbours=nb.to_dict("records")))


@app.get("/api/live")
def live(t: str, view_h: int = 168, truth: bool = False):
    """Run every saved model on the readings received up to time t."""
    now = parse_time(t)
    pos = np.flatnonzero(bench["timestamp"] == now)
    if not len(pos):
        raise HTTPException(404, "No reading at that time.")
    cur = int(pos[0])
    win = bench.iloc[max(0, cur - CONTEXT_H - view_h):cur + 1].reset_index(drop=True)
    t0 = time.time()
    res = eng.analyse(win)
    ms = (time.time() - t0) * 1000
    shown = (win["timestamp"] > now - pd.Timedelta(hours=view_h)).to_numpy()
    settled_t = now - pd.Timedelta(hours=ALERT_DELAY_H)
    out = dict(now=now, analysed_ms=round(ms), sensors={})
    for col in SENSORS:
        r = res[col]
        s = r[shown]
        settled = r[r["timestamp"] <= settled_t]
        pen = settled["penalty"].to_numpy()[-24:]
        shi = float(100 * (1 - pen.mean())) if len(pen) else 100.0
        incs = []
        recent = settled[settled["timestamp"] > now - pd.Timedelta(hours=view_h)]
        for inc in incidents_from(recent, col):
            peak_t = r["timestamp"].iloc[inc["peak_row"]]
            item = dict(start=inc["start"], end=inc["end"], hours=inc["hours"],
                        fault_type=inc["fault_type"], confidence=inc["confidence"],
                        peak=peak_t)
            if truth:
                span = win.loc[(win["timestamp"] >= inc["start"]) &
                               (win["timestamp"] <= inc["end"]), f"fault_{SHORT[col]}"]
                tv = span[span != "normal"]
                item["truth"] = tv.value_counts().index[0] if len(tv) else "none"
            incs.append(item)
        sens = dict(ts=ts_list(s["timestamp"]), value=num(s["value"]),
                    flag=s["flag"].astype(int).tolist(),
                    fault=s["fault_type"].where(s["flag"], "").tolist(),
                    conf=num(s["confidence"], 2),
                    corrected=num(s["corrected"].where(s["flag"])),
                    current=None if pd.isna(r["value"].iloc[-1]) else float(r["value"].iloc[-1]),
                    health=round(shi, 1), status=status_of(shi), incidents=incs)
        if truth:
            sens["truth"] = (win.loc[shown, f"fault_{SHORT[col]}"] != "normal").astype(int).tolist()
        out["sensors"][col] = sens
    return ok(out)


class ExplainReq(BaseModel):
    sensor: str
    t: str
    until: str | None = None


@app.post("/api/explain")
def explain(req: ExplainReq):
    check_sensor(req.sensor)
    until = parse_time(req.until) if req.until else None
    return ok(explain_at(bench, req.sensor, parse_time(req.t), until))


class BreakReq(BaseModel):
    day: str = "2019-07-10"
    sensor: str = "temperature"
    fault_type: str = "spike"
    start_h: int = 96
    duration_h: int = 1
    magnitude: float | None = None
    surprise: bool = False


@app.post("/api/break")
def break_sensor(req: BreakReq):
    """Inject one fault into 10 clean days and run detection, diagnosis and health."""
    rng = np.random.default_rng()
    if req.surprise:
        req.sensor = SENSORS[rng.integers(3)]
        req.fault_type = FAULT_TYPES[rng.integers(6)]
        lo, hi = DURATIONS[req.fault_type]
        req.duration_h = int(rng.integers(lo, hi + 1))
        dflt = FAULT_DEFAULTS[req.sensor].get(req.fault_type)
        req.magnitude = None if dflt is None else float(
            dflt * rng.uniform(0.6, 1.4) * (1 if req.fault_type == "noise" else rng.choice([-1, 1])))
        req.start_h = int(rng.integers(24, max(25, 230 - req.duration_h)))
    check_sensor(req.sensor)
    if req.fault_type not in FAULT_TYPES:
        raise HTTPException(400, f"Unknown fault type. Use one of {FAULT_TYPES}.")
    if req.fault_type == "spike":
        req.duration_h = 1
    t0 = parse_time(req.day)
    w = base[(base["timestamp"] >= t0 - pd.Timedelta(hours=CONTEXT_H)) &
             (base["timestamp"] < t0 + pd.Timedelta(days=10))].reset_index(drop=True)
    if len(w) < CONTEXT_H + 240:
        raise HTTPException(400, "Pick a start day between 2012-06-16 and 2020-05-28.")
    col = req.sensor
    first = int(np.flatnonzero(w["timestamp"] >= t0)[0])
    s_idx = first + max(0, min(req.start_h, 239))
    dur = max(1, min(req.duration_h, len(w) - s_idx))
    broken = inject_fault(w, col, req.fault_type, s_idx, dur, req.magnitude)
    clean_r = eng.analyse(w, sensors=[col])[col]
    res = eng.analyse(broken, sensors=[col])
    r = res[col]
    truth = (broken[f"fault_{SHORT[col]}"] != "normal").to_numpy()
    show = (broken["timestamp"] >= t0).to_numpy()
    flag = r["flag"].to_numpy()
    share = float(flag[truth].mean())
    hit = truth & flag
    first_flag = r.loc[hit, "timestamp"]
    delay = None if not len(first_flag) else \
        (first_flag.iloc[0] - r.loc[truth, "timestamp"].iloc[0]).total_seconds() / 3600
    if hit.any():
        pred = r.loc[hit, "fault_type"].value_counts().index[0]
        conf = float(r.loc[hit & (r["fault_type"] == pred).to_numpy(), "confidence"].mean())
        peak = int(r.loc[hit, "confidence"].idxmax())
        expl = explanation_json(eng.explain(broken, res, col, peak))
    else:
        pred, conf, expl = None, 0.0, None
    clean_v = w[col].to_numpy(float)
    sent_v = broken[col].to_numpy(float)
    fixed_v = r["corrected"].to_numpy(float)
    tr_show = truth & show
    err_raw = np.abs(sent_v[tr_show] - clean_v[tr_show])
    err_fix = np.abs(fixed_v[tr_show] - clean_v[tr_show])
    shi_b = float(100 * (1 - r.loc[show, "penalty"].mean()))
    shi_c = float(100 * (1 - clean_r.loc[show, "penalty"].mean()))
    return ok(dict(
        injected=dict(sensor=col, name=NAME[col], unit=UNITS[col], fault_type=req.fault_type,
                      start=broken["timestamp"].iloc[s_idx], duration_h=dur,
                      magnitude=req.magnitude if req.magnitude is not None
                      else FAULT_DEFAULTS[col].get(req.fault_type)),
        surprise=req.surprise,
        result=dict(detected=share >= 0.2, share_flagged=share, delay_h=delay,
                    predicted=pred, confidence=conf, correct=pred == req.fault_type,
                    flags_outside=int((flag & ~truth & show).sum()),
                    health_after=shi_b, health_before=shi_c,
                    error_raw=None if np.isnan(err_raw).all() else float(np.nanmean(err_raw)),
                    error_corrected=float(np.mean(err_fix)) if len(err_fix) else None,
                    fix_method=r.loc[hit, "fix_method"].value_counts().index[0] if hit.any() else None),
        series=dict(ts=ts_list(broken.loc[show, "timestamp"]),
                    clean=num(w.loc[show, col]), sent=num(broken.loc[show, col]),
                    flag=flag[show].astype(int).tolist(),
                    fault=r.loc[show, "fault_type"].where(r.loc[show, "flag"], "").tolist(),
                    conf=num(r.loc[show, "confidence"], 2),
                    corrected=num(r.loc[show, "corrected"].where(r.loc[show, "flag"])),
                    truth=truth[show].astype(int).tolist()),
        explanation=expl))


@lru_cache(maxsize=3)
def _incidents(sensor):
    h = pd.read_csv(BENCH_DIR / "sensor_health_hourly.csv", parse_dates=["timestamp"])
    h = h[h["split"] == "test"].reset_index(drop=True)
    sh = SHORT[sensor]
    r = pd.DataFrame({"timestamp": h["timestamp"], "flag": h[f"{sh}_flag"] == 1,
                      "fault_type": h[f"{sh}_pred_type"], "confidence": h[f"{sh}_confidence"]})
    tv = h[f"{sh}_true_type"]
    rows = []
    for inc in incidents_from(r, sensor):
        span = tv[(r["timestamp"] >= inc["start"]) & (r["timestamp"] <= inc["end"])]
        t = span[span != "normal"]
        rows.append(dict(start=inc["start"], end=inc["end"], hours=inc["hours"],
                         predicted=inc["fault_type"], confidence=inc["confidence"],
                         injected=t.value_counts().index[0] if len(t) else "none",
                         peak=r["timestamp"].iloc[inc["peak_row"]]))
    return rows


@app.get("/api/incidents")
def incidents(sensor: str):
    check_sensor(sensor)
    rows = _incidents(sensor)
    real = [r for r in rows if r["injected"] != "none"]
    return ok(dict(sensor=sensor, incidents=rows, total=len(rows), real_faults=len(real),
                   type_correct=sum(r["injected"] == r["predicted"] for r in real)))


@app.get("/api/neighbours")
def neighbours(sensor: str = "temperature", start: str = "2019-04-01"):
    check_sensor(sensor)
    if not spatial.available():
        raise HTTPException(404, "No neighbour data. Run scripts/fetch_neighbours.py.")
    t0 = parse_time(start)
    w = bench[(bench["timestamp"] >= t0) &
              (bench["timestamp"] < t0 + pd.Timedelta(days=21))].reset_index(drop=True)
    m = eng.det[sensor].get("spatial_model")
    if m is None:
        raise HTTPException(409, "Re-run scripts/run_modeling.py to train the neighbour check.")
    _, pred = spatial.raw_score(m, w, sensor)
    nb = spatial.neighbour_values(w["timestamp"], sensor)
    return ok(dict(ts=ts_list(w["timestamp"]), station=num(w[sensor]), expected=num(pred),
                   neighbours={n: num(nb[n]) for n in nb},
                   truth=(w[f"fault_{SHORT[sensor]}"] != "normal").astype(int).tolist(),
                   unit=UNITS[sensor]))


FORECAST_HISTORY_H = 72


@app.get("/api/forecast")
def forecast(t: str, source: str = "corrected"):
    """24 h forecast made at time t from the readings received so far.

    source=corrected feeds the forecaster the repaired series, source=raw the series
    as the sensors sent it. The clean future is returned only to score the forecast."""
    if source not in ("corrected", "raw"):
        raise HTTPException(400, "source must be 'corrected' or 'raw'.")
    now = parse_time(t)
    pos = np.flatnonzero(bench["timestamp"] == now)
    if not len(pos):
        raise HTTPException(404, "No reading at that time.")
    cur = int(pos[0])
    if cur + 24 >= len(bench):
        raise HTTPException(400, "Pick a time at least 24 hours before the end of the data.")
    lo = max(0, cur - CONTEXT_H - FORECAST_HISTORY_H)
    win = bench.iloc[lo:cur + 1].reset_index(drop=True)
    res = eng.analyse(win)
    inp = win.copy()
    if source == "corrected":
        for col in SENSORS:
            inp[col] = res[col]["corrected"].to_numpy()
    future = base.iloc[cur + 1:cur + 25].reset_index(drop=True)
    shown = np.flatnonzero((win["timestamp"] > now - pd.Timedelta(hours=FORECAST_HISTORY_H)).to_numpy())
    out = dict(now=now, source=source, sensors={})
    for col in SENSORS:
        p = fc.predict(inp, col)
        actual = future[col].to_numpy(float)
        yesterday = inp[col].iloc[-24:].to_numpy(float)       # same hour one day earlier, h = 1..24
        err = lambda x: float(np.mean(np.abs(np.asarray(x) - actual)))      # noqa: E731
        recent_fault = bool((win[f"fault_{SHORT[col]}"].iloc[-24:] != "normal").any())
        out["sensors"][col] = dict(
            hist_ts=ts_list(win["timestamp"].iloc[shown]),
            hist_sent=num(win[col].iloc[shown]),
            hist_used=num(inp[col].iloc[shown]),
            flag=res[col]["flag"].iloc[shown].astype(int).tolist(),
            future_ts=ts_list(future["timestamp"]),
            mean=num(p["mean"]), lo=num(p["lo"]), hi=num(p["hi"]),
            persistence=num(p["persistence"]), yesterday=num(yesterday),
            actual=num(actual),
            mae=dict(model=err(p["mean"]), persistence=err(p["persistence"]),
                     yesterday=err(yesterday)),
            recent_fault=recent_fault)
    return ok(out)


def table(name):
    p = TABLE_DIR / name
    return pd.read_csv(p).to_dict("records") if p.exists() else []


@app.get("/api/results")
def results():
    return ok(dict(
        detection=[r for r in table("model_detection_metrics.csv") if r["split"] == "test"],
        detection_val=[r for r in table("model_detection_metrics.csv") if r["split"] == "val"],
        selection=table("model_hybrid_selection_val.csv"),
        choice=table("model_final_detector_choice.csv"),
        by_type=table("model_recall_by_fault_type.csv"),
        diagnosis=table("model_diagnosis_metrics.csv"),
        health=table("model_health_index_eval.csv"),
        robustness=table("model_robustness_fault_seeds.csv"),
        deep=table("model_deep_training.csv"),
        spatial=table("model_spatial_check.csv"),
        forecast=table("model_forecast_eval.csv"),
        forecast_faulted=table("model_forecast_faulted_input.csv"),
        forecast_band=table("model_forecast_band.csv"),
        correction=table("model_correction_eval.csv"),
        correction_choice=table("model_correction_selection_val.csv"),
        model_names=MODEL_NAME))


@app.get("/")
def home():
    return RedirectResponse("/index.html")


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")


if __name__ == "__main__":
    import uvicorn
    print("AWS Sensor Health: open http://localhost:8000 in your browser (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
