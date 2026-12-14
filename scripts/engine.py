"""Inference engine: run the saved models on any stretch of readings.

Used by the live app (app.py) for the streaming control room and the
"break the sensor" playground. It loads what run_modeling.py saved in models/
and never refits anything.

    eng = Engine()
    res = eng.analyse(df)                 # df: timestamp + the 6 weather columns
    res["temperature"]                    # per-hour DataFrame: flag, fault type, ...
    eng.explain(df, res, "temperature", i)  # plain-language reasons for hour i

Hours near the end of `df` have no "future" context for the centred windows,
so in a live stream their verdict is provisional and can change as more hours
arrive (the same happens in real QC systems that confirm flags with a delay).
"""
import joblib
import numpy as np
import pandas as pd

from common import MODEL_DIR, SENSORS, SHORT, UNITS, BOUNDS, FAULT_TYPES, BENCH_CSV
from features import sensor_features, regression_inputs, fill_missing, load_climatology
from train_detectors import apply_rules, ml_scores, smooth
from train_diagnosis import diagnosis_features, fault_type_prediction, DIAG_FEATURES
from sensor_health import SEVERITY, status_of
import deep_models as dm
from correction import correct as correct_readings, load_params as load_correction

try:
    import spatial                                  # neighbour-station check (optional)
except ImportError:                                 # pragma: no cover
    spatial = None

NAME = {"temperature": "Temperature", "relative_humidity": "Humidity",
        "atmospheric_pressure": "Pressure"}
MODEL_NAME = {"none": "rules only", "iforest": "Isolation Forest", "autoenc": "autoencoder",
              "xreg": "cross-sensor regression", "lstm_ae": "LSTM autoencoder",
              "transformer": "Transformer", "ensemble": "ensemble",
              "spatial": "neighbour-station check"}
FEATURE_TEXT = {
    "value": "reading", "clim_anom": "difference from normal for this month and hour",
    "clim_z": "difference from normal (in standard deviations)",
    "diff_prev": "change from previous hour", "diff_next": "change to next hour",
    "spike_dev": "distance from the 7-hour median", "std_6h": "6-hour variability",
    "std_24h": "24-hour variability", "range_6h": "6-hour range",
    "log_const_run": "hours with an identical value", "shift_24_168": "24-h mean vs 7-day mean",
    "dev_336h": "deviation from the 14-day mean", "std_72h": "3-day variability",
    "clim_anom_72h": "3-day mean difference from normal",
    "abs_diff_mean_6h": "average hourly change (6 h)", "is_missing": "reading missing",
    "missing_run": "hours missing in a row",
    "hour_sin": "hour of day", "hour_cos": "hour of day", "month_sin": "season",
    "month_cos": "season",
}
INPUT_TEXT = {"temperature": "temperature", "relative_humidity": "humidity",
              "atmospheric_pressure": "pressure", "wind_speed": "wind speed",
              "wind_u": "wind direction", "wind_v": "wind direction",
              "rainfall": "rain this hour", "rain_24h": "rain in the last day",
              "hour_sin": "time of day", "hour_cos": "time of day",
              "month_sin": "season", "month_cos": "season"}
CONTEXT_H = 14 * 24        # hours of history the longest feature window needs


# ----------------------------------------------------------------------------- faults
FAULT_DEFAULTS = {   # default size per sensor for the playground (physical units)
    "temperature": dict(spike=8.0, drift=4.0, offset=3.0, noise=1.5),
    "relative_humidity": dict(spike=30.0, drift=15.0, offset=12.0, noise=6.0),
    "atmospheric_pressure": dict(spike=8.0, drift=5.0, offset=4.0, noise=1.2),
}


def inject_fault(df, col, ftype, start, length, magnitude=None):
    """Return a copy of df with one fault injected (same formulas as build_benchmark.py)."""
    df = df.copy()
    sh = SHORT[col]
    if f"fault_{sh}" not in df:
        df[f"fault_{sh}"] = "normal"
    rows = df.index[start:start + length]
    vals = df.loc[rows, col].to_numpy(dtype=float)
    mag = FAULT_DEFAULTS[col].get(ftype, 0.0) if magnitude is None else magnitude
    if ftype == "spike":
        rows, vals = rows[:1], vals[:1] + mag
    elif ftype == "stuck":
        vals = np.full(len(rows), vals[0])
    elif ftype == "drift":
        vals = vals + np.linspace(mag / len(rows), mag, len(rows))
    elif ftype == "offset":
        vals = vals + mag
    elif ftype == "noise":
        vals = vals + np.random.default_rng(0).normal(0, abs(mag), len(rows))
    elif ftype == "dropout":
        vals = np.full(len(rows), np.nan)
    df.loc[rows, col] = np.round(vals, 2)
    df.loc[rows, f"fault_{sh}"] = ftype
    return df


def incidents_from(res_col, col, gap=2):
    """Group flagged hours (<= gap h apart) into incidents (used by the app and the API)."""
    r = res_col[res_col["flag"]]
    if r.empty:
        return []
    out, start, prev, rows = [], None, None, []
    for i, t in zip(r.index, r["timestamp"]):
        if prev is not None and (t - prev) > pd.Timedelta(hours=gap):
            out.append(rows)
            rows = []
        rows.append(i)
        prev = t
    out.append(rows)
    incs = []
    for rows in out:
        sub = res_col.loc[rows]
        ft = sub["fault_type"].value_counts().index[0]
        incs.append(dict(sensor=col, start=sub["timestamp"].iloc[0], end=sub["timestamp"].iloc[-1],
                         hours=len(rows), fault_type=ft,
                         confidence=float(sub.loc[sub["fault_type"] == ft, "confidence"].mean()),
                         peak_row=int(sub["confidence"].idxmax())))
    return incs



# ----------------------------------------------------------------------------- engine
class Engine:
    def __init__(self):
        self.clim = load_climatology(MODEL_DIR / "climatology.joblib")
        self.det = {c: joblib.load(MODEL_DIR / f"detectors_{SHORT[c]}.joblib") for c in SENSORS}
        self.diag = {c: joblib.load(MODEL_DIR / f"diagnosis_{SHORT[c]}.joblib") for c in SENSORS}
        self.deep = {}
        if dm.available():
            for c in SENSORS:
                for k in dm.SPECS:
                    self.deep[(c, k)] = dm.load(SHORT[c], k)
        self.corr = load_correction()            # how flagged readings are repaired
        self._ref = None
        self._shap = {}

    # ---- helpers
    def partner(self, col):
        return self.det[col]["hybrid_ml_model"]

    def _score(self, df, col, k, F, X):
        m = self.det[col]
        if k in ("iforest", "autoenc", "xreg"):
            return ml_scores(m, F, X, F["value"])[k]
        if k in dm.SPECS:
            return smooth(dm.deep_score(df, col, self.clim, k, self.deep[(col, k)])[0])
        if k == "spatial":
            return spatial.score(m["spatial_model"], df, col)
        if k == "ensemble":
            pct = []
            for kk in m["train_ref"]:
                s = self._score(df, col, kk, F, X)
                ref = m["train_ref"][kk]
                pct.append(np.interp(s, ref, np.linspace(0, 1, len(ref))))
            return np.mean(pct, axis=0)
        return np.zeros(len(df))

    def _expected(self, df, col, k, xreg_pred):
        """The partner model's own estimate of the reading (physical units)."""
        if k == "transformer":
            sess_meta = self.deep[(col, k)]
            pred, _, meta = dm.predict(df, col, self.clim, k, sess_meta)
            return pred * meta["y_sd"] + meta["y_mu"]
        if k == "spatial":
            return spatial.raw_score(self.det[col]["spatial_model"], df, col)[1]
        return xreg_pred

    def feature_ref(self):
        """Quantiles of each diagnosis feature on clean training hours (for 'unusual' text)."""
        if self._ref is None:
            path = MODEL_DIR / "feature_reference.joblib"
            if path.exists():
                self._ref = joblib.load(path)
            else:
                df = pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])
                df = df[df["split"] == "train"].reset_index(drop=True)
                self._ref = {}
                for c in SENSORS:
                    f = diagnosis_features(df, c, self.clim)
                    self._ref[c] = {k: np.quantile(np.abs(f[k].to_numpy()), np.linspace(0, 1, 1001))
                                    for k in DIAG_FEATURES}
                joblib.dump(self._ref, path)
        return self._ref

    # ---- main entry
    def analyse(self, df, sensors=SENSORS, all_scores=False):
        """Run detection + diagnosis + health penalty on df. Returns {sensor: DataFrame}."""
        df = df.reset_index(drop=True)
        out = {}
        for col in sensors:
            m = self.det[col]
            F = sensor_features(df, col, self.clim)
            X = regression_inputs(df, col)
            rule_flag, parts = apply_rules(F, col, m["rules"])
            k = m["hybrid_ml_model"]
            miss = F["is_missing"].to_numpy() == 1
            r = pd.DataFrame({"timestamp": df["timestamp"], "value": df[col]})
            for p in parts:
                r[f"rule_{p}"] = parts[p].to_numpy()
            r["rule_flag"] = rule_flag
            if k == "none":
                r["ml_score"], r["ml_flag"] = 0.0, False
                thr = np.nan
            else:
                thr = m["thresholds"][k]
                r["ml_score"] = self._score(df, col, k, F, X)
                r["ml_flag"] = (r["ml_score"] > thr) | miss
                if k == "spatial":
                    r["ml_flag"] = r["ml_flag"] | spatial.jitter_flag(m["spatial_model"], df, col)
            r["ml_threshold"] = thr
            r["flag"] = r["rule_flag"] | r["ml_flag"]
            r["expected_xreg"] = m["xreg"].predict(X)     # what the other sensors suggest
            r["expected"] = self._expected(df, col, k, r["expected_xreg"].to_numpy())
            if all_scores:
                for kk in m["train_ref"]:
                    r[f"score_{kk}"] = self._score(df, col, kk, F, X)
            clf = self.diag[col]
            proba = clf.predict_proba(diagnosis_features(df, col, self.clim))
            ftype, conf = fault_type_prediction(proba, list(clf.classes_))
            ftype = np.where(miss, "dropout", ftype)
            conf = np.where(miss, 1.0, conf)
            r["fault_type"] = np.where(r["flag"], ftype, "normal")
            r["confidence"] = np.where(r["flag"], conf, 0.0)
            r["penalty"] = r["fault_type"].map(SEVERITY).to_numpy() * r["confidence"]
            for i, c in enumerate(clf.classes_):
                r[f"p_{c}"] = proba[:, i]
            r["corrected"], r["fix_method"] = correct_readings(r, col, self.corr)
            out[col] = r
        return out

    @staticmethod
    def health(res, col, hours=24):
        """Health index over the last `hours` rows of a result (0-100) and its status."""
        pen = res[col]["penalty"].to_numpy()[-hours:]
        shi = 100 * (1 - pen.mean()) if len(pen) else 100.0
        return float(shi), str(status_of(np.array([shi]))[0])

    # ---- explanations
    def explain(self, df, res, col, i):
        """Plain-language reasons for hour i of res[col] (row index in df)."""
        df = df.reset_index(drop=True)
        r = res[col].iloc[i]
        m = self.det[col]
        u = UNITS[col]
        thr = m["rules"]
        F = sensor_features(df, col, self.clim)
        f = F.iloc[i]
        reasons = []
        if r.get("rule_missing", False):
            reasons.append(("rule", "No reading arrived for this hour."))
        if r.get("rule_range", False):
            lo, hi = BOUNDS[col]
            reasons.append(("rule", f"Reading {r.value:.1f} {u} is outside the physical range "
                                    f"{lo:g}–{hi:g} {u}."))
        if r.get("rule_step", False):
            reasons.append(("rule", f"Jumped {f.diff_prev:+.1f} {u} in one hour; the largest jump "
                                    f"in 5½ clean years was {thr['step']:.1f} {u}."))
        if r.get("rule_spike", False):
            reasons.append(("rule", f"{abs(f.spike_dev):.1f} {u} away from the surrounding hours "
                                    f"(normal maximum {thr['spike']:.1f} {u}) — an isolated spike."))
        if r.get("rule_persistence", False):
            run = int(round(np.expm1(f.log_const_run)))
            reasons.append(("rule", f"Same value for {run} hours in a row; the longest normal "
                                    f"run was {int(thr['run'])} hours."))
        k = m["hybrid_ml_model"]
        if r.ml_flag and not r.get("rule_missing", False):
            ratio = r.ml_score / r.ml_threshold if r.ml_threshold else np.nan
            if k in ("xreg", "transformer"):
                gap = r.value - r.expected
                reasons.append(("ml", f"The {MODEL_NAME[k]} expected about {r.expected:.1f} {u} "
                                      f"from the other sensors, wind, rain and time, but the reading "
                                      f"is {r.value:.1f} {u} ({gap:+.1f} {u}). Score {ratio:.1f}× "
                                      f"the alarm threshold."))
            elif k == "spatial":
                reasons.append(("ml", spatial.reason(m["spatial_model"], df, col, i)))
            else:
                reasons.append(("ml", f"The {MODEL_NAME[k]} finds this stretch unlike anything in "
                                      f"normal data (score {ratio:.1f}× the alarm threshold)."))
        # expected value drivers (SHAP on the cross-sensor regression)
        drivers = self._xreg_drivers(df, col, i)
        # diagnosis: probabilities + SHAP evidence for the chosen type
        classes = list(self.diag[col].classes_)
        probs = {c: float(res[col][f"p_{c}"].iloc[i]) for c in classes if c != "normal"}
        tot = sum(probs.values()) or 1.0
        probs = dict(sorted(((c, p / tot) for c, p in probs.items()), key=lambda t: -t[1]))
        evidence = self._diag_evidence(df, col, i, r.fault_type if r.flag else
                                       next(iter(probs)))
        return dict(sensor=col, time=r.timestamp, value=r.value, flagged=bool(r.flag),
                    fault_type=r.fault_type, confidence=float(r.confidence),
                    expected=float(r.expected), expected_xreg=float(r.expected_xreg),
                    reasons=reasons, drivers=drivers,
                    type_probabilities=probs, evidence=evidence,
                    detector=f"rules + {MODEL_NAME[k]}" if k != "none" else "rules only")

    def _xreg_drivers(self, df, col, i, top=4):
        import shap
        if col not in self._shap:
            self._shap[col] = shap.TreeExplainer(self.det[col]["xreg"])
        X = regression_inputs(df, col).iloc[[i]]
        sv = self._shap[col].shap_values(X)[0]
        agg = {}
        for name, v in zip(X.columns, sv):
            key = INPUT_TEXT.get(name, INPUT_TEXT.get(name.replace("_mean24", ""), name))
            if name.endswith("_mean24"):
                key = INPUT_TEXT[name.replace("_mean24", "")] + " (daily mean)"
            agg[key] = agg.get(key, 0.0) + float(v)
        base = float(np.ravel(self._shap[col].expected_value)[0])
        items = sorted(agg.items(), key=lambda t: -abs(t[1]))[:top]
        return dict(base=base, items=items, unit=UNITS[col])

    def _diag_evidence(self, df, col, i, ftype, top=3):
        import shap
        key = ("diag", col)
        if key not in self._shap:
            self._shap[key] = shap.TreeExplainer(self.diag[col])
        Xd = diagnosis_features(df, col, self.clim)
        row = Xd.iloc[[i]]
        sv = np.asarray(self._shap[key].shap_values(row))      # (1, n_feat, n_class)
        classes = list(self.diag[col].classes_)
        if ftype not in classes:
            return []
        contrib = sv[0, :, classes.index(ftype)]
        ref = self.feature_ref()[col]
        out = []
        for j in np.argsort(-contrib):
            if contrib[j] <= 0 or len(out) >= top:
                break
            name = DIAG_FEATURES[j]
            val = float(row.iloc[0, j])
            pct = float(np.searchsorted(ref[name], abs(val)) / len(ref[name]) * 100)
            shown = np.expm1(val) if name == "log_const_run" else val
            if pct < 75 and name != "is_missing":      # only report what is actually unusual
                continue
            out.append(dict(feature=FEATURE_TEXT.get(name, name), value=shown,
                            unit="h" if name in ("log_const_run", "missing_run") else
                            ("" if name in ("clim_z", "is_missing") or name.startswith(("hour", "month"))
                             else UNITS[col]),
                            unusual_pct=pct, weight=float(contrib[j])))
        return out
