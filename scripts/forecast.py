"""Short-term forecasting of temperature, humidity and pressure (1-24 h ahead).

One gradient-boosting model per sensor. It sees only what a live station knows
at time t (no future hours): the last readings of the three sensors, how fast
they have been changing, wind, rain so far, and the time of day and season.
The horizon h (1..24) is an input too, so a single model answers any lead time.
It predicts the *change* from the current reading, which keeps it honest: a
model that does nothing scores the "persistence" baseline.

Trained on the clean training years (2012-06 .. 2017-12), spread of errors
(for the uncertainty band) taken from 2018, scored once on 2019-2020 against
two baselines:
  persistence   the next hours look like now
  climatology   the average for that month and hour in the training years

Because the model reads the sensors, a faulty sensor would ruin the forecast.
The second experiment feeds it the faulted test series raw, then the same
series after fault correction (correction.py), and compares both with the
forecast from clean readings.

    python scripts/forecast.py   -> models/forecast_<sensor>.joblib,
                                    outputs/tables/model_forecast_*.csv
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from common import (MODEL_DIR, TABLE_DIR, BENCH_DIR, BASE_CSV, BENCH_CSV, SENSORS, SHORT, UNITS,
                    SEED_MODEL, TRAIN_END, VAL_START, VAL_END, TEST_START)
from features import fit_climatology, time_features, load_climatology

HORIZONS = np.arange(1, 25)
REPORT_H = [1, 3, 6, 12, 24]
TRAIN_STRIDE = 3          # use every 3rd hour as a forecast origin when training
QUANTILES = (0.1, 0.9)    # 80 % band


def causal_fill(s):
    """Fill gaps with the last known value (no look-ahead)."""
    return s.ffill().bfill()


def origin_features(df, col, clim):
    """Features known at each hour t (trailing windows only). Index = df.index."""
    v = causal_fill(df[col].astype(float))
    f = pd.DataFrame(index=df.index)
    f["v"] = v
    for k in (1, 3, 6, 12, 24, 48):
        f[f"d{k}"] = v - v.shift(k)
    for w in (6, 24, 168):
        f[f"dev_mean{w}"] = v - v.rolling(w, min_periods=1).mean()
    f["std6"] = v.rolling(6, min_periods=2).std()
    f["std24"] = v.rolling(24, min_periods=2).std()
    for o in SENSORS:
        if o == col:
            continue
        w = causal_fill(df[o].astype(float))
        f[f"{SHORT[o]}"] = w
        f[f"{SHORT[o]}_d6"] = w - w.shift(6)
        f[f"{SHORT[o]}_d24"] = w - w.shift(24)
    wd = np.deg2rad(df["wind_direction"].ffill().bfill())
    ws = df["wind_speed"].ffill().bfill()
    f["wind_speed"], f["wind_u"], f["wind_v"] = ws, ws * np.sin(wd), ws * np.cos(wd)
    rain = df["rainfall"].fillna(0.0)
    f["rain"], f["rain6"], f["rain24"] = rain, rain.rolling(6, min_periods=1).sum(), rain.rolling(24, min_periods=1).sum()
    f = f.join(time_features(df["timestamp"]))
    f["clim_anom"] = v - clim_at(df["timestamp"], col, clim)
    return f


def clim_at(ts, col, clim):
    key = pd.MultiIndex.from_arrays([pd.DatetimeIndex(ts).month, pd.DatetimeIndex(ts).hour])
    return clim[col].reindex(key)["mean"].to_numpy()


def horizon_block(F, ts, col, clim, h):
    """Origin features + the inputs that depend on the lead time h."""
    X = F.copy()
    tt = pd.DatetimeIndex(ts) + pd.Timedelta(hours=int(h))
    X["h"] = h
    X["tgt_hour_sin"] = np.sin(2 * np.pi * tt.hour / 24)
    X["tgt_hour_cos"] = np.cos(2 * np.pi * tt.hour / 24)
    X["tgt_month_sin"] = np.sin(2 * np.pi * tt.month / 12)
    X["tgt_month_cos"] = np.cos(2 * np.pi * tt.month / 12)
    X["clim_target_gap"] = clim_at(tt, col, clim) - F["v"].to_numpy()
    return X


def stacked(df, col, clim, idx, hs, truth=None):
    """Training/eval matrix for origins `idx` and all horizons `hs`; target = change from now.

    `truth` (default: df[col]) is where the future values come from; the faulted-input test
    passes the clean series so that raw and corrected inputs are scored on identical hours."""
    F = origin_features(df, col, clim)
    v = F["v"].to_numpy()
    truth = df[col].to_numpy(float) if truth is None else np.asarray(truth, float)
    ts = df["timestamp"]
    parts, ys, meta = [], [], []
    for h in hs:
        i = idx[idx + h < len(df)]
        X = horizon_block(F.iloc[i], ts.iloc[i], col, clim, h)
        y = truth[i + h] - v[i]
        ok = ~np.isnan(y)
        parts.append(X[ok])
        ys.append(y[ok])
        meta.append(pd.DataFrame({"i": i[ok], "h": h}))
    return pd.concat(parts), np.concatenate(ys), pd.concat(meta, ignore_index=True)


# ----------------------------------------------------------------------------- inference
class Forecaster:
    """Loads the saved models. predict() works on any stretch of readings."""

    def __init__(self):
        self.clim = load_climatology(MODEL_DIR / "climatology.joblib")
        self.m = {c: joblib.load(MODEL_DIR / f"forecast_{SHORT[c]}.joblib") for c in SENSORS}

    def predict(self, df, col, at=None, hs=HORIZONS):
        """Forecast for hours 1..24 after row `at` (default: last row of df).

        Returns dict(h, mean, lo, hi, persistence, climatology) as arrays."""
        df = df.reset_index(drop=True)
        i = (len(df) - 1) if at is None else int(at)
        F = origin_features(df.iloc[:i + 1], col, self.clim)
        Fi = F.iloc[[i]]
        t0 = df["timestamp"].iloc[i]
        v = float(Fi["v"].iloc[0])
        mean, lo, hi, clim_f = [], [], [], []
        for h in hs:
            X = horizon_block(Fi, [t0], col, self.clim, h)[self.m[col]["features"]]
            d = float(self.m[col]["model"].predict(X)[0])
            mean.append(v + d)
            qlo, qhi = self.m[col]["band"][int(h) - 1]
            lo.append(v + d + qlo)
            hi.append(v + d + qhi)
            clim_f.append(float(clim_at([t0 + pd.Timedelta(hours=int(h))], col, self.clim)[0]))
        return dict(h=np.asarray(hs), mean=np.array(mean), lo=np.array(lo), hi=np.array(hi),
                    persistence=np.full(len(hs), v), climatology=np.array(clim_f), start=t0)


# ----------------------------------------------------------------------------- training / evaluation
def _fit(df, col, clim):
    tr_end = df.index[df["timestamp"] <= TRAIN_END].max()
    idx = np.arange(168, tr_end - 24, TRAIN_STRIDE)       # 168 h of history for the longest window
    X, y, _ = stacked(df, col, clim, idx, HORIZONS)
    reg = HistGradientBoostingRegressor(max_iter=350, learning_rate=0.06, max_leaf_nodes=48,
                                        min_samples_leaf=60, l2_regularization=1.0,
                                        random_state=SEED_MODEL)
    reg.fit(X, y)
    return reg, list(X.columns)


def _predict_stacked(reg, feats, X):
    return reg.predict(X[feats])


def _val_band(reg, feats, df, col, clim):
    """10 % / 90 % quantiles of the signed error per horizon on 2018 (for the uncertainty band)."""
    idx = np.flatnonzero((df["timestamp"] >= VAL_START) & (df["timestamp"] <= VAL_END))
    idx = idx[::2]
    X, y, meta = stacked(df, col, clim, idx, HORIZONS)
    err = y - reg.predict(X[feats])
    band = []
    for h in HORIZONS:
        e = err[(meta["h"] == h).to_numpy()]
        band.append((float(np.quantile(e, QUANTILES[0])), float(np.quantile(e, QUANTILES[1]))))
    return band


def _metrics(rows, label, col, h, err):
    err = err[~np.isnan(err)]
    rows.append(dict(sensor=col, horizon_h=h, input=label, n=len(err),
                     mae=float(np.mean(np.abs(err))), rmse=float(np.sqrt(np.mean(err ** 2)))))


def main():
    base = pd.read_csv(BASE_CSV, parse_dates=["timestamp"])
    bench = pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])
    corr = pd.read_csv(BENCH_DIR / "corrected_test.csv", parse_dates=["timestamp"])
    train = base[base["timestamp"] <= TRAIN_END]
    clim = fit_climatology(train)
    test_idx = np.flatnonzero(base["timestamp"] >= TEST_START)

    clean_rows, fault_rows, cover = [], [], []
    for col in SENSORS:
        reg, feats = _fit(base, col, clim)
        band = _val_band(reg, feats, base, col, clim)
        joblib.dump(dict(model=reg, features=feats, band=band), MODEL_DIR / f"forecast_{SHORT[col]}.joblib")

        # ---- test on clean readings: model vs persistence vs climatology
        X, y, meta = stacked(base, col, clim, test_idx, REPORT_H)
        pred = reg.predict(X[feats])
        v = X["v"].to_numpy()
        tgt = v + y
        cl = X["clim_target_gap"].to_numpy() + v
        for h in REPORT_H:
            m = (meta["h"] == h).to_numpy()
            _metrics(clean_rows, "model", col, h, (v[m] + pred[m]) - tgt[m])
            _metrics(clean_rows, "persistence", col, h, v[m] - tgt[m])
            _metrics(clean_rows, "climatology", col, h, cl[m] - tgt[m])
            yest = base[col].to_numpy(float)[meta["i"].to_numpy()[m] + h - 24]
            _metrics(clean_rows, "same hour yesterday", col, h, yest - tgt[m])
            lo = np.array([band[h - 1][0]]); hi = np.array([band[h - 1][1]])
            inside = ((y[m] - pred[m]) >= lo) & ((y[m] - pred[m]) <= hi)
            cover.append(dict(sensor=col, horizon_h=h, band_nominal=0.8, band_hit_rate=float(inside.mean())))

        # ---- faulted test series: raw vs corrected vs clean inputs, truth = clean future
        ft = bench.set_index("timestamp").loc[base["timestamp"], f"fault_{SHORT[col]}"].to_numpy()
        raw = base.copy()
        raw[col] = bench.set_index("timestamp").loc[base["timestamp"], col].to_numpy()
        fixed = raw.copy()
        c = corr.set_index("timestamp")[f"{SHORT[col]}_corrected"]
        sel = fixed["timestamp"].isin(c.index)
        fixed.loc[sel, col] = c.reindex(fixed.loc[sel, "timestamp"]).to_numpy()
        # origins where a fault touched the last 24 h of this sensor (the case that matters)
        recent = pd.Series(ft != "normal").rolling(24, min_periods=1).max().to_numpy().astype(bool)
        sub = test_idx[recent[test_idx]]
        for label, d in [("faulted, raw readings", raw), ("faulted, corrected readings", fixed),
                         ("clean readings", base)]:
            Xf, yf, mf = stacked(d, col, clim, sub, REPORT_H, truth=base[col])
            clean_future = base[col].to_numpy(float)[mf["i"].to_numpy() + mf["h"].to_numpy()]
            pf = reg.predict(Xf[feats])
            for h in REPORT_H:
                m = (mf["h"] == h).to_numpy()
                _metrics(fault_rows, label, col, h, (Xf["v"].to_numpy()[m] + pf[m]) - clean_future[m])
                if label == "faulted, raw readings":
                    _metrics(fault_rows, "persistence on raw readings", col, h,
                             Xf["v"].to_numpy()[m] - clean_future[m])
        print(col, "done")

    cl = pd.DataFrame(clean_rows)
    cl["skill_vs_persistence"] = np.nan
    cl["skill_vs_best_baseline"] = np.nan
    for (c, h), g in cl.groupby(["sensor", "horizon_h"]):
        p = g.loc[g["input"] == "persistence", "mae"].iloc[0]
        best = g.loc[g["input"] != "model", "mae"].min()
        cl.loc[g.index, "skill_vs_persistence"] = 1 - g["mae"] / p
        cl.loc[g.index, "skill_vs_best_baseline"] = 1 - g["mae"] / best
    cl.to_csv(TABLE_DIR / "model_forecast_eval.csv", index=False)
    pd.DataFrame(fault_rows).to_csv(TABLE_DIR / "model_forecast_faulted_input.csv", index=False)
    pd.DataFrame(cover).to_csv(TABLE_DIR / "model_forecast_band.csv", index=False)
    print(cl.round(3).to_string())
    print(pd.DataFrame(fault_rows).round(3).to_string())
    print(pd.DataFrame(cover).round(3).to_string())


if __name__ == "__main__":
    main()
