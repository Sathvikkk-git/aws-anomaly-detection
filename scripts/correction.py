"""Fault correction: replace flagged readings with the best available estimate.

Detection says *when* a sensor cannot be trusted; correction says *what it
probably should have read*. Candidate estimates for a flagged hour:

  keep           leave the reading as it is (chosen when every estimate is worse,
                 e.g. short stretches that are mostly false alarms)
  interp         straight line between the last and next trusted reading
  expected       what the final detector's partner model expects (neighbour
                 stations for all three sensors in the current build)
  xreg           what the other two sensors, wind, rain and time suggest
  blend          mean of expected and xreg
  expected_bias  expected + how far this sensor was from `expected` over its
                 last 48 trusted hours (a calibration the neighbours cannot know)
  mix            mean of interp and expected_bias

The method is chosen separately for every sensor and for three lengths of
flagged stretch (1-3 h, 4-12 h, 13+ h) on the 2018 validation fault draws, then
evaluated once on 2019-2020 against the true (clean) values, which exist
because the faults were injected.

    python scripts/correction.py      -> models/correction.joblib,
                                         outputs/tables/model_correction_*.csv,
                                         data/benchmark/corrected_test.csv
"""
import joblib
import numpy as np
import pandas as pd

from common import (MODEL_DIR, TABLE_DIR, BENCH_DIR, BENCH_CSV, BASE_CSV, VAL_DRAWS_CSV,
                    SENSORS, SHORT, FAULT_TYPES)

METHODS = ["keep", "interp", "expected", "xreg", "blend", "expected_bias", "mix"]
BUCKETS = [(1, 3), (4, 12), (13, 10 ** 9)]
BIAS_H = 48
CORR_PATH = MODEL_DIR / "correction.joblib"
CONTEXT = pd.Timedelta(days=15)


# ----------------------------------------------------------------------------- core
def gap_lengths(flag):
    """Length of the flagged stretch each flagged hour belongs to (0 for trusted hours)."""
    flag = np.asarray(flag, bool)
    grp = np.cumsum(np.r_[True, flag[1:] != flag[:-1]])
    size = pd.Series(flag).groupby(grp).transform("size").to_numpy()
    return np.where(flag, size, 0)


def estimate(r, method):
    """Estimate for every hour of result frame `r` (used only where r.flag is True)."""
    v = r["value"].to_numpy(float)
    flag = r["flag"].to_numpy(bool)
    exp = r["expected"].to_numpy(float)
    xr = r["expected_xreg"].to_numpy(float)
    if method == "expected":
        return exp
    if method == "keep":      # a missing reading cannot be kept: fall back to a straight line
        return np.where(np.isnan(v), pd.Series(np.where(flag, np.nan, v)).interpolate(
            limit_direction="both").to_numpy(), v)
    if method == "xreg":
        return xr
    if method == "blend":
        return 0.5 * (exp + xr)
    interp = pd.Series(np.where(flag, np.nan, v)).interpolate(limit_direction="both").to_numpy()
    if method == "interp":
        return interp
    # expected_bias / mix: calibrate `expected` on the trusted hours just before each stretch
    ok = ~flag & ~np.isnan(v)
    resid = np.where(ok, v - exp, np.nan)
    bias = np.zeros(len(v))
    starts = np.flatnonzero(flag & ~np.r_[False, flag[:-1]])
    ends = np.flatnonzero(flag & ~np.r_[flag[1:], False])
    for s, e in zip(starts, ends):
        w = resid[max(0, s - BIAS_H):s]
        w = w[~np.isnan(w)]
        bias[s:e + 1] = w.mean() if len(w) >= 6 else 0.0
    eb = exp + bias
    return eb if method == "expected_bias" else 0.5 * (interp + eb)


def load_params():
    return joblib.load(CORR_PATH) if CORR_PATH.exists() else None


def correct(r, col, params=None):
    """Return (corrected values, method used per hour) for result frame `r` of one sensor."""
    params = params if params is not None else load_params()
    flag = r["flag"].to_numpy(bool)
    v = r["value"].to_numpy(float)
    out = v.copy()
    used = np.full(len(v), "", dtype=object)
    if not flag.any():
        return out, used
    gl = gap_lengths(flag)
    cache = {}
    for b, (lo, hi) in enumerate(BUCKETS):
        sel = flag & (gl >= lo) & (gl <= hi)
        if not sel.any():
            continue
        m = params[col]["methods"][b] if params else "expected"
        if m not in cache:
            cache[m] = estimate(r, m)
        out[sel] = cache[m][sel]
        used[sel] = m
    return out, used


# ----------------------------------------------------------------------------- evaluation
def _analyse(eng, df, start):
    """Engine results for df, keeping the 15 days before `start` only as context."""
    df = df[df["timestamp"] >= start - CONTEXT].reset_index(drop=True)
    return df, eng.analyse(df)


def _frames(eng, base):
    """(split name, faulted frame, results) for the validation draws and the test period."""
    bench = pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])
    draws = pd.read_csv(VAL_DRAWS_CSV, parse_dates=["timestamp"])
    val_start = bench.loc[bench["split"] == "val", "timestamp"].min()
    test_start = bench.loc[bench["split"] == "test", "timestamp"].min()
    out = []
    v = bench[bench["timestamp"] < test_start]
    out.append(("val0",) + _analyse(eng, v, val_start))
    for d, g in draws.groupby("draw"):
        out.append((f"val{d}",) + _analyse(eng, g.drop(columns=["draw"]), val_start))
    out.append(("test",) + _analyse(eng, bench, test_start))
    return out, val_start, test_start


def _table(frames, base, which, params=None, methods=METHODS):
    """One row per flagged hour: sensor, method errors, gap length, fault type."""
    rows = []
    for name, df, res in frames:
        if (name == "test") != (which == "test"):
            continue
        tr = base.set_index("timestamp")
        for col in SENSORS:
            r = res[col]
            sp = df["split"].to_numpy()
            keep = (sp == which) if which == "test" else (sp == "val")
            truth = tr[col].reindex(df["timestamp"]).to_numpy(float)
            flag = r["flag"].to_numpy(bool)
            gl = gap_lengths(flag)
            ft = df[f"fault_{SHORT[col]}"].to_numpy()
            d = dict(sensor=col, gap=gl[keep & flag], truth_fault=ft[keep & flag],
                     obs=r["value"].to_numpy(float)[keep & flag], truth=truth[keep & flag])
            for m in methods:
                d[m] = estimate(r, m)[keep & flag]
            rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def main():
    from engine import Engine
    eng = Engine()
    base = pd.read_csv(BASE_CSV, parse_dates=["timestamp"])
    frames, val_start, test_start = _frames(eng, base)

    # ---- choose the method per sensor and gap length on the validation draws
    val = _table(frames, base, "val")
    params, sel_rows = {}, []
    for col in SENSORS:
        v = val[val["sensor"] == col]
        chosen = []
        for b, (lo, hi) in enumerate(BUCKETS):
            s = v[(v["gap"] >= lo) & (v["gap"] <= hi)]
            maes = {m: float(np.nanmean(np.abs(s[m] - s["truth"]))) if len(s) else np.inf
                    for m in METHODS}
            best = min(maes, key=maes.get)
            chosen.append(best)
            sel_rows.append(dict(sensor=col, gap_hours=f"{lo}-{hi if hi < 1e6 else '+'}",
                                 hours=len(s), observed_mae=float(np.nanmean(np.abs(s["obs"] - s["truth"]))) if len(s) else np.nan,
                                 chosen=best, **{f"mae_{m}": maes[m] for m in METHODS}))
        params[col] = dict(methods=chosen)
    joblib.dump(params, CORR_PATH)
    pd.DataFrame(sel_rows).to_csv(TABLE_DIR / "model_correction_selection_val.csv", index=False)
    print(pd.DataFrame(sel_rows)[["sensor", "gap_hours", "hours", "observed_mae", "chosen"]].to_string())

    # ---- evaluate on the test period (everything fixed on 2018)
    name, df, res = frames[-1]
    tr = base.set_index("timestamp")
    keep = (df["split"] == "test").to_numpy()
    ev, corr_out = [], pd.DataFrame({"timestamp": df.loc[keep, "timestamp"].to_numpy()})
    for col in SENSORS:
        r = res[col]
        cv, used = correct(r, col, params)
        truth = tr[col].reindex(df["timestamp"]).to_numpy(float)
        obs = r["value"].to_numpy(float)
        flag = r["flag"].to_numpy(bool)
        ft = df[f"fault_{SHORT[col]}"].to_numpy()
        faulty = ft != "normal"
        # raw readings with dropouts are NaN: count them as "no reading" (error undefined) in raw MAE
        err_raw = np.abs(obs - truth)
        err_cor = np.abs(cv - truth)
        corr_out[f"{SHORT[col]}_corrected"] = cv[keep]
        corr_out[f"{SHORT[col]}_flag"] = flag[keep].astype(int)

        def row(label, mask):
            m = keep & mask
            if not m.any():
                return None
            fixed_nan = np.nan_to_num(err_raw[m], nan=np.nan)
            return dict(sensor=col, group=label, hours=int(m.sum()),
                        raw_mae=float(np.nanmean(fixed_nan)) if np.isfinite(fixed_nan).any() else np.nan,
                        corrected_mae=float(np.mean(err_cor[m])),
                        flagged_share=float(flag[m].mean()),
                        reduced_error_share=float(np.mean(err_cor[m][flag[m]] < np.nan_to_num(err_raw[m][flag[m]], nan=np.inf))) if flag[m].any() else np.nan)

        for label, mask in [("all hours", np.ones(len(df), bool)),
                            ("hours with a fault", faulty),
                            ("hours without a fault", ~faulty),
                            ("false-alarm hours (flagged, no fault)", flag & ~faulty)]:
            x = row(label, mask)
            if x:
                ev.append(x)
        for t in FAULT_TYPES:
            x = row(f"fault: {t}", ft == t)
            if x:
                ev.append(x)
    e = pd.DataFrame(ev)
    e.to_csv(TABLE_DIR / "model_correction_eval.csv", index=False)
    corr_out.to_csv(BENCH_DIR / "corrected_test.csv", index=False)
    print(e.round(3).to_string())


if __name__ == "__main__":
    main()
