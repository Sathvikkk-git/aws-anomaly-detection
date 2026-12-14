"""Neighbour-station (spatial consistency) check.

Real weather services check each station against nearby stations: a slow drift
or offset looks like weather at one station, but not when the neighbours
disagree. Method (a spatial regression test):

  1. Inputs: the same variable at 6 neighbouring locations (data/neighbours/,
     downloaded by fetch_neighbours.py), their 24 h means, and time of day/season.
  2. A gradient-boosting model, fitted on the clean training years only,
     predicts what this station should read from its neighbours.
  3. Score = largest standardised residual over 1 h, 24 h and 72 h centred
     means; residual spread estimated out-of-fold (5 time blocks), as for xreg.
  4. Jitter check (added later, for random noise): the median hour-to-hour change of
     the residual over 24 h. Flagged when it is more than twice what is normal.

Assumption: the neighbours themselves are fault-free (no faults are injected
into them). In a real network the check runs on every station in turn.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict

from common import ROOT, SEED_MODEL, UNITS
from features import time_features

NB_DIR = ROOT / "data" / "neighbours"
SLOW_WINDOWS = (24, 72)
SMOOTH_H = 5


def names():
    """Neighbour files present in data/neighbours/ (fixed order from fetch_neighbours.py)."""
    from fetch_neighbours import NEIGHBOURS
    return [n for n, _, _ in NEIGHBOURS if (NB_DIR / f"{n}.csv").exists()]


def available():
    return len(names()) >= 3


@lru_cache(maxsize=1)
def _all():
    frames = {}
    for n in names():
        d = pd.read_csv(NB_DIR / f"{n}.csv", parse_dates=["timestamp"])
        frames[n] = d.drop_duplicates("timestamp").set_index("timestamp")
    return frames


def meta():
    """Requested coordinates for every neighbour, plus grid cell/elevation where recorded."""
    from fetch_neighbours import NEIGHBOURS
    m = pd.DataFrame([dict(name=n, req_lat=la, req_lon=lo) for n, la, lo in NEIGHBOURS
                      if n in names()])
    path = NB_DIR / "neighbours_meta.csv"
    if path.exists():
        rec = pd.read_csv(path).drop(columns=["req_lat", "req_lon"], errors="ignore")
        m = m.merge(rec, on="name", how="left")
    return m


def neighbour_values(timestamps, col):
    """DataFrame [len(timestamps) x n_neighbours] of the variable at each neighbour."""
    ts = pd.DatetimeIndex(timestamps)
    out = pd.DataFrame(index=range(len(ts)))
    for n, d in _all().items():
        out[n] = d[col].reindex(ts).interpolate(limit_direction="both").to_numpy()
    return out


def inputs(df, col):
    nb = neighbour_values(df["timestamp"], col)
    X = nb.copy()
    for n in nb:
        X[f"{n}_mean24"] = nb[n].rolling(24, center=True, min_periods=1).mean()
    X["nb_mean"] = nb.mean(axis=1)
    X = X.join(time_features(df["timestamp"].reset_index(drop=True)))
    return X


def fit(df_train, col):
    """Fit on clean training rows. Returns the model dict stored with the detectors."""
    X = inputs(df_train.reset_index(drop=True), col)
    y = df_train[col].interpolate(limit_direction="both").to_numpy()
    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                        random_state=SEED_MODEL)
    oof = cross_val_predict(reg, X, y, cv=KFold(n_splits=5, shuffle=False))
    reg.fit(X, y)
    r = pd.Series(y - oof)
    sd = {1: float(r.std())}
    for w in SLOW_WINDOWS:
        sd[w] = float(r.rolling(w, center=True, min_periods=1).mean().std())
    return dict(reg=reg, sd=sd, neighbours=list(X.columns[:len(names())]),
                oof_r2=float(1 - (r ** 2).mean() / np.var(y))), oof


def raw_score(model, df, col, pred=None):
    """Unsmoothed score and the prediction (what the neighbours say)."""
    df = df.reset_index(drop=True)
    if pred is None:
        pred = model["reg"].predict(inputs(df, col))
    x = df[col].interpolate(limit_direction="both").to_numpy()
    resid = pd.Series(x - pred)
    parts = [resid.abs() / model["sd"][1]]
    for w in SLOW_WINDOWS:
        parts.append(resid.rolling(w, center=True, min_periods=1).mean().abs() / model["sd"][w])
    return np.max(np.vstack([p.to_numpy() for p in parts]), axis=0), pred


JITTER_H = 24          # window of the jitter check
JITTER_THR = 2.0       # chosen on the 2018 validation draws (grid 0.8-2.5), see DECISION_LOG


def jitter(model, df, col, pred=None):
    """Hour-to-hour roughness of the residual (reading minus what the neighbours say), in units of
    the normal 1 h residual spread. Slow weather changes cancel in the residual; random noise does not.
    A rolling median over 24 h makes isolated spikes irrelevant (the rules already catch those)."""
    df = df.reset_index(drop=True)
    if pred is None:
        pred = model["reg"].predict(inputs(df, col))
    x = df[col].interpolate(limit_direction="both").to_numpy()
    d = pd.Series(x - pred).diff().abs().fillna(0.0)
    j = d.rolling(JITTER_H, center=True, min_periods=1).median() / model["sd"][1]
    return j.rolling(SMOOTH_H, center=True, min_periods=1).median().to_numpy()


def jitter_flag(model, df, col, pred=None):
    return jitter(model, df, col, pred) > JITTER_THR


def score(model, df, col):
    s, _ = raw_score(model, df, col)
    return pd.Series(s).rolling(SMOOTH_H, center=True, min_periods=1).median().to_numpy()


def reason(model, df, col, i):
    df = df.reset_index(drop=True)
    _, pred = raw_score(model, df, col)
    nb = neighbour_values(df["timestamp"], col).iloc[i]
    u = UNITS[col]
    x = df[col].interpolate(limit_direction="both")
    lo = max(0, i - 23)
    gap24 = float((x.iloc[lo:i + 1] - pred[lo:i + 1]).mean())
    near = ", ".join(f"{n.title()} {v:.1f}" for n, v in nb.items())
    return (f"Neighbour stations read {near} {u}. From them this station should read about "
            f"{pred[i]:.1f} {u}, but it reads {x.iloc[i]:.1f} {u} "
            f"(average gap over the last 24 h: {gap24:+.1f} {u}).")
