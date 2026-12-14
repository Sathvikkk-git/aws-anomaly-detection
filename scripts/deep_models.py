"""Deep-learning detectors: shared input building and ONNX inference.

Two models per sensor (trained by train_deep.py with PyTorch, exported to ONNX,
so running them needs only `onnxruntime`, not PyTorch):

  lstm_ae      LSTM autoencoder over 48 h windows of the sensor's own signal
               (climatology z-score, 1 h change, hour of day). It learns what a
               normal 48 h shape looks like; score = reconstruction error.
  transformer  Transformer encoder over 72 h windows of the OTHER sensors plus
               wind, rain and time. It predicts the sensor's reading (standardised)
               at every hour of the window; score = standardised residual over
               1 h / 24 h / 72 h means (like xreg, but with 3 days of context).

Windows are scored with stride 24 and only the central 24 hours of each window
are kept, so every hour is scored with context on both sides.
"""
import json

import numpy as np
import pandas as pd

from common import MODEL_DIR, SENSORS, SHORT
from features import fill_missing

KEEP = 24
SPECS = {"lstm_ae": dict(window=48), "transformer": dict(window=72)}
SLOW_WINDOWS = (24, 72)


def clim_z(df, col, clim):
    key = pd.MultiIndex.from_arrays([df["timestamp"].dt.month, df["timestamp"].dt.hour])
    c = clim[col].reindex(key)
    x = fill_missing(df[col])
    return ((x - c["mean"].to_numpy()) / c["std"].to_numpy()).to_numpy()


def channels(df, col, clim, kind):
    """Return (inputs [T, C], target [T]) for one sensor and model kind, unnormalised.
    lstm_ae target = climatology z-score; transformer target = raw reading."""
    ts = df["timestamp"]
    h, m = ts.dt.hour.to_numpy(), ts.dt.month.to_numpy()
    tf = [np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)]
    z = clim_z(df, col, clim)
    if kind == "lstm_ae":
        dz = np.diff(z, prepend=z[0])
        X = np.column_stack([z, dz] + tf)
        return X, z
    cols = [fill_missing(df[c]).to_numpy() for c in SENSORS if c != col]
    wd = np.deg2rad(df["wind_direction"].to_numpy())
    ws = df["wind_speed"].to_numpy()
    rain = np.log1p(df["rainfall"].to_numpy())
    X = np.column_stack(cols + [ws * np.sin(wd), ws * np.cos(wd), ws, rain]
                        + tf + [np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)])
    return X, fill_missing(df[col]).to_numpy()


def make_windows(X, window, stride):
    """Pad the series so that, with stride KEEP, every hour is in the centre of a window."""
    pad = (window - KEEP) // 2
    T = len(X)
    n = int(np.ceil(T / KEEP))
    Xp = np.pad(X, ((pad, pad + n * KEEP - T), (0, 0)), mode="edge")
    starts = np.arange(0, n * KEEP, stride)
    W = np.stack([Xp[s:s + window] for s in starts])
    return W.astype(np.float32), pad, T


def load(sh, kind):
    import onnxruntime as ort
    sess = ort.InferenceSession(str(MODEL_DIR / f"deep_{kind}_{sh}.onnx"),
                                providers=["CPUExecutionProvider"])
    meta = json.loads((MODEL_DIR / f"deep_{kind}_{sh}.json").read_text())
    return sess, meta


def predict(df, col, clim, kind, model=None):
    """Return (model output, standardised target, meta), one value per hour."""
    sh = SHORT[col]
    sess, meta = model or load(sh, kind)
    X, z = channels(df, col, clim, kind)
    X = (X - np.array(meta["mu"])) / np.array(meta["sd"])
    z = (z - meta.get("y_mu", 0.0)) / meta.get("y_sd", 1.0)
    W, pad, T = make_windows(X, SPECS[kind]["window"], KEEP)
    name = sess.get_inputs()[0].name
    out = np.concatenate([sess.run(None, {name: W[i:i + 512]})[0]
                          for i in range(0, len(W), 512)])          # [n, window]
    centre = out[:, pad:pad + KEEP].reshape(-1)[:T]
    return centre, z, meta


def deep_score(df, col, clim, kind, model=None):
    """Raw (unsmoothed) anomaly score per hour."""
    pred, z, meta = predict(df, col, clim, kind, model)
    resid = pd.Series(z - pred)
    if kind == "lstm_ae":
        return (resid ** 2).to_numpy(), pred
    sd = meta["resid_sd"]
    parts = [resid.abs() / sd["1"]]
    for w in SLOW_WINDOWS:
        parts.append(resid.rolling(w, center=True, min_periods=1).mean().abs() / sd[str(w)])
    return np.max(np.vstack([p.to_numpy() for p in parts]), axis=0), pred


def available():
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return all((MODEL_DIR / f"deep_{k}_{SHORT[c]}.onnx").exists() for k in SPECS for c in SENSORS)
