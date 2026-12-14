"""Step M2a: train the deep-learning detectors (needs PyTorch; optional step).

    python scripts/train_deep.py

Per sensor, trains an LSTM autoencoder and a Transformer (see deep_models.py)
on the clean training years only:
  fit      2012-06 .. 2016-12
  holdout  2017  (early stopping and residual spread; still training period, no faults)
Validation 2018 and test 2019-20 are never seen here. The trained networks are
exported to ONNX (models/deep_<kind>_<sensor>.onnx + .json with the input
normalisation), which train_detectors.py and the app run with onnxruntime.

If PyTorch is not installed, the pipeline still runs: train_detectors.py uses
the ONNX files already in models/.
"""
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import BENCH_CSV, MODEL_DIR, TABLE_DIR, SENSORS, SHORT, SEED_MODEL
from features import fit_climatology
import deep_models as dm

warnings.filterwarnings("ignore")
torch.set_num_threads(max(1, os.cpu_count() or 1))
FIT_END = "2016-12-31 23:00:00"
STRIDE_TRAIN = 6
EPOCHS, PATIENCE, BATCH, LR = 80, 6, 256, 2e-3


class LSTMAE(nn.Module):
    def __init__(self, c_in, window, hidden=32, latent=8):
        super().__init__()
        self.window = window
        self.enc = nn.LSTM(c_in, hidden, batch_first=True)
        self.to_lat = nn.Linear(hidden, latent)
        self.from_lat = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        lat = self.to_lat(h[-1])
        d = self.from_lat(lat).unsqueeze(1).expand(-1, self.window, -1)
        y, _ = self.dec(d)
        return self.out(y).squeeze(-1)


class SeqTransformer(nn.Module):
    def __init__(self, c_in, window, d=32, heads=4, layers=2):
        super().__init__()
        self.inp = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.randn(1, window, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=64, dropout=0.1,
                                           batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, 1)

    def forward(self, x):
        return self.out(self.enc(self.inp(x) + self.pos)).squeeze(-1)


def windows_xy(X, y, window, stride):
    idx = np.arange(0, len(X) - window + 1, stride)
    return (torch.tensor(np.stack([X[i:i + window] for i in idx]), dtype=torch.float32),
            torch.tensor(np.stack([y[i:i + window] for i in idx]), dtype=torch.float32))


def train_one(kind, col, df, clim):
    sh = SHORT[col]
    torch.manual_seed(SEED_MODEL)
    np.random.seed(SEED_MODEL)
    fit = (df["timestamp"] <= FIT_END).to_numpy()
    X, z = dm.channels(df, col, clim, kind)
    mu, sd = X[fit].mean(axis=0), X[fit].std(axis=0) + 1e-6
    y_mu, y_sd = (0.0, 1.0) if kind == "lstm_ae" else (float(z[fit].mean()), float(z[fit].std()))
    z = (z - y_mu) / y_sd
    Xn = (X - mu) / sd
    W = dm.SPECS[kind]["window"]
    Xtr, ytr = windows_xy(Xn[fit], z[fit], W, STRIDE_TRAIN)
    Xho, yho = windows_xy(Xn[~fit], z[~fit], W, STRIDE_TRAIN)
    model = (LSTMAE if kind == "lstm_ae" else SeqTransformer)(X.shape[1], W)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.MSELoss()
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        tl = 0.0
        for i in range(0, len(Xtr), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = lossf(model(Xtr[b]), ytr[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xho), yho).item()
        hist.append((ep + 1, tl / len(Xtr), vl))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()

    onnx_path = MODEL_DIR / f"deep_{kind}_{sh}.onnx"
    torch.onnx.export(model, (torch.zeros(1, W, X.shape[1]),), str(onnx_path),
                      input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
                      opset_version=17, dynamo=False)
    meta = dict(kind=kind, sensor=col, window=W, mu=mu.tolist(), sd=sd.tolist(),
                y_mu=y_mu, y_sd=y_sd,
                fit_period=["2012-06-02", "2016-12-31"], holdout="2017",
                epochs_run=len(hist), best_holdout_mse=round(best, 5),
                params=int(sum(p.numel() for p in model.parameters())))
    # Residual spread on the 2017 holdout (unseen by the weights), via the ONNX model
    ho_df = df[~fit].reset_index(drop=True)
    meta_path = MODEL_DIR / f"deep_{kind}_{sh}.json"
    meta_path.write_text(json.dumps(meta))
    pred, zz, _ = dm.predict(ho_df, col, clim, kind)
    r = pd.Series(zz - pred)
    meta["resid_sd"] = {"1": float(r.std())}
    for w in dm.SLOW_WINDOWS:
        meta["resid_sd"][str(w)] = float(r.rolling(w, center=True, min_periods=1).mean().std())
    meta["holdout_r2"] = float(1 - (r ** 2).mean() / np.var(zz))
    meta_path.write_text(json.dumps(meta))
    return meta, hist


def main(kinds=None, sensors=None):
    df = pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])
    df = df[df["split"] == "train"].reset_index(drop=True)
    clim = fit_climatology(df)
    rows = []
    for col in sensors or SENSORS:
        for kind in kinds or dm.SPECS:
            t0 = time.time()
            meta, hist = train_one(kind, col, df, clim)
            rows.append(dict(sensor=col, model=kind, window_h=meta["window"],
                             parameters=meta["params"], epochs=meta["epochs_run"],
                             holdout_mse=meta["best_holdout_mse"],
                             holdout_r2=round(meta["holdout_r2"], 4),
                             train_seconds=round(time.time() - t0, 1)))
            print(f"{col:22s} {kind:12s} epochs {meta['epochs_run']:2d}  holdout MSE "
                  f"{meta['best_holdout_mse']:.4f}  R2 {meta['holdout_r2']:.3f}  "
                  f"({time.time() - t0:.0f} s)")
    if kinds is None and sensors is None:
        pd.DataFrame(rows).to_csv(TABLE_DIR / "model_deep_training.csv", index=False)


if __name__ == "__main__":
    main()
