"""Step M4: Sensor Health Index (SHI) — a daily 0-100 score per sensor.

How it is computed (2018-2020, the years that contain injected faults):
  1. Every hour flagged by the final (hybrid) detector gets a fault type and a
     confidence from the diagnosis classifier (missing values are always 'dropout',
     confidence 1).
  2. Hourly penalty = severity weight of that fault type x confidence
     (0 for hours that are not flagged).
  3. Daily SHI = 100 x (1 - mean hourly penalty over the day's 24 hours).
     7-day SHI = mean of the last 7 daily values.
  4. Status: Healthy >= 90, Watch 70-90, Faulty < 70.
  5. Station SHI = lowest of the three sensors that day (weakest link).

Severity weights = how much of the hour's information is lost (a design choice):
  stuck, dropout 1.0  - reading carries no information
  drift, offset  0.8  - systematic bias; usable only after correction
  noise          0.6  - random error; partly usable
  spike          0.5  - one bad point, easy to remove

Check against ground truth: the same formula applied to the TRUE injected labels
(confidence 1) gives a "true health" per day; the SHI is compared with it.

Outputs
  data/benchmark/sensor_health_hourly.csv   per hour x sensor: flag, type, confidence, penalty
  data/benchmark/sensor_health_daily.csv    per day x sensor: SHI, 7-day SHI, status, true health
  outputs/tables/model_health_index_eval.csv
  outputs/figures/models/m05_sensor_health_index.png
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from common import (BENCH_CSV, BENCH_DIR, MODEL_DIR, TABLE_DIR, FIG_DIR, SENSORS, SHORT,
                    FAULT_TYPES)
from train_diagnosis import diagnosis_features, fault_type_prediction
from features import load_climatology

SEVERITY = {"normal": 0.0, "spike": 0.5, "noise": 0.6, "drift": 0.8, "offset": 0.8,
            "stuck": 1.0, "dropout": 1.0}
HEALTHY, WATCH = 90.0, 70.0


def status_of(shi):
    return np.where(shi >= HEALTHY, "Healthy", np.where(shi >= WATCH, "Watch", "Faulty"))


def main():
    bench = pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])
    scores = pd.read_csv(BENCH_DIR / "detector_scores.csv", parse_dates=["timestamp"])
    clim = load_climatology(MODEL_DIR / "climatology.joblib")
    evald = (bench["split"] != "train").to_numpy()   # 2018-2020

    hourly = pd.DataFrame({"timestamp": bench.loc[evald, "timestamp"].to_numpy(),
                           "split": bench.loc[evald, "split"].to_numpy()})
    for col in SENSORS:
        sh = SHORT[col]
        clf = joblib.load(MODEL_DIR / f"diagnosis_{sh}.joblib")
        X = diagnosis_features(bench, col, clim)[evald]
        ftype, conf = fault_type_prediction(clf.predict_proba(X), list(clf.classes_))
        flag = scores.loc[evald, f"{sh}_hybrid_flag"].to_numpy() == 1
        missing = bench.loc[evald, col].isna().to_numpy()
        ftype = np.where(missing, "dropout", ftype)
        conf = np.where(missing, 1.0, conf)
        pred = np.where(flag, ftype, "normal")
        conf = np.where(flag, conf, 0.0)
        true = bench.loc[evald, f"fault_{sh}"].to_numpy()
        hourly[f"{sh}_value"] = bench.loc[evald, col].to_numpy()
        hourly[f"{sh}_flag"] = flag.astype(int)
        hourly[f"{sh}_pred_type"] = pred
        hourly[f"{sh}_confidence"] = np.round(conf, 3)
        hourly[f"{sh}_penalty"] = np.round(pd.Series(pred).map(SEVERITY).to_numpy() * conf, 4)
        hourly[f"{sh}_true_type"] = true
        hourly[f"{sh}_true_penalty"] = pd.Series(true).map(SEVERITY).to_numpy()
    hourly.to_csv(BENCH_DIR / "sensor_health_hourly.csv", index=False)

    hourly["date"] = hourly["timestamp"].dt.floor("D")
    daily = hourly.groupby("date").agg(split=("split", "first"))
    for col in SENSORS:
        sh = SHORT[col]
        g = hourly.groupby("date")
        daily[f"{sh}_shi"] = (100 * (1 - g[f"{sh}_penalty"].mean())).round(2)
        daily[f"{sh}_shi_7d"] = daily[f"{sh}_shi"].rolling(7, min_periods=1).mean().round(2)
        daily[f"{sh}_status"] = status_of(daily[f"{sh}_shi"])
        daily[f"{sh}_true_health"] = (100 * (1 - g[f"{sh}_true_penalty"].mean())).round(2)
        daily[f"{sh}_flagged_hours"] = g[f"{sh}_flag"].sum()
    daily["station_shi"] = daily[[f"{SHORT[c]}_shi" for c in SENSORS]].min(axis=1)
    daily["station_status"] = status_of(daily["station_shi"])
    daily = daily.reset_index()
    daily.to_csv(BENCH_DIR / "sensor_health_daily.csv", index=False)

    # ---- evaluation on test days (2019-01 .. 2020-06)
    rows = []
    te = daily[daily["split"] == "test"]
    for col in SENSORS:
        sh = SHORT[col]
        shi, true = te[f"{sh}_shi"].to_numpy(), te[f"{sh}_true_health"].to_numpy()
        bad_true = true < HEALTHY          # days that truly are not healthy
        bad_pred = shi < HEALTHY
        st_pred, st_true = status_of(shi), status_of(true)
        rows.append(dict(
            sensor=col, test_days=len(te),
            spearman_r=round(spearmanr(shi, true).statistic, 3),
            mae_points=round(float(np.abs(shi - true).mean()), 2),
            true_unhealthy_days=int(bad_true.sum()),
            unhealthy_days_caught=round(float((bad_pred & bad_true).sum() / max(bad_true.sum(), 1)), 3),
            false_warning_days=int((bad_pred & ~bad_true).sum()),
            false_warning_rate=round(float((bad_pred & ~bad_true).sum() / max((~bad_true).sum(), 1)), 3),
            status_agreement=round(float((st_pred == st_true).mean()), 3),
            mean_shi=round(float(shi.mean()), 2), mean_true_health=round(float(true.mean()), 2)))
    ev = pd.DataFrame(rows)
    ev.to_csv(TABLE_DIR / "model_health_index_eval.csv", index=False)
    print(ev.T.to_string())

    # ---- figure: test period SHI vs true health
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for ax, col in zip(axes, SENSORS):
        sh = SHORT[col]
        ax.axhspan(HEALTHY, 101, color="#0ca30c", alpha=0.07)
        ax.axhspan(WATCH, HEALTHY, color="#fab219", alpha=0.10)
        ax.axhspan(0, WATCH, color="#d03b3b", alpha=0.07)
        ax.plot(te["date"], te[f"{sh}_true_health"], color="#898781", lw=1.2,
                label="true health (from injected labels)")
        ax.plot(te["date"], te[f"{sh}_shi"], color="#2a78d6", lw=1.6, label="Sensor Health Index")
        ax.set_ylim(0, 101)
        ax.set_ylabel(f"{col}\nscore (0-100)")
        r = ev.set_index("sensor").loc[col]
        ax.set_title(f"{col}: Spearman r = {r.spearman_r}, unhealthy days caught = "
                     f"{r.unhealthy_days_caught:.0%}, false-warning days = {int(r.false_warning_days)}",
                     fontsize=10, loc="left")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Daily Sensor Health Index vs true health, test 2019-01 .. 2020-06 "
                 "(bands: Healthy >= 90, Watch 70-90, Faulty < 70)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "m05_sensor_health_index.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
