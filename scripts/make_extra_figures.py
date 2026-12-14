"""Three presentation figures for the repair, forecast and overfitting work.

    python scripts/make_extra_figures.py
      -> outputs/figures/models/m06_repair_example.png
         outputs/figures/models/m07_forecast_from_broken_sensor.png
         outputs/figures/models/m08_overfit_check.png

The examples are the biggest real injected faults in the 2019-20 test period (not hand-picked
good-looking ones): the event with the largest average error for the fault type shown.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (FIG_DIR, TABLE_DIR, BASE_CSV, BENCH_CSV, SENSORS, SHORT, UNITS)

INK, FAULT, GOOD, SLATE, GRID = "#4B3A9C", "#B4233C", "#2E7D4F", "#1F2B33", "#D6DFD8"
NAME = {"temperature": "Temperature", "relative_humidity": "Humidity", "atmospheric_pressure": "Pressure"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": SLATE, "axes.labelcolor": SLATE,
                     "xtick.color": SLATE, "ytick.color": SLATE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6})


def biggest_event(bench, base, col, ftype):
    sh = SHORT[col]
    m = (bench[f"fault_{sh}"] == ftype) & (bench["split"] == "test") & (bench["timestamp"] >= "2019-03-01")
    dev = (bench[col] - base[col]).abs()
    ids = bench.loc[m, f"event_{sh}"]
    score = dev[m].groupby(ids).mean()
    return bench.index[bench[f"event_{sh}"] == score.idxmax()]


def window_result(eng, bench, lo, hi):
    w = bench.iloc[max(0, lo - 15 * 24):hi + 1].reset_index(drop=True)
    return w, eng.analyse(w), min(lo, 15 * 24)


def fig_repair(eng, bench, base):
    cases = [("temperature", "offset"), ("relative_humidity", "stuck"), ("atmospheric_pressure", "drift")]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    for ax, (col, ftype) in zip(axes, cases):
        ev = biggest_event(bench, base, col, ftype)
        lo, hi = ev[0] - 36, ev[-1] + 36
        w, res, off = window_result(eng, bench, lo, hi)
        r = res[col]
        start = off  # first plotted row in w
        t = w["timestamp"].iloc[start:]
        truth = base.set_index("timestamp")[col].reindex(t).to_numpy()
        sent, fixed, flag = r["value"].to_numpy()[start:], r["corrected"].to_numpy()[start:], r["flag"].to_numpy()[start:]
        ax.plot(t, truth, color=SLATE, lw=1.2, ls=(0, (1, 2)), label="true value")
        ax.plot(t, sent, color=FAULT, lw=1.6, label="as the sensor sent it")
        ax.plot(t, np.where(flag, fixed, np.nan), color=GOOD, lw=2.2, label="repaired")
        ax.fill_between(t, 0, 1, where=flag, transform=ax.get_xaxis_transform(), color=FAULT, alpha=0.08)
        e_raw = np.nanmean(np.abs(sent - truth)[flag]) if flag.any() else np.nan
        e_fix = np.nanmean(np.abs(fixed - truth)[flag]) if flag.any() else np.nan
        ax.set_title(f"{NAME[col]}: {ftype} fault. Average error on flagged hours {e_raw:.2f} → {e_fix:.2f} {UNITS[col]}",
                     loc="left", fontsize=10.5, color=SLATE)
        ax.set_ylabel(UNITS[col])
    axes[0].legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.35))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "m06_repair_example.png", dpi=150)
    plt.close(fig)


def fig_forecast(eng, fc, bench, base):
    cases = [("temperature", "drift"), ("relative_humidity", "offset"), ("atmospheric_pressure", "offset")]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9.5))
    for ax, (col, ftype) in zip(axes, cases):
        ev = biggest_event(bench, base, col, ftype)
        origin = ev[int(0.75 * (len(ev) - 1))]
        w, res, off = window_result(eng, bench, origin - 72, origin)
        r = res[col]
        i = len(w) - 1
        raw = fc.predict(w, col, at=i)
        w2 = w.copy()
        w2[col] = r["corrected"].to_numpy()
        rep = fc.predict(w2, col, at=i)
        hist = slice(i - 71, i + 1)
        th = w["timestamp"].iloc[hist]
        tf = w["timestamp"].iloc[i] + pd.to_timedelta(raw["h"], unit="h")
        truth = base.set_index("timestamp")[col]
        ax.plot(th, r["value"].to_numpy()[hist], color=FAULT, lw=1.6, label="readings as received")
        ax.plot(th, r["corrected"].to_numpy()[hist], color=GOOD, lw=1.4, alpha=0.9, label="repaired readings")
        ax.plot(tf, truth.reindex(tf).to_numpy(), color=SLATE, lw=1.4, ls=(0, (1, 2)), label="what really happened")
        ax.plot(tf, raw["mean"], color=FAULT, lw=2, ls="--", label="forecast from raw readings")
        ax.fill_between(tf, rep["lo"], rep["hi"], color=INK, alpha=0.15, label="80 % band (repaired)")
        ax.plot(tf, rep["mean"], color=INK, lw=2.2, label="forecast from repaired readings")
        ax.axvline(w["timestamp"].iloc[i], color=SLATE, lw=1)
        act = truth.reindex(tf).to_numpy()
        ax.set_title(f"{NAME[col]} ({ftype}): average error over the next 24 h: raw {np.mean(np.abs(raw['mean'] - act)):.2f}"
                     f" → repaired {np.mean(np.abs(rep['mean'] - act)):.2f} {UNITS[col]}", loc="left", fontsize=10.5, color=SLATE)
        ax.set_ylabel(UNITS[col])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "m07_forecast_from_broken_sensor.png", dpi=150)
    plt.close(fig)


def fig_overfit():
    d = pd.read_csv(TABLE_DIR / "model_overfit_check.csv")
    splits = ["fitted on (2012-17)", "validation 2018", "test 2019-20"]
    cols = [SLATE, "#8A7FC4", INK]
    panels = [("Forecast error, 6 h ahead (lower is better)", "forecast", "MAE at 6 h", True),
              ("Neighbour check R² (higher is better)", "regression", "R2 neighbour check", False),
              ("Fault type correct, faulty hours (higher is better)", "diagnosis", "type accuracy, faulty hours", False)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (title, part, measure, rel) in zip(axes, panels):
        x = np.arange(len(SENSORS))
        for k, (s, c) in enumerate(zip(splits, cols)):
            v = []
            for col in SENSORS:
                q = d[(d.part == part) & (d.sensor == col) & (d.measure == measure) & (d.split == s)]["value"]
                v.append(q.iloc[0])
            v = np.array(v)
            if rel:   # different units per sensor: show as share of the test error
                te = np.array([d[(d.part == part) & (d.sensor == col) & (d.measure == measure) & (d.split == splits[2])]["value"].iloc[0] for col in SENSORS])
                v = v / te
            ax.bar(x + (k - 1) * 0.27, v, 0.27, color=c, label=s)
        ax.set_xticks(x)
        ax.set_xticklabels([NAME[c] for c in SENSORS])
        ax.set_title(title, loc="left", fontsize=10.5, color=SLATE)
        if rel:
            ax.set_ylabel("share of the test-period error")
        if part == "regression":
            ax.set_ylim(0.9, 1.0)
        ax.grid(axis="x", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, frameon=False, loc="lower center")
    fig.suptitle("Fitted-on years look best (as expected for tree models); 2018 and 2019-20 are close to each other", x=0.01, ha="left", color=SLATE, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(FIG_DIR / "m08_overfit_check.png", dpi=150)
    plt.close(fig)


def main():
    from engine import Engine
    from forecast import Forecaster
    eng, fc = Engine(), Forecaster()
    base = pd.read_csv(BASE_CSV, parse_dates=["timestamp"])
    bench = pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])
    fig_repair(eng, bench, base)
    fig_forecast(eng, fc, bench, base)
    fig_overfit()
    print("saved m06, m07, m08 in", FIG_DIR)


if __name__ == "__main__":
    main()
