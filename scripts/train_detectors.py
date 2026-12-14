"""Step M2: train and evaluate anomaly detectors, one set per sensor.

Detectors
  rules    : WMO-style QC rules: range, missing, step, spike, persistence.
             Thresholds = largest value seen in the clean training period.
  iforest  : Isolation Forest on per-sensor features.
  autoenc  : MLP autoencoder; score = reconstruction error.
  xreg     : predicts the sensor from the other sensors + weather + time
             (gradient boosting); score = largest standardised residual over
             1 h, 24 h and 72 h centred means (slow faults: drift, offset).
  lstm_ae  : LSTM autoencoder over 48 h windows (deep_models.py, ONNX).
  transformer : Transformer predicting the sensor from the other variables
             over 72 h windows; score = standardised residual (ONNX).
  spatial  : neighbour-station check (spatial.py): predicts the sensor from the
             same variable at 6 nearby locations; score = standardised residual.
  ensemble : mean of all ML scores, each turned into a percentile of
             its own training-score distribution.
  ML scores are smoothed with a 5 h centred rolling median (persistence
  filter), so isolated one-hour blips do not raise alarms; single-point
  spikes are left to the rules.
  hybrid   : rules OR the ML detector (incl. ensemble) that gives the best
             validation F1 when combined with the rules (final detector).

Protocol
  fit     : 2012-06 .. 2017-12, clean (no injected faults)
  tune    : 2018 (validation), the benchmark draw + 4 extra independent fault
            draws pooled - one threshold per sensor x detector:
            max F1 subject to <= 2 % false alarms on normal hours
  report  : 2019-01 .. 2020-06 (test), never used for fitting or tuning
  Every ML detector also flags missing values (they cannot be scored).
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import (precision_recall_fscore_support, average_precision_score,
                             precision_recall_curve)

from common import (BENCH_CSV, VAL_DRAWS_CSV, MODEL_DIR, TABLE_DIR, FIG_DIR, SENSORS, SHORT, UNITS,
                    BOUNDS, FAULT_TYPES, SEED_MODEL)
from features import (fit_climatology, save_climatology, sensor_features, regression_inputs,
                      DETECTOR_FEATURES)
import deep_models as dm

# Deep-learning detectors (LSTM autoencoder, Transformer) join when their ONNX
# files exist (trained by train_deep.py) and onnxruntime is installed.
DEEP_MODELS = list(dm.SPECS) if dm.available() else []
# Neighbour-station check joins when data/neighbours/ holds the downloaded stations.
import spatial
SPATIAL = ["spatial"] if spatial.available() else []
ML_MODELS = ["iforest", "autoenc", "xreg"] + DEEP_MODELS + SPATIAL
SMOOTH_H = 5          # persistence filter (hours)
MAX_FA = 0.02         # false-alarm budget used when tuning thresholds
SLOW_WINDOWS = (24, 72)
EVENT_MIN_SHARE = 0.2  # an event counts as detected if >= 20 % of its hours are flagged
ALL_MODELS = ["rules"] + ML_MODELS + ["ensemble", "hybrid"]


# ----------------------------------------------------------------------------- rules
def fit_rules(F_train, col):
    run = np.expm1(F_train["log_const_run"])
    if col == "relative_humidity":   # saturated fog (>=99 %) legitimately stays flat
        run = run[F_train["value"] < 99]
    return dict(step=float(F_train["diff_prev"].abs().max()),
                spike=float(F_train["spike_dev"].abs().max()),
                run=float(run.max()))


def apply_rules(F, col, thr):
    lo, hi = BOUNDS[col]
    run = np.expm1(F["log_const_run"])
    persist = run > thr["run"]
    if col == "relative_humidity":
        persist &= F["value"] < 99
    parts = pd.DataFrame({
        "range": (F["value"] < lo) | (F["value"] > hi),
        "missing": F["is_missing"] == 1,
        "step": F["diff_prev"].abs() > thr["step"],
        "spike": F["spike_dev"].abs() > thr["spike"],
        "persistence": persist,
    })
    return parts.any(axis=1).to_numpy(), parts


# ----------------------------------------------------------------------------- ML
def fit_ml(F_train, X_train, y_train_target):
    Xd = F_train[DETECTOR_FEATURES].to_numpy()
    iso = IsolationForest(n_estimators=300, random_state=SEED_MODEL, n_jobs=-1).fit(Xd)

    scaler = StandardScaler().fit(Xd)
    ae = MLPRegressor(hidden_layer_sizes=(32, 8, 32), activation="relu", alpha=1e-4,
                      max_iter=300, early_stopping=True, random_state=SEED_MODEL)
    Z = scaler.transform(Xd)
    ae.fit(Z, Z)

    reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                        random_state=SEED_MODEL)
    # Out-of-fold predictions on the training years (5 contiguous time blocks),
    # so the residual spread reflects unseen data, not in-sample fit.
    oof = cross_val_predict(reg, X_train, y_train_target, cv=KFold(n_splits=5, shuffle=False))
    reg.fit(X_train, y_train_target)
    r = pd.Series(np.asarray(y_train_target) - oof)
    sds = {1: float(r.std())}
    for w in SLOW_WINDOWS:
        sds[w] = float(r.rolling(w, center=True, min_periods=1).mean().std())
    return dict(iforest=iso, scaler=scaler, autoenc=ae, xreg=reg, xreg_sd=sds), oof


def smooth(score):
    """Persistence filter: centred rolling median over SMOOTH_H hours."""
    return pd.Series(score).rolling(SMOOTH_H, center=True, min_periods=1).median().to_numpy()


def ml_scores(m, F, X, target_filled, xreg_pred=None):
    Xd = F[DETECTOR_FEATURES].to_numpy()
    out = {"iforest": -m["iforest"].score_samples(Xd)}
    Z = m["scaler"].transform(Xd)
    out["autoenc"] = ((m["autoenc"].predict(Z) - Z) ** 2).mean(axis=1)
    pred = m["xreg"].predict(X) if xreg_pred is None else xreg_pred
    resid = pd.Series(target_filled.to_numpy() - pred)
    z = [resid.abs() / m["xreg_sd"][1]]
    for w in SLOW_WINDOWS:
        z.append(resid.rolling(w, center=True, min_periods=1).mean().abs() / m["xreg_sd"][w])
    out["xreg"] = np.max(np.vstack([v.to_numpy() for v in z]), axis=0)
    # persistence filter
    for k in out:
        out[k] = smooth(out[k])
    return out


def frame_scores(m, d, col, clim):
    """All ML scores, rule flags and missing mask for a new frame, with fitted models."""
    F = sensor_features(d, col, clim)
    X = regression_inputs(d, col)
    sc = ml_scores(m, F, X, F["value"])
    for k in DEEP_MODELS:
        sc[k] = smooth(dm.deep_score(d, col, clim, k)[0])
    if SPATIAL:
        sc["spatial"] = spatial.score(m["spatial_model"], d, col)
        sc["jitter"] = spatial.jitter_flag(m["spatial_model"], d, col)
    sc["ensemble"] = ensemble_score(m, sc)
    rule_flag, _ = apply_rules(F, col, m["rules"])
    return sc, rule_flag, F["is_missing"].to_numpy() == 1


def ensemble_score(m, sc):
    ref = m["train_ref"]
    return np.mean([np.interp(sc[k], ref[k], np.linspace(0, 1, len(ref[k]))) for k in ML_MODELS],
                   axis=0)


def to_percentile(train_scores, scores):
    ref = np.sort(train_scores)
    return np.searchsorted(ref, scores, side="right") / len(ref)


# ----------------------------------------------------------------------------- metrics
def best_threshold(score, y):
    """Max F1 on validation among thresholds with false-alarm rate <= MAX_FA."""
    cand = np.unique(np.quantile(score, np.linspace(0.5, 0.9995, 500)))
    normal = ~y
    best = (-1, cand[-1])
    for t in cand:
        flag = score > t
        if (flag & normal).sum() / normal.sum() > MAX_FA:
            continue
        p, r, f, _ = precision_recall_fscore_support(y, flag, average="binary",
                                                     zero_division=0)
        if f > best[0]:
            best = (f, t)
    return float(best[1])


def event_recall(flag, event_ids):
    ev = pd.DataFrame({"flag": flag, "eid": event_ids})
    share = ev[ev["eid"] >= 0].groupby("eid")["flag"].mean()
    return float((share >= EVENT_MIN_SHARE).mean()) if len(share) else np.nan


def metrics(flag, y, score, event_ids):
    p, r, f, _ = precision_recall_fscore_support(y, flag, average="binary", zero_division=0)
    normal = ~y
    return dict(precision=p, recall=r, f1=f,
                pr_auc=average_precision_score(y, score) if score is not None else np.nan,
                false_alarms_per_1000h=1000 * (flag & normal).sum() / normal.sum(),
                event_recall=event_recall(flag, event_ids))


# ----------------------------------------------------------------------------- main
def main():
    df = pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])
    tr = (df["split"] == "train").to_numpy()
    clim = fit_climatology(df[tr])
    save_climatology(clim, MODEL_DIR / "climatology.joblib")

    draws = pd.read_csv(VAL_DRAWS_CSV, parse_dates=["timestamp"])
    score_table = df[["timestamp", "split"]].copy()
    rows, type_rows, rule_rows, chosen, pooled_rows = [], [], [], [], []
    spatial_rows = []

    for col in SENSORS:
        sh = SHORT[col]
        print(f"--- {col}")
        F = sensor_features(df, col, clim)
        X = regression_inputs(df, col)
        target = F["value"]
        y = (df[f"fault_{sh}"] != "normal").to_numpy()
        eid = df[f"event_{sh}"].to_numpy()
        miss = F["is_missing"].to_numpy() == 1
        assert not y[tr].any(), "training period must be clean"

        rule_thr = fit_rules(F[tr], col)
        m, oof = fit_ml(F[tr], X[tr], target[tr])
        m["rules"] = rule_thr
        pred = m["xreg"].predict(X)
        pred[tr] = oof        # training rows scored out-of-fold (reference distribution)
        scores = ml_scores(m, F, X, target, xreg_pred=pred)
        for k in DEEP_MODELS:
            scores[k] = smooth(dm.deep_score(df, col, clim, k)[0])
        m["deep_models"] = DEEP_MODELS
        if SPATIAL:
            sm, sp_oof = spatial.fit(df[tr], col)
            sp_pred = sm["reg"].predict(spatial.inputs(df, col))
            sp_pred[tr] = sp_oof          # training rows scored out-of-fold
            m["spatial_model"] = sm
            spatial_rows.append(dict(sensor=col, neighbours=len(spatial.names()),
                                     fit_r2_out_of_fold=round(sm["oof_r2"], 4),
                                     resid_sd_1h=round(sm["sd"][1], 3),
                                     resid_sd_24h=round(sm["sd"][24], 3),
                                     resid_sd_72h=round(sm["sd"][72], 3)))
            scores["spatial"] = smooth(spatial.raw_score(sm, df, col, pred=sp_pred)[0])
            jit = spatial.jitter_flag(sm, df, col, pred=sp_pred)
        # training-score quantiles: lets new data be turned into percentiles (ensemble)
        m["train_ref"] = {k: np.quantile(scores[k][tr], np.linspace(0, 1, 2001))
                          for k in ML_MODELS}
        scores["ensemble"] = ensemble_score(m, scores)
        rule_flag, rule_parts = apply_rules(F, col, rule_thr)
        rule_thr_named = dict(step=rule_thr["step"], spike=rule_thr["spike"],
                              persistence=rule_thr["run"])
        scores["rules"] = rule_flag.astype(float)

        va = (df["split"] == "val").to_numpy()
        te = (df["split"] == "test").to_numpy()
        # Validation pool: the benchmark's 2018 + the extra fault draws of 2018
        P = {k: [scores[k][va]] for k in ML_MODELS + ["ensemble"]}
        P_jit = [jit[va]] if SPATIAL else []
        P_y, P_miss, P_rule = [y[va]], [miss[va]], [rule_flag[va]]
        for _, d in draws.groupby("draw"):
            d = d.reset_index(drop=True)
            sc, rf, ms = frame_scores(m, d, col, clim)
            v = (d["split"] == "val").to_numpy()
            for k in P:
                P[k].append(sc[k][v])
            if SPATIAL:
                P_jit.append(sc["jitter"][v])
            P_y.append((d[f"fault_{sh}"] != "normal").to_numpy()[v])
            P_miss.append(ms[v])
            P_rule.append(rf[v])
        P = {k: np.concatenate(v) for k, v in P.items()}
        P_y, P_miss, P_rule = map(np.concatenate, (P_y, P_miss, P_rule))
        P_jit = np.concatenate(P_jit) if SPATIAL else None

        thresholds, flags, P_flags = {}, {"rules": rule_flag}, {}
        for k in ML_MODELS + ["ensemble"]:
            thresholds[k] = best_threshold(P[k][~P_miss], P_y[~P_miss])
            flags[k] = (scores[k] > thresholds[k]) | miss
            P_flags[k] = (P[k] > thresholds[k]) | P_miss
            if k == "spatial" and SPATIAL:          # neighbour check = residual size OR jitter
                flags[k] = flags[k] | jit
                P_flags[k] = P_flags[k] | P_jit
        # Final detector: rules OR the ML model whose combination with the rules
        # gives the best F1 on the pooled validation draws (2018 only).
        best_k, best_f = None, -1
        flags["none"] = np.zeros(len(df), bool)
        P_flags["none"] = np.zeros(len(P_y), bool)
        scores["none"] = np.zeros(len(df))
        thresholds["none"] = np.nan
        for k in ["none"] + ML_MODELS + ["ensemble"]:   # "none" = rules only
            comb = P_rule | P_flags[k]
            f1 = precision_recall_fscore_support(P_y, comb, average="binary",
                                                 zero_division=0)[2]
            pooled_rows.append(dict(sensor=col, partner=k, pooled_val_f1=round(f1, 4)))
            if f1 > best_f:
                best_k, best_f = k, f1
        flags["hybrid"] = flags["rules"] | flags[best_k]
        scores["hybrid"] = np.where(rule_flag, scores[best_k].max() + 1, scores[best_k])
        m["thresholds"] = thresholds
        m["hybrid_ml_model"] = best_k
        chosen.append(dict(sensor=col, hybrid_ml_model=best_k, pooled_val_f1=round(best_f, 4),
                           val_draws=1 + draws["draw"].nunique(),
                           threshold=thresholds[best_k]))
        print(f"  hybrid = rules OR {best_k} (pooled val F1 {best_f:.3f}, "
              f"{1 + draws['draw'].nunique()} draws)")
        joblib.dump(m, MODEL_DIR / f"detectors_{sh}.joblib")

        for k in ALL_MODELS:
            score_table[f"{sh}_{k}_score"] = np.round(scores[k], 5)
            score_table[f"{sh}_{k}_flag"] = flags[k].astype(int)
            for split, mask in [("val", va), ("test", te)]:
                s = None if k == "rules" else scores[k][mask]
                rows.append(dict(sensor=col, model=k, split=split,
                                 **metrics(flags[k][mask], y[mask], s, eid[mask])))
            # recall by fault type on test
            for ft in FAULT_TYPES:
                msk = te & (df[f"fault_{sh}"] == ft).to_numpy()
                type_rows.append(dict(sensor=col, model=k, fault_type=ft,
                                      row_recall=flags[k][msk].mean(),
                                      event_recall=event_recall(flags[k][msk], eid[msk])))
        for part in rule_parts:
            rule_rows.append(dict(sensor=col, rule=part,
                                  threshold=rule_thr_named.get(part, np.nan),
                                  test_flags=int(rule_parts[part][te].sum()),
                                  test_true_faults=int((rule_parts[part][te] & y[te]).sum())))
        score_table[f"fault_{sh}"] = df[f"fault_{sh}"]
        score_table[f"event_{sh}"] = df[f"event_{sh}"]
        print(f"  rule thresholds {rule_thr}")
        print(f"  ML thresholds {thresholds}")

        # PR curves on test
        fig, ax = plt.subplots(figsize=(6, 5))
        for k in ML_MODELS + ["ensemble"]:
            pr, rc, _ = precision_recall_curve(y[te], scores[k][te])
            ax.plot(rc, pr, label=f"{k} (AP={average_precision_score(y[te], scores[k][te]):.2f})")
        mt = metrics(flags["rules"][te], y[te], None, eid[te])
        ax.scatter(mt["recall"], mt["precision"], c="k", zorder=5, label="rules")
        mt = metrics(flags["hybrid"][te], y[te], None, eid[te])
        ax.scatter(mt["recall"], mt["precision"], c="red", marker="*", s=150, zorder=5,
                   label="hybrid (chosen)")
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
               title=f"Precision-recall, test 2019-20 — {col}")
        ax.legend(fontsize=8, loc="lower left")
        fig.savefig(FIG_DIR / f"m01_pr_curve_{sh}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    met = pd.DataFrame(rows).round(4)
    met.to_csv(TABLE_DIR / "model_detection_metrics.csv", index=False)
    typ = pd.DataFrame(type_rows).round(4)
    typ.to_csv(TABLE_DIR / "model_recall_by_fault_type.csv", index=False)
    pd.DataFrame(rule_rows).round(4).to_csv(TABLE_DIR / "model_rule_breakdown.csv", index=False)
    pd.DataFrame(chosen).to_csv(TABLE_DIR / "model_final_detector_choice.csv", index=False)
    if spatial_rows:
        sp = pd.DataFrame(spatial_rows)
        t = met[met.split == "test"].set_index(["sensor", "model"])
        ch = pd.DataFrame(chosen).set_index("sensor")
        for c, name in [("spatial", "check_alone"), ("rules", "rules_alone"), ("hybrid", "final")]:
            sp[f"test_f1_{name}"] = [t.loc[(s_, c), "f1"] for s_ in sp.sensor]
        sp["threshold"] = [round(ch.loc[s_, "threshold"], 3) if ch.loc[s_, "hybrid_ml_model"] ==
                           "spatial" else np.nan for s_ in sp.sensor]
        sp.to_csv(TABLE_DIR / "model_spatial_check.csv", index=False)
    pd.DataFrame(pooled_rows).pivot(index="partner", columns="sensor",
                                    values="pooled_val_f1")[SENSORS].to_csv(
        TABLE_DIR / "model_hybrid_selection_val.csv")
    score_table.to_csv(TABLE_DIR.parent.parent / "data" / "benchmark" / "detector_scores.csv",
                       index=False)

    print("\nTEST metrics")
    print(met[met.split == "test"].drop(columns="split").to_string(index=False))

    # Figure: recall by fault type (test) for the hybrid detector and each model
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, col in zip(axes, SENSORS):
        piv = typ[typ.sensor == col].pivot(index="model", columns="fault_type",
                                           values="row_recall").loc[ALL_MODELS, FAULT_TYPES]
        im = ax.imshow(piv.to_numpy(), vmin=0, vmax=1, cmap="Blues")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.iat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v > 0.6 else "black", fontsize=9)
        ax.set_xticks(range(len(FAULT_TYPES)), FAULT_TYPES, rotation=30)
        ax.set_yticks(range(len(ALL_MODELS)), ALL_MODELS)
        ax.set_title(col)
    fig.suptitle("Share of faulty hours detected, by fault type (test 2019-20)")
    fig.colorbar(im, ax=axes, fraction=0.02)
    fig.savefig(FIG_DIR / "m02_recall_by_fault_type.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure: example timelines (test) with true faults and hybrid flags
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    win = (df["timestamp"] >= "2019-06-01") & (df["timestamp"] < "2019-08-01")
    colors = dict(zip(FAULT_TYPES, plt.cm.tab10.colors))
    for ax, col in zip(axes, SENSORS):
        sh = SHORT[col]
        d = df[win]
        ax.plot(d["timestamp"], d[col], color="0.4", lw=0.7, label="observed")
        for ft in FAULT_TYPES:
            mk = d[f"fault_{sh}"] == ft
            if mk.any():
                ax.scatter(d.loc[mk, "timestamp"], d.loc[mk, col].fillna(d[col].min()),
                           s=8, color=colors[ft], label=f"true {ft}")
        fl = score_table.loc[win, f"{sh}_hybrid_flag"] == 1
        top = d[col].max() + 0.08 * (d[col].max() - d[col].min())
        ax.scatter(d.loc[fl, "timestamp"], np.full(fl.sum(), top),
                   marker="|", color="red", s=40, label="flagged by detector")
        ax.set_ylabel(f"{col} ({UNITS[col]})")
        ax.legend(fontsize=7, ncol=4, loc="lower left")
    axes[0].set_title("Test period sample (Jun-Jul 2019): injected faults vs hybrid detector flags")
    fig.savefig(FIG_DIR / "m03_detection_timeline_example.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
