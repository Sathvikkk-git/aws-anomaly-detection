"""Step M3: probable fault diagnosis (which fault type, with a confidence).

One gradient-boosting classifier per sensor, classes:
normal, spike, stuck, drift, offset, noise, dropout.

Trained on `diagnosis_train_series.csv` (training years with faults injected
using a different random seed from the test faults). Climatology comes from
the clean training period. Nothing from 2018-2020 is used for fitting.

Evaluated on the test period (2019-01 .. 2020-06) in three ways:
  A. type accuracy on truly faulty hours (diagnosis given a known fault)
  B. end to end: hours flagged by the final detector -> predicted fault type
     (the most likely non-normal class); a false alarm counts as wrong
  C. per event: majority vote of predicted type over the event's flagged hours
  D. (reference only) the classifier used directly as a supervised detector.
     Optimistic, because train and test faults come from the same generator.
"""
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from common import (BENCH_CSV, DIAG_TRAIN_CSV, BENCH_DIR, MODEL_DIR, TABLE_DIR, FIG_DIR,
                    SENSORS, SHORT, FAULT_TYPES, CLASSES, SEED_MODEL)
from features import load_climatology, sensor_features, fill_missing, LOCAL_FEATURES, TIME_FEATURES

EXTRA = ["dev_336h", "std_72h", "clim_anom_72h", "abs_diff_mean_6h", "is_missing",
         "missing_run"]
DIAG_FEATURES = LOCAL_FEATURES + TIME_FEATURES + EXTRA


def diagnosis_features(df, col, clim):
    f = sensor_features(df, col, clim)
    x = fill_missing(df[col])
    f["dev_336h"] = x - x.rolling(336, center=True, min_periods=1).mean()
    f["std_72h"] = x.rolling(72, center=True, min_periods=2).std().fillna(0.0)
    f["clim_anom_72h"] = f["clim_anom"].rolling(72, center=True, min_periods=1).mean()
    f["abs_diff_mean_6h"] = f["diff_prev"].abs().rolling(6, center=True, min_periods=1).mean()
    return f[DIAG_FEATURES]


def fault_type_prediction(proba, classes):
    """Most likely non-normal class and its renormalised probability."""
    fault_cols = [i for i, c in enumerate(classes) if c != "normal"]
    p = proba[:, fault_cols]
    p = p / p.sum(axis=1, keepdims=True)
    best = p.argmax(axis=1)
    return np.array(classes)[fault_cols][best], p[np.arange(len(p)), best]


def main():
    clim = load_climatology(MODEL_DIR / "climatology.joblib")
    diag = pd.read_csv(DIAG_TRAIN_CSV, parse_dates=["timestamp"])
    bench = pd.read_csv(BENCH_CSV, parse_dates=["timestamp"])
    scores = pd.read_csv(BENCH_DIR / "detector_scores.csv", parse_dates=["timestamp"])
    te = (bench["split"] == "test").to_numpy()

    metric_rows, pred_frames = [], []
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))

    for j, col in enumerate(SENSORS):
        sh = SHORT[col]
        print(f"--- {col}")
        Xtr = diagnosis_features(diag, col, clim)
        ytr = diag[f"fault_{sh}"]
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                             class_weight="balanced",
                                             random_state=SEED_MODEL)
        clf.fit(Xtr, ytr)
        joblib.dump(clf, MODEL_DIR / f"diagnosis_{sh}.joblib")

        Xte = diagnosis_features(bench, col, clim)[te]
        yte = bench.loc[te, f"fault_{sh}"].to_numpy()
        eid = bench.loc[te, f"event_{sh}"].to_numpy()
        proba = clf.predict_proba(Xte)
        classes = list(clf.classes_)
        ftype, conf = fault_type_prediction(proba, classes)

        # A. diagnosis on truly faulty hours
        faulty = yte != "normal"
        accA = (ftype[faulty] == yte[faulty]).mean()
        f1A = f1_score(yte[faulty], ftype[faulty], average="macro", labels=FAULT_TYPES)
        rep = classification_report(yte[faulty], ftype[faulty], labels=FAULT_TYPES,
                                    output_dict=True, zero_division=0)

        # B. end to end on detector flags
        flagged = scores.loc[te, f"{sh}_hybrid_flag"].to_numpy() == 1
        accB = (ftype[flagged] == yte[flagged]).mean()
        accB_true = (ftype[flagged & faulty] == yte[flagged & faulty]).mean()

        # C. per event (events with >= 1 flagged hour)
        ev = pd.DataFrame({"eid": eid, "true": yte, "pred": ftype, "flag": flagged})
        ev = ev[(ev.eid >= 0) & ev.flag]
        vote = ev.groupby("eid").agg(true=("true", "first"),
                                     pred=("pred", lambda s: s.value_counts().index[0]))
        accC = (vote.true == vote.pred).mean()

        # D. the classifier used as a supervised detector (normal vs any fault).
        #    Optimistic: trained on faults from the same generator as the test faults.
        pred_any = np.array(classes)[proba.argmax(axis=1)] != "normal"
        pD, rD, fD, _ = precision_recall_fscore_support(faulty, pred_any, average="binary",
                                                        zero_division=0)
        faD = 1000 * (pred_any & ~faulty).sum() / (~faulty).sum()

        metric_rows.append(dict(
            sensor=col,
            A_faulty_hours=int(faulty.sum()), A_accuracy=accA, A_macro_f1=f1A,
            B_flagged_hours=int(flagged.sum()), B_accuracy_all_flags=accB,
            B_accuracy_true_faults=accB_true,
            C_events_flagged=len(vote), C_event_accuracy=accC,
            D_supervised_det_precision=pD, D_supervised_det_recall=rD,
            D_supervised_det_f1=fD, D_supervised_false_alarms_per_1000h=faD,
            **{f"recall_{ft}": rep[ft]["recall"] for ft in FAULT_TYPES}))
        print(f"  A acc {accA:.3f} macroF1 {f1A:.3f} | B acc {accB:.3f} "
              f"(true faults {accB_true:.3f}) | C event acc {accC:.3f} ({len(vote)} events)")

        # confusion matrices
        for row, (mask, title) in enumerate([(faulty, "A: truly faulty hours"),
                                             (flagged, "B: hours flagged by detector")]):
            labels = FAULT_TYPES if row == 0 else CLASSES
            cm = confusion_matrix(yte[mask], ftype[mask], labels=labels)
            cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax = axes[row, j]
            ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
            for a in range(cm.shape[0]):
                for b in range(cm.shape[1]):
                    if cm[a, b]:
                        ax.text(b, a, cm[a, b], ha="center", va="center", fontsize=8,
                                color="white" if cmn[a, b] > 0.6 else "black")
            ax.set_xticks(range(len(labels)), labels, rotation=35)
            ax.set_yticks(range(len(labels)), labels)
            ax.set_xlabel("predicted fault type")
            ax.set_ylabel("true label")
            ax.set_title(f"{col}\n{title}", fontsize=10)

        pred_frames.append(pd.DataFrame({
            "timestamp": bench.loc[te, "timestamp"].to_numpy()[flagged],
            "sensor": col,
            "observed_value": bench.loc[te, col].to_numpy()[flagged],
            "true_label": yte[flagged],
            "predicted_fault": ftype[flagged],
            "confidence": np.round(conf[flagged], 3),
        }))

    fig.suptitle("Fault diagnosis confusion matrices, test 2019-20 (counts; colour = row share)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "m04_diagnosis_confusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    met = pd.DataFrame(metric_rows).round(4)
    met.to_csv(TABLE_DIR / "model_diagnosis_metrics.csv", index=False)
    preds = pd.concat(pred_frames).sort_values(["timestamp", "sensor"])
    preds.to_csv(BENCH_DIR / "diagnosis_predictions_test.csv", index=False)
    print(met.T.to_string())


if __name__ == "__main__":
    main()
