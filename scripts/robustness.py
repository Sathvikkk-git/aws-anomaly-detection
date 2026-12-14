"""Robustness check: repeat the whole protocol on new, never-seen fault draws.

    python scripts/robustness.py            # seeds 11 and 99 (about 6 min each)

For each seed the project is copied to a temporary folder, the pipeline runs
there with AWS_SEED_BENCH=<seed> (new fault positions/types/sizes in 2018-2020),
and the test results are collected. Seed 2024 (the main run) is read from
outputs/tables. Your project folder is not modified except for the result table
outputs/tables/model_robustness_fault_seeds.csv.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEEDS = [11, 99]
KEEP = ["scripts", "data/original", "data/neighbours", "models"]


def collect(root, seed):
    t = root / "outputs" / "tables"
    det = pd.read_csv(t / "model_detection_metrics.csv")
    det = det[(det.split == "test") & (det.model.isin(["rules", "hybrid"]))]
    diag = pd.read_csv(t / "model_diagnosis_metrics.csv").set_index("sensor")
    choice = pd.read_csv(t / "model_final_detector_choice.csv").set_index("sensor")
    shi = pd.read_csv(t / "model_health_index_eval.csv").set_index("sensor")
    rows = []
    for _, r in det.iterrows():
        rows.append(dict(seed=seed, sensor=r.sensor, model=r.model,
                         partner=choice.loc[r.sensor, "hybrid_ml_model"] if r.model == "hybrid"
                         else "", precision=r.precision, recall=r.recall, f1=r.f1,
                         false_alarms_per_1000h=r.false_alarms_per_1000h,
                         event_recall=r.event_recall,
                         event_diagnosis_acc=diag.loc[r.sensor, "C_event_accuracy"]
                         if r.model == "hybrid" else None,
                         shi_spearman=shi.loc[r.sensor, "spearman_r"] if r.model == "hybrid"
                         else None))
    return rows


def main():
    rows = collect(ROOT, 2024)
    for seed in SEEDS:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for k in KEEP:
                if (ROOT / k).exists():
                    shutil.copytree(ROOT / k, tmp / k)
            env = dict(os.environ, AWS_SEED_BENCH=str(seed))
            print(f"--- seed {seed}: running pipeline in a temporary copy ...", flush=True)
            subprocess.run([sys.executable, str(tmp / "scripts" / "run_modeling.py"), "--detection-only"],
                           cwd=tmp / "scripts", env=env, check=True,
                           stdout=subprocess.DEVNULL)
            rows += collect(tmp, seed)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(ROOT / "outputs" / "tables" / "model_robustness_fault_seeds.csv", index=False)
    h = out[out.model == "hybrid"]
    print(h.pivot(index="seed", columns="sensor", values="f1").to_string())
    print(h.groupby("sensor")[["f1", "false_alarms_per_1000h", "event_recall",
                               "event_diagnosis_acc"]].agg(["min", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
