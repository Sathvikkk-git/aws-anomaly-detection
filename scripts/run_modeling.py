"""Run the whole modelling stage in order (about 10 minutes on a laptop):
benchmark -> [deep models] -> detectors -> diagnosis -> sensor health index ->
fault correction -> 24 h forecasting -> offline dashboard.

    python scripts/run_modeling.py              # uses the saved deep models (ONNX)
    python scripts/run_modeling.py --deep       # also re-trains them (needs PyTorch,
                                                #   pip install -r requirements-deep.txt)

Needs only data/original/hacpl_mahabaleshwar_aws_raw.csv (plus data/neighbours/
for the neighbour-station check, if downloaded). It does not re-download or
modify the raw file. Then start the live app with:  python server/api.py
"""
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import build_benchmark
import deep_models


def step_deep():
    if "--deep" not in sys.argv and deep_models.available():
        print("using saved ONNX models in models/ (add --deep to re-train)")
        return
    try:
        import train_deep
    except ImportError:
        print("PyTorch not installed and no saved deep models: deep detectors skipped "
              "(pip install -r requirements-deep.txt to train them)")
        return
    train_deep.main()


def step(name):
    def run():
        mod = __import__(name)        # imported late so they see the new deep models
        mod.main()
    return run


if __name__ == "__main__":
    # the app rebuilds this cache from the (possibly new) benchmark on first use
    (deep_models.MODEL_DIR / "feature_reference.joblib").unlink(missing_ok=True)
    steps = [("M1 build benchmark", build_benchmark.main),
             ("M2a deep-learning detectors", step_deep),
             ("M2 train detectors", step("train_detectors")),
             ("M3 train diagnosis", step("train_diagnosis")),
             ("M4 sensor health index", step("sensor_health"))]
    if "--detection-only" not in sys.argv:      # robustness.py skips these (not part of detection)
        steps += [("M4b fault correction", step("correction")),
                  ("M4c 24 h forecasting", step("forecast"))]
    steps.append(("M5 build dashboard", step("build_dashboard")))
    for name, fn in steps:
        t0 = time.time()
        print(f"\n===== {name} =====")
        fn()
        print(f"({time.time() - t0:.0f} s)")
    print("\nDone. Results: outputs/tables/model_*.csv, outputs/figures/models/, models/,"
          " dashboard: outputs/dashboard/aws_dashboard.html\n"
          "Live app: python server/api.py")
