"""Shared paths and settings for the modelling stage.

All paths are relative to the project root (the folder that contains
`scripts/`), so the pipeline runs on any machine.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_CSV = ROOT / "data" / "original" / "hacpl_mahabaleshwar_aws_raw.csv"
BENCH_DIR = ROOT / "data" / "benchmark"
BASE_CSV = BENCH_DIR / "base_series.csv"
BENCH_CSV = BENCH_DIR / "benchmark_series.csv"          # train clean, val/test faulted
DIAG_TRAIN_CSV = BENCH_DIR / "diagnosis_train_series.csv"  # train period, faulted (other seed)
EVENTS_CSV = BENCH_DIR / "fault_events.csv"
VAL_DRAWS_CSV = BENCH_DIR / "validation_draws.csv"         # extra fault draws of 2018

MODEL_DIR = ROOT / "models"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR = ROOT / "outputs" / "figures" / "models"

for _d in (BENCH_DIR, MODEL_DIR, TABLE_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Sensors that get faults and detectors
SENSORS = ["temperature", "relative_humidity", "atmospheric_pressure"]
AUX = ["wind_speed", "wind_direction", "rainfall"]
UNITS = {"temperature": "°C", "relative_humidity": "%", "atmospheric_pressure": "hPa"}
SHORT = {"temperature": "temp", "relative_humidity": "rh", "atmospheric_pressure": "press"}

# Physical validity bounds actually used (one source of truth)
BOUNDS = {
    "temperature": (0.0, 50.0),
    "relative_humidity": (0.0, 100.0),
    "atmospheric_pressure": (800.0, 950.0),
}

# Chronological split (no shuffling)
TRAIN_END = "2017-12-31 23:00:00"
VAL_START, VAL_END = "2018-01-01 00:00:00", "2018-12-31 23:00:00"
TEST_START = "2019-01-01 00:00:00"

FAULT_TYPES = ["spike", "stuck", "drift", "offset", "noise", "dropout"]
CLASSES = ["normal"] + FAULT_TYPES

# faults in validation/test; override with env var AWS_SEED_BENCH for robustness runs
SEED_BENCH = int(os.environ.get("AWS_SEED_BENCH", 2024))
SEED_DIAG = 7          # faults in the training copy used by the diagnosis classifier
SEED_MODEL = 42


def split_of(ts):
    """Return 'train' / 'val' / 'test' for a pandas Series of timestamps."""
    import numpy as np
    return np.where(ts <= TRAIN_END, "train",
                    np.where(ts <= VAL_END, "val", "test"))
