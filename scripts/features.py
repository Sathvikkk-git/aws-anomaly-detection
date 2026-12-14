"""Per-sensor feature engineering for fault detection and diagnosis.

Every statistic that is learned from data (climatology) is fitted on the
training period only and passed in, so validation/test rows never leak
into the features.

Windows are centred (they use hours before and after t). This is offline
quality control of archived data, where the whole series is available.
"""
import numpy as np
import pandas as pd

from common import SENSORS


def fill_missing(s):
    """Linear fill used only for computing features; the gap is kept as a flag."""
    return s.interpolate(method="linear", limit_direction="both")


def constant_run_length(x):
    """Length of the run of identical consecutive values that contains each point."""
    grp = (x != x.shift()).cumsum()
    return x.groupby(grp).transform("size").astype(float)


def missing_run_length(miss):
    grp = (miss != miss.shift()).cumsum()
    return miss.groupby(grp).transform("size").where(miss, 0).astype(float)


def fit_climatology(train_df):
    """Mean and std of each sensor by (month, hour), from training rows only."""
    t = train_df.copy()
    t["month"] = t["timestamp"].dt.month
    t["hour"] = t["timestamp"].dt.hour
    clim = {}
    for col in SENSORS:
        g = t.groupby(["month", "hour"])[col]
        clim[col] = pd.DataFrame({"mean": g.mean(), "std": g.std()})
    return clim


def save_climatology(clim, path):
    """Save as plain numpy arrays so the file loads with any pandas version."""
    import joblib
    plain = {}
    for col, d in clim.items():
        idx = d.index
        plain[col] = {"month": idx.get_level_values(0).to_numpy(dtype="int64"),
                      "hour": idx.get_level_values(1).to_numpy(dtype="int64"),
                      "mean": d["mean"].to_numpy(dtype="float64"),
                      "std": d["std"].to_numpy(dtype="float64")}
    joblib.dump(plain, path)


def load_climatology(path):
    import joblib
    plain = joblib.load(path)
    out = {}
    for col, d in plain.items():
        idx = pd.MultiIndex.from_arrays([d["month"], d["hour"]], names=["month", "hour"])
        out[col] = pd.DataFrame({"mean": d["mean"], "std": d["std"]}, index=idx)
    return out


def time_features(ts):
    h, m = ts.dt.hour, ts.dt.month
    return pd.DataFrame({
        "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
        "month_sin": np.sin(2 * np.pi * m / 12), "month_cos": np.cos(2 * np.pi * m / 12),
    }, index=ts.index)


LOCAL_FEATURES = ["value", "clim_anom", "clim_z", "diff_prev", "diff_next", "spike_dev",
                  "std_6h", "std_24h", "range_6h", "log_const_run", "shift_24_168"]
TIME_FEATURES = ["hour_sin", "hour_cos", "month_sin", "month_cos"]
DETECTOR_FEATURES = LOCAL_FEATURES + TIME_FEATURES


def sensor_features(df, col, clim):
    """Feature frame for one sensor. df needs `timestamp` and the sensor column."""
    raw = df[col]
    miss = raw.isna()
    x = fill_missing(raw)
    key = pd.MultiIndex.from_arrays([df["timestamp"].dt.month, df["timestamp"].dt.hour])
    c = clim[col].reindex(key)
    f = pd.DataFrame(index=df.index)
    f["value"] = x
    f["clim_anom"] = x - c["mean"].to_numpy()
    f["clim_z"] = f["clim_anom"] / c["std"].to_numpy()
    f["diff_prev"] = x.diff().fillna(0.0)
    f["diff_next"] = (x.shift(-1) - x).fillna(0.0)
    f["spike_dev"] = x - x.rolling(7, center=True, min_periods=1).median()
    f["std_6h"] = x.rolling(6, center=True, min_periods=2).std().fillna(0.0)
    f["std_24h"] = x.rolling(24, center=True, min_periods=2).std().fillna(0.0)
    f["range_6h"] = (x.rolling(6, center=True, min_periods=1).max()
                     - x.rolling(6, center=True, min_periods=1).min())
    f["log_const_run"] = np.log1p(constant_run_length(raw.fillna(-9999.0)).where(~miss, 0))
    f["shift_24_168"] = (x.rolling(24, center=True, min_periods=1).mean()
                         - x.rolling(168, center=True, min_periods=1).mean())
    f = f.join(time_features(df["timestamp"]))
    f["is_missing"] = miss.astype(int)
    f["missing_run"] = missing_run_length(miss)
    return f


def regression_inputs(df, target):
    """Inputs for predicting one sensor from the *other* sensors + weather + time.

    The target's own values are excluded, so a fault on the target shows up
    as a residual instead of being copied into the prediction.
    """
    X = pd.DataFrame(index=df.index)
    for col in SENSORS:
        if col == target:
            continue
        v = fill_missing(df[col])
        X[col] = v
        X[f"{col}_mean24"] = v.rolling(24, center=True, min_periods=1).mean()
    wd = np.deg2rad(df["wind_direction"])
    X["wind_speed"] = df["wind_speed"]
    X["wind_u"] = df["wind_speed"] * np.sin(wd)
    X["wind_v"] = df["wind_speed"] * np.cos(wd)
    X["rainfall"] = df["rainfall"]
    X["rain_24h"] = df["rainfall"].rolling(24, center=True, min_periods=1).sum()
    X = X.join(time_features(df["timestamp"]))
    return X
