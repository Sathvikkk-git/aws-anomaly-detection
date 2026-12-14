"""Step M1: build a clean base series and a labelled fault benchmark.

Why: the data is Open-Meteo modelled hourly weather for the Mahabaleshwar
coordinates (see fetch_raw_dataset.py). It contains no real sensor faults,
so faults are injected here with known positions and types. That gives
ground-truth labels for training and evaluating the detectors.

1. Base series: raw file minus the 5 appended duplicates, with every value
   that fetch_raw_dataset.py corrupted (random NaNs, 3 spikes, 1 stuck run)
   set to NaN and linearly interpolated. Those rows are marked
   `base_reconstructed = 1`.
2. Benchmark series: train period (to 2017) left clean; faults injected into
   2018 (validation) and 2019-2020 (test).
3. Diagnosis training series: the train period with faults injected using a
   different seed, for the supervised fault-type classifier only.

4. Validation draws: 4 more independent fault draws of 2018 (for choosing
   thresholds and the final detector on more than ~34 events per sensor).

Outputs (data/benchmark/): base_series.csv, benchmark_series.csv,
diagnosis_train_series.csv, fault_events.csv, validation_draws.csv
"""
import numpy as np
import pandas as pd

from common import (RAW_CSV, BASE_CSV, BENCH_CSV, DIAG_TRAIN_CSV, EVENTS_CSV, VAL_DRAWS_CSV,
                    SENSORS, SHORT, SEED_BENCH, SEED_DIAG, split_of)

# Fault rows written by fetch_raw_dataset.py (lines 54-61)
OLD_STUCK = (15000, 15005, "temperature")
OLD_SPIKES = [(25000, "temperature"), (38000, "relative_humidity"),
              (42000, "atmospheric_pressure")]
N_ORIGINAL = 70272  # rows before the 5 duplicates were appended

# Fault parameters per sensor: magnitude ranges in physical units
PARAMS = {
    "temperature":          dict(spike=(6, 15),  drift=(2, 5),  offset=(1.5, 4), noise=1.5),
    "relative_humidity":    dict(spike=(20, 45), drift=(8, 20), offset=(8, 15),  noise=6.0),
    "atmospheric_pressure": dict(spike=(5, 15),  drift=(2, 6),  offset=(2, 5),   noise=1.2),
}
DURATION = {  # hours (inclusive range)
    "spike": (1, 1), "stuck": (6, 48), "drift": (48, 168),
    "offset": (12, 96), "noise": (6, 48), "dropout": (1, 24),
}
# Events per sensor per fault type, per segment
COUNTS = {
    "val":   dict(spike=12, stuck=5, drift=3, offset=4, noise=5, dropout=5),
    "test":  dict(spike=18, stuck=8, drift=5, offset=6, noise=8, dropout=8),
    "train": dict(spike=60, stuck=28, drift=16, offset=22, noise=28, dropout=28),
}
GAP = 24  # minimum clean hours between two events on the same sensor
# Extra independent fault draws of the validation year. Thresholds and the final
# detector are chosen on all validation draws pooled, because one draw (~34 events
# per sensor) is too few to pick between detectors reliably.
VAL_DRAWS = 4
VAL_CONTEXT_START = "2017-12-01"   # clean history before 2018 so windows have context


def build_base():
    raw = pd.read_csv(RAW_CSV)
    base = raw.iloc[:N_ORIGINAL].copy()
    dup_tail = raw.iloc[N_ORIGINAL:]
    # sanity: the tail is exactly the 5 duplicates
    assert len(dup_tail) == 5 and raw.duplicated().sum() == 5

    base["timestamp"] = pd.to_datetime(base["timestamp"])
    recon = base[SENSORS].isna().any(axis=1).to_numpy().copy()

    s, e, col = OLD_STUCK
    base.loc[s:e, col] = np.nan
    recon[s:e + 1] = True
    for idx, col in OLD_SPIKES:
        base.loc[idx, col] = np.nan
        recon[idx] = True

    for col in SENSORS:
        base[col] = base[col].interpolate(method="linear", limit_direction="both")
    base["base_reconstructed"] = recon.astype(int)
    assert base[SENSORS].isna().sum().sum() == 0
    assert base["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
    return base.reset_index(drop=True)


def _place_events(rng, n_rows, plan):
    """Pick non-overlapping (type, start, length) windows inside [0, n_rows)."""
    taken = np.zeros(n_rows, dtype=bool)
    events = []
    # place long faults first so they fit
    order = sorted(plan.items(), key=lambda kv: -DURATION[kv[0]][1])
    for ftype, n in order:
        lo, hi = DURATION[ftype]
        for _ in range(n):
            for _attempt in range(1000):
                length = int(rng.integers(lo, hi + 1))
                start = int(rng.integers(GAP, n_rows - length - GAP))
                a, b = start - GAP, start + length + GAP
                if not taken[a:b].any():
                    taken[a:b] = True
                    events.append((ftype, start, length))
                    break
            else:
                raise RuntimeError(f"could not place {ftype}")
    return sorted(events, key=lambda t: t[1])


def inject(df, segment_mask, segment_name, rng, event_offset=0):
    """Inject faults into rows where segment_mask is True. Returns df, events."""
    df = df.copy()
    seg_idx = np.flatnonzero(segment_mask)
    events = []
    eid = event_offset
    for col in SENSORS:
        sh = SHORT[col]
        if f"fault_{sh}" not in df:
            df[f"fault_{sh}"] = "normal"
            df[f"event_{sh}"] = -1
        p = PARAMS[col]
        for ftype, start, length in _place_events(rng, len(seg_idx), COUNTS[segment_name]):
            rows = seg_idx[start:start + length]
            vals = df.loc[rows, col].to_numpy(dtype=float)
            sign = rng.choice([-1.0, 1.0])
            mag = np.nan
            if ftype == "spike":
                mag = sign * rng.uniform(*p["spike"])
                vals = vals + mag
            elif ftype == "stuck":
                mag = vals[0]
                vals = np.full(length, vals[0])
            elif ftype == "drift":
                mag = sign * rng.uniform(*p["drift"])
                vals = vals + np.linspace(mag / length, mag, length)
            elif ftype == "offset":
                mag = sign * rng.uniform(*p["offset"])
                vals = vals + mag
            elif ftype == "noise":
                mag = p["noise"]
                vals = vals + rng.normal(0, mag, length)
            elif ftype == "dropout":
                vals = np.full(length, np.nan)
            df.loc[rows, col] = np.round(vals, 2)
            df.loc[rows, f"fault_{sh}"] = ftype
            df.loc[rows, f"event_{sh}"] = eid
            events.append(dict(event_id=eid, segment=segment_name, sensor=col,
                               fault_type=ftype,
                               start=df.loc[rows[0], "timestamp"],
                               end=df.loc[rows[-1], "timestamp"],
                               n_hours=length, magnitude=round(float(mag), 3)
                               if not np.isnan(mag) else np.nan))
            eid += 1
    return df, events


def main():
    base = build_base()
    base["split"] = split_of(base["timestamp"])
    base.to_csv(BASE_CSV, index=False)
    print(f"Base series: {len(base):,} rows, "
          f"{base['base_reconstructed'].sum():,} reconstructed rows -> {BASE_CSV.name}")

    # Benchmark: clean train, faulted val + test
    rng = np.random.default_rng(SEED_BENCH)
    bench, ev_val = inject(base, (base["split"] == "val").to_numpy(), "val", rng, 0)
    bench, ev_test = inject(bench, (bench["split"] == "test").to_numpy(), "test", rng,
                            len(ev_val))
    bench.to_csv(BENCH_CSV, index=False)

    # Extra validation draws: 2017-12 (clean context) + 2018 with new faults each
    draws = []
    seg = base[base["timestamp"] >= VAL_CONTEXT_START]
    seg = seg[seg["split"] != "test"].reset_index(drop=True)
    for k in range(VAL_DRAWS):
        rng_v = np.random.default_rng(SEED_BENCH + 1000 + k)
        d, _ = inject(seg, (seg["split"] == "val").to_numpy(), "val", rng_v, 0)
        d["draw"] = k + 1
        draws.append(d)
    pd.concat(draws).to_csv(VAL_DRAWS_CSV, index=False)

    # Diagnosis training copy: train period only, other seed
    rng_d = np.random.default_rng(SEED_DIAG)
    train_base = base[base["split"] == "train"].reset_index(drop=True)
    diag, ev_train = inject(train_base, np.ones(len(train_base), bool), "train", rng_d,
                            len(ev_val) + len(ev_test))
    diag.to_csv(DIAG_TRAIN_CSV, index=False)

    events = pd.DataFrame(ev_val + ev_test + ev_train)
    events.to_csv(EVENTS_CSV, index=False)

    for name, d in [("benchmark (val+test)", bench[bench["split"] != "train"]),
                    ("diagnosis train", diag)]:
        frac = {SHORT[c]: round((d[f"fault_{SHORT[c]}"] != "normal").mean() * 100, 1)
                for c in SENSORS}
        print(f"{name}: {len(d):,} rows, % faulty rows per sensor: {frac}")
    print(events.groupby(["segment", "fault_type"]).size().unstack(0))


if __name__ == "__main__":
    main()
