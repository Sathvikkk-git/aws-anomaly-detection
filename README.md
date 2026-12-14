# ML-Based Anomaly Detection and Probable Fault Diagnosis for Automatic Weather Station (AWS) Data

## Project
A machine-learning project. It builds a quality-control pipeline for
hourly weather-station data that (1) detects anomalous sensor readings and (2) names the
probable fault type (spike, stuck sensor, drift, offset, noise, dropout) with a confidence.

**Status:** complete — data preparation, EDA, 9 detectors (QC rules, classic ML, deep
learning, neighbour-station check), fault diagnosis with explanations, a daily **Sensor
Health Index**, a **live app** and an offline dashboard. Results:
`documentation/MODELING_RESULTS.md`.

**Demo:** `python server/api.py`, then open http://localhost:8000 — a web app (hand-written
HTML, CSS and JavaScript on a FastAPI backend) with a live view that replays the station hour
by hour with the models running, and a "break a sensor" page where you inject any fault and
watch the system find, diagnose and explain it.

---

## Data — read this first
- **What it is:** Open-Meteo historical weather API data (`archive-api.open-meteo.com`):
  **modelled** hourly weather for the Mahabaleshwar coordinates (17.923° N, 73.658° E),
  2012-06-02 to 2020-06-07, downloaded by `scripts/fetch_raw_dataset.py`.
- **What it is not:** the HACPL Mahabaleshwar AWS sensor record from IITM (metadata on
  [INCOIS ESSDP, file id eb5d3a96-f237-4953-98fc-6df72198815f](https://incois.gov.in/essdp/ViewMetadata?fileid=eb5d3a96-f237-4953-98fc-6df72198815f)).
  That dataset (60-second readings, distributed by IITM) has not been obtained; its station
  coordinates and period were used to define the download. Switching to it later would need
  a new loading step.
- **Neighbour stations:** the same Open-Meteo variables for 6 locations 15–59 km away
  (Panchgani, Wai, Satara, Mahad, Poladpur, Koyna), downloaded by
  `scripts/fetch_neighbours.py` into `data/neighbours/`.
- **Faults are synthetic:** modelled data has no sensor faults, so every fault in this project
  is added by code with a known position and type:
  - `fetch_raw_dataset.py` adds random gaps, 1 stuck run, 3 out-of-range spikes and 5
    duplicate rows (used to exercise the cleaning pipeline);
  - `build_benchmark.py` adds 807 labelled fault events of 6 types (used to train and
    evaluate the detectors and the diagnosis model), plus 4 extra fault draws of 2018 for
    choosing thresholds.

---

## Dataset Characteristics (verified against the files)

| Characteristic | Value |
| :--- | :--- |
| Raw rows × columns | 70,277 × 7 (`timestamp`, `temperature`, `relative_humidity`, `atmospheric_pressure`, `wind_speed`, `wind_direction`, `rainfall`) |
| Cleaned rows × columns | 70,272 × 28 (7 original + 21 engineered) |
| Date range | 2012-06-02 00:00 to 2020-06-07 23:00, local time (Asia/Kolkata) |
| Sampling | Hourly, exactly 1 h apart, no missing timestamps (the API delivers hourly values; there is no aggregation step) |
| Missing values (raw) | 2,599 — temperature 843, RH 1,054, pressure 702; longest gap 3 h |
| Missing values (cleaned) | 0 |
| Duplicate rows | 5 (removed) |
| Out-of-range values | 3 (99.9 °C, 150 % RH, 200 hPa) → set to missing, then interpolated |
| Stuck temperature runs (≥ 6 equal values) | 15 runs / 81 rows, incl. 1 injected; kept as they are in the cleaned file |
| Rainfall | hourly amounts; 2013–2019 average ≈ 3,060 mm/year, 92 % in June–September |

---

## Pipeline

### Stage 1 — data preparation and EDA
1. **Audit** (`audit_raw_dataset.py`) → `documentation/DATASET_AUDIT.md`, tables in `outputs/tables/`.
2. **Cleaning** (`preprocess_aws_data.py`): remove duplicates; sort by time; set values outside
   0–50 °C, 0–100 % RH, 800–950 hPa to missing; linear interpolation of gaps up to 3 h
   (2,602 values filled = 2,599 missing + 3 out of range).
3. **Feature engineering** (21 columns):
   - time: `hour`, `day_of_week`, `month`, `day`, `year`, `season`, `is_monsoon`
   - cyclical: `hour_sin`, `hour_cos`, `month_sin`, `month_cos`
   - 1-hour change: `temp_diff_1h`, `rh_diff_1h`, `press_diff_1h`
   - rolling: `temp_roll_mean_6h`, `temp_roll_std_6h`, `rh_roll_mean_6h`, `press_roll_mean_6h`,
     `temp_roll_mean_24h`, `rh_roll_mean_24h`, `press_roll_mean_24h`
4. **Outputs:** `data/cleaned/final_cleaned_dataset.csv` (physical units) and
   `model_ready_dataset.csv` (16 numeric columns standardised).
   Note: the scaler in that file is fitted on all years and `season` is left as text, so
   **the modelling stage does not use `model_ready_dataset.csv`**; it builds its own features
   with statistics fitted on the training years only.
5. **EDA figures** (`eda_and_visualization.py`) → `outputs/figures/` (15 figures).

### Stage 2 — anomaly detection and fault diagnosis
1. **Benchmark** (`build_benchmark.py`): clean base series (old injected faults removed),
   then labelled faults added to 2018 (validation) and 2019–2020 (test); the 2012–2017
   training years stay clean.
2. **Detectors** (`train_detectors.py`), one set per sensor: QC rules, Isolation Forest,
   MLP autoencoder, cross-sensor regression, **LSTM autoencoder** and **Transformer**
   (PyTorch, `train_deep.py`, run via ONNX), **neighbour-station check** (`spatial.py`),
   ensemble; final = **hybrid** (rules + the ML detector that works best with them on 2018)
   → rules + neighbour check for all three sensors.
3. **Diagnosis** (`train_diagnosis.py`): gradient-boosting classifier naming the fault type;
   **explanations** with SHAP (`engine.py`).
4. **Sensor Health Index** (`sensor_health.py`): daily 0–100 score per sensor =
   100 × (1 − average of severity × confidence over flagged hours); Healthy ≥ 90, Watch 70–90,
   Faulty < 70; checked against the true injected labels.
5. **Fault correction** (`correction.py`): a flagged reading is replaced by the best estimate
   (neighbour stations, the other sensors, a straight line, or left alone), chosen per
   sensor and stretch length on 2018. On the test period the error on faulty hours falls by
   71 % (T), 47 % (RH) and 83 % (P).
6. **24 h forecasting** (`forecast.py`): one gradient-boosting model per sensor, using only
   past readings. Beats "same as now" at every horizon and "same hour yesterday" in the
   first hours (T 1 h: 0.53 °C vs 0.89); fed repaired instead of raw readings, forecasts
   from a broken sensor recover most of the lost accuracy.
7. **Web app**: `server/api.py` (FastAPI, 8 JSON endpoints wrapping `engine.py`) and
   `web/` (HTML, CSS, plain JavaScript, hand-written SVG charts): live replay (with repaired
   values), forecast, break a sensor, incidents, results, neighbour map. `scripts/app.py` is the earlier Streamlit
   version of the same app. **Dashboard** (`build_dashboard.py`): one offline HTML file.

### Headline results (test 2019-01 → 2020-06)

| Sensor | Final detector | F1 (first version) | Events caught | Diagnosis correct per detected event |
|---|---|---|---|---|
| Temperature | rules + neighbour check | **0.78** (0.51) | 94 % | 79 % |
| Relative humidity | rules + neighbour check | **0.64** (0.60) | 74 % | 98 % |
| Pressure | rules + neighbour check | **0.79** (0.52) | 96 % | 91 % |

Spikes, stuck sensors and dropouts are caught every time; with the neighbour check, offsets
are caught 67–100 % of the time (rules alone: 0–50 %). A jitter check on the neighbour residual now catches
75 % of noise events for temperature and pressure (humidity 12 %). The
health index follows the true fault level (Spearman r 0.76 / 0.67 / 0.85) and catches
64–85 % of the truly unhealthy days. Repeating the whole protocol on two new random fault sets gives F1 0.71–0.78 (T), 0.61–0.67
(RH) and 0.79–0.80 (P), with the same final detector chosen every time.

**Finding:** 2019 was the wettest year in the record (5,183 mm vs ≤ 3,650 mm in training
years). The ML detectors, deep models most, mistook that monsoon for sensor faults; the
neighbour check did not, because the neighbours saw the same weather.

**Repair and forecast (test period):** average error on faulty hours before → after repair:
T 2.44 → 0.72 °C, RH 8.7 → 4.7 %, P 1.98 → 0.34 hPa. Forecast
error, 6 h ahead, from clean readings: T 0.94 °C, RH 6.4 %, P 0.56 hPa. Started while a
sensor is broken (6 h ahead): raw readings give T 1.54 / RH 8.1 / P 1.18; repaired readings
1.08 / 7.3 / 0.59; clean readings 1.02 / 6.8 / 0.53. For temperature and humidity beyond about 12 h the
forecast is only 1–6 % better than "same hour yesterday" (smooth modelled data).
Full tables, figures and limitations: `documentation/MODELING_RESULTS.md`.

---

## Folder Structure

```
data/original/        raw file (Open-Meteo values + injected artifacts) — not modified by the pipeline
data/cleaned/         final_cleaned_dataset.csv, model_ready_dataset.csv
data/neighbours/      6 neighbour locations (Open-Meteo)
data/benchmark/       base series, labelled fault benchmark, validation draws, detector scores,
                      diagnosis predictions, sensor_health_hourly.csv / sensor_health_daily.csv
models/               fitted detectors and diagnosis classifiers (.joblib), deep models (.onnx)
scripts/              all code (see Reproducibility)
notebooks/            4 notebooks (stage-1 scripts + modelling results)
server/               api.py — FastAPI backend for the web app
web/                  index.html, css/style.css, js/*.js — the web frontend
.streamlit/           theme for the Streamlit version
outputs/tables/       audit tables, before/after table, model_*.csv metrics
outputs/figures/      EDA figures (+ presentation/ copies); models/ = modelling figures
outputs/dashboard/    aws_dashboard.html (offline dashboard)
documentation/        DATASET_AUDIT.md, DECISION_LOG.md, MODELING_RESULTS.md
```

---

## Limitations
1. **Modelled, not measured, data.** Open-Meteo values are smoother than a real station record
   and contain no real sensor faults. Results show how well the methods find *injected*
   faults; they do not transfer directly to the real HACPL record.
2. **Synthetic faults are idealised** (clean ramps, fixed offsets); real faults are messier.
3. **Neighbours are modelled too**, from the same source and assumed fault-free; real
   neighbour stations are noisier and have their own faults, so the neighbour check would be
   weaker on real data.
4. **Humidity noise** is rarely caught (12 % of events; temperature and pressure noise 75 %).
5. **Stuck runs in the cleaned file are not flagged**, and no "was imputed" flag is kept for the
   2,602 filled values (the modelling stage works from the raw file instead).

---

## Reproducibility
```bash
pip install -r requirements.txt

# Stage 1 (optional — outputs already present)
python scripts/fetch_raw_dataset.py        # skips if the raw file exists; --force re-downloads
python scripts/audit_raw_dataset.py
python scripts/preprocess_aws_data.py
python scripts/eda_and_visualization.py

# Stage 2 — about 10 minutes: benchmark, detectors, diagnosis, health index, correction,
#   forecasting, dashboard
python scripts/fetch_neighbours.py         # once (needs internet); files already included
python scripts/run_modeling.py             # add --deep to re-train the deep models (PyTorch)
python scripts/robustness.py               # optional, ~25 min: 2 new fault seeds
python scripts/overfit_check.py            # optional: train vs validation vs test
python scripts/make_extra_figures.py       # optional: figures m06-m08 for the slides

# Web app (open http://localhost:8000)
python server/api.py
```
All paths are relative to the project folder. Re-downloading with `--force` can give slightly
different values if Open-Meteo updates its archive. SHA-256 of the current raw file:
`9997a0e8432837e66bdb792b207dc5e448337fd39dc6de413abdccd02c315594`.

## Data and credits

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), downloaded by the scripts in
`scripts/`. The sensor faults in this project are injected by code, so the results describe how well
the methods find known, synthetic faults, not how a real station behaves.
