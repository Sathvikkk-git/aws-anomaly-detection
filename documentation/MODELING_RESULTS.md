# Modelling Stage — Anomaly Detection and Probable Fault Diagnosis

Run everything with `python scripts/run_modeling.py` (about 3–6 min). It needs
`data/original/hacpl_mahabaleshwar_aws_raw.csv` and the neighbour files in `data/neighbours/`,
and does not modify them. Live app: `streamlit run scripts/app.py`.

## 1. Data used (read this first)

- The base weather series is **Open-Meteo modelled hourly weather** for the Mahabaleshwar
  coordinates (17.923 N, 73.658 E), 2012-06-02 to 2020-06-07, downloaded by
  `scripts/fetch_raw_dataset.py`. It is **not** the HACPL station's own sensor record
  (that dataset is listed on INCOIS ESSDP and distributed by IITM; it has not been obtained).
- **Neighbour stations:** the same Open-Meteo variables for 6 locations 15–59 km away
  (Panchgani, Wai, Satara, Mahad, Poladpur, Koyna), downloaded by
  `scripts/fetch_neighbours.py` (70,272 hours each, no missing values). Correlation with the
  station: temperature 0.93–0.97, humidity 0.91–0.97, pressure 0.76–0.99 (pressure differs by
  11–143 hPa because of altitude; the model learns that).
- It contains no real sensor faults. All faults used here are **injected by code** with
  known type, position and size, which gives ground-truth labels. No faults are injected into
  the neighbours (assumed fault-free).
- The old hand-placed faults from `fetch_raw_dataset.py` (random NaNs, 3 spikes, 1 stuck run,
  5 duplicates) are removed first: those values are re-interpolated
  (`base_reconstructed = 1`, 2,581 rows), giving a clean base series.

## 2. Fault benchmark (`scripts/build_benchmark.py`)

| Fault type | What is done to the value | Duration | Size (T / RH / P) |
|---|---|---|---|
| spike | one value jumps | 1 h | ±6–15 °C / ±20–45 % / ±5–15 hPa |
| stuck | value frozen at its first reading | 6–48 h | – |
| drift | linear ramp away from truth | 48–168 h | up to ±2–5 °C / ±8–20 % / ±2–6 hPa |
| offset | constant bias | 12–96 h | ±1.5–4 °C / ±8–15 % / ±2–5 hPa |
| noise | extra Gaussian noise | 6–48 h | sd 1.5 °C / 6 % / 1.2 hPa |
| dropout | values missing | 1–24 h | – |

Faults are placed independently per sensor, never overlapping on the same sensor (≥24 h apart).
About 10 % of hours per sensor are faulty.

| Segment | Period | Faults | Used for |
|---|---|---|---|
| train | 2012-06 → 2017-12 | none (clean) | fitting all detectors |
| validation | 2018 | 102 events + 4 extra independent draws (`validation_draws.csv`) | choosing thresholds and the final detector (5 draws pooled) |
| test | 2019-01 → 2020-06 | 159 events | reporting |
| diagnosis train | 2012-06 → 2017-12, separate copy | 546 events (different seed) | fitting the fault-type classifier |

## 3. Methods

**Features** (`scripts/features.py`, one set per sensor): value; anomaly vs month-hour
climatology (fitted on train only); differences to previous/next hour; deviation from 7-h
median; 6 h / 24 h rolling std; 6 h range; length of constant run; 24 h vs 168 h mean shift;
hour/month sin-cos. Windows are centred (offline QC of archived data).

**Detectors** (`scripts/train_detectors.py`):

| Detector | Idea |
|---|---|
| rules | WMO-style QC: range, missing, step, spike, persistence. Thresholds = largest value in the clean training years. RH runs at ≥99 % (fog saturation) are exempt from persistence. |
| iforest | Isolation Forest on the features (300 trees) |
| autoenc | MLP autoencoder (32-8-32); score = reconstruction error |
| xreg | Gradient boosting predicts the sensor from the *other* sensors, wind, rain and time; score = largest standardised residual over 1 h, 24 h, 72 h means (out-of-fold spread). |
| lstm_ae | LSTM autoencoder (PyTorch → ONNX) over 48 h of the sensor's own signal (climatology z-score, 1 h change, hour); 13,897 parameters; score = reconstruction error |
| transformer | Transformer encoder (2 layers, 4 heads, d = 32; 19,777 parameters) over 72 h of the other sensors, wind, rain and time, predicting the reading; score like xreg |
| spatial | **Neighbour-station check** (`spatial.py`): gradient boosting predicts the sensor from the same variable at the 6 neighbours, their 24 h means and time; score like xreg. Out-of-fold R² on the training years: 0.98 (T), 0.975 (RH), 0.991 (P). |
| ensemble | mean of all ML scores as training-percentiles |
| **hybrid (final)** | rules OR the ML detector that gives the best pooled-validation F1 when combined with the rules (rules-only allowed) |

ML scores pass a 5-h rolling-median persistence filter. Thresholds: max validation F1 with
≤2 % false alarms on normal hours of the 5 pooled 2018 draws. ML detectors also flag missing
values. Deep models are trained on 2012-06 → 2016-12 with 2017 held out for early stopping and
residual spread (`train_deep.py`; `model_deep_training.csv`: 2017 R² LSTM 0.77 / 0.82 / 0.89,
Transformer 0.90 / 0.87 / 0.76 for T / RH / P).

**Diagnosis** (`scripts/train_diagnosis.py`): gradient-boosting classifier per sensor
(classes normal + 6 fault types, balanced class weights), features above plus 72 h / 336 h
context. Output for each flagged hour: most likely fault type and its probability (confidence).

**Explanations** (`scripts/engine.py`): QC rule that fired vs the largest value in the clean
years; the partner model's expected value; SHAP contributions of the inputs to the
cross-sensor estimate; SHAP evidence for the chosen fault type, each with how unusual it is
compared with normal hours.

## 4. Results (test 2019-01 → 2020-06, fault seed 2024)

**Final detector: rules + neighbour-station check for all three sensors** (pooled 2018 F1:
0.74 / 0.65 / 0.82; next best partner: Transformer 0.54 (T), LSTM AE 0.47 (RH), Transformer
0.61 (P); `model_hybrid_selection_val.csv`).

Hour-level detection (a faulty hour is a positive):

| Sensor | Detector | Precision | Recall | F1 | False alarms / 1000 normal h | Events caught (≥20 % of hours flagged) |
|---|---|---|---|---|---|---|
| Temperature | rules | 0.95 | 0.27 | 0.42 | 1.9 | 64 % |
| Temperature | neighbour check alone | 0.77 | 0.72 | 0.74 | 30.9 | 59 % |
| Temperature | **hybrid** | 0.77 | 0.78 | **0.78** | 32.5 | 94 % |
| Rel. humidity | rules | 0.97 | 0.43 | 0.60 | 1.4 | 66 % |
| Rel. humidity | neighbour check alone | 0.65 | 0.39 | 0.49 | 24.4 | 40 % |
| Rel. humidity | **hybrid** | 0.73 | 0.58 | **0.64** | 25.7 | 74 % |
| Pressure | rules | 0.92 | 0.25 | 0.39 | 2.3 | 64 % |
| Pressure | neighbour check alone | 0.77 | 0.73 | 0.75 | 22.1 | 57 % |
| Pressure | **hybrid** | 0.78 | 0.81 | **0.79** | 24.0 | 96 % |

Test F1 of every detector (all in `outputs/tables/model_detection_metrics.csv`):

| Detector | Temperature | Humidity | Pressure |
|---|---|---|---|
| rules | 0.42 | 0.60 | 0.39 |
| Isolation Forest | 0.45 | 0.23 | 0.31 |
| MLP autoencoder | 0.50 | 0.31 | 0.44 |
| cross-sensor regression (xreg) | 0.40 | 0.18 | 0.38 |
| LSTM autoencoder | 0.33 | 0.25 | 0.36 |
| Transformer | 0.43 | 0.22 | 0.33 |
| neighbour check | 0.74 | 0.49 | 0.75 |
| ensemble | 0.53 | 0.29 | 0.43 |
| **hybrid (final)** | **0.78** | **0.64** | **0.79** |
| *hybrid before the noise (jitter) check* | *0.71* | *0.64* | *0.72* |
| *first version (rules + xreg / rules / rules + xreg)* | *0.51* | *0.60* | *0.52* |

Share of events caught by the final detector, by fault type (test; rules alone in brackets):

| Fault | Temperature | Humidity | Pressure |
|---|---|---|---|
| spike | 100 % (100) | 83 % (83) | 100 % (100) |
| stuck | 100 % (100) | 100 % (100) | 100 % (100) |
| dropout | 100 % (100) | 100 % (100) | 100 % (100) |
| drift | 80 % (0) | 60 % (20) | 100 % (0) |
| offset | 100 % (0) | 67 % (50) | 100 % (0) |
| noise | 75 % (0) | 12 % (0) | 75 % (0) |

Diagnosis (`outputs/tables/model_diagnosis_metrics.csv`):

| Sensor | Correct type, truly faulty hours | Correct type, detected true-fault hours | Correct type per detected event (majority vote) |
|---|---|---|---|
| Temperature | 63 % | 64 % | 80 % (51 events) |
| Rel. humidity | 83 % | 89 % | 98 % (43 events) |
| Pressure | 91 % | 90 % | 92 % (53 events) |

Stuck and dropout are always named correctly; the main confusion is drift ↔ offset
(both are slow shifts), see `m04_diagnosis_confusion.png`.

**Robustness**: the whole protocol repeated with two new, never-seen fault draws
(seeds 11, 99) by `scripts/robustness.py` (`model_robustness_fault_seeds.csv`).
All three draws chose rules + neighbour check for every sensor. Hybrid test F1 across the 3
draws (2024 / 11 / 99): temperature 0.78 / 0.73 / 0.71, humidity 0.64 / 0.61 / 0.67, pressure
0.79 / 0.80 / 0.80 (rules alone: 0.37–0.60; before the jitter check 0.71 / 0.71 / 0.66, 0.64 / 0.60 /
0.65, 0.72 / 0.74 / 0.74, so the gain also holds on the two unseen draws). Events caught
85–94 %, 72–74 %, 96–98 %; event-level diagnosis accuracy 73–82 %, 86–98 %, 90–92 %; false alarms 23–39 per 1000 normal
hours.

## 4a. Finding: extreme weather looks like sensor faults

2019 was the wettest year in the record: 5,183 mm, against at most 3,650 mm in any training
year. False alarms per 1000 normal hours of pressure in the monsoon (June–September):

| Detector | 2018 | 2019 | 2020 (June) |
|---|---|---|---|
| rules | 2 | 2 | 0 |
| Transformer | 33 | 100 | 348 |
| neighbour check | 3 | 20 | 0 |

Detectors that learn "normal weather" from a few years mistake unprecedented weather for
sensor faults. The deep models were competitive on 2018 (and won the selection before the
neighbour check existed), but generalised worse to 2019–20: humidity F1 fell to 0.52 and
pressure to 0.45 with them as partner. The neighbour check does not suffer from this, because
extreme weather also shows at the neighbours. Remaining false alarms of the final detector are
mostly in the dry season (≈30 per 1000 normal hours).

## 4b. Sensor Health Index (`scripts/sensor_health.py`)

Daily 0–100 score per sensor for 2018–2020:
- every hour flagged by the final detector gets a fault type and confidence from the diagnosis
  model (missing readings: dropout, confidence 1);
- hourly penalty = severity × confidence, severity: stuck 1.0, dropout 1.0, drift 0.8,
  offset 0.8, noise 0.6, spike 0.5 (how much of the hour's information is lost — a design choice);
- daily SHI = 100 × (1 − mean hourly penalty); also a 7-day mean; status Healthy ≥ 90,
  Watch 70–90, Faulty < 70; station SHI = lowest of the three sensors.

Checked against "true health" (same formula on the injected labels) over 524 test days
(`outputs/tables/model_health_index_eval.csv`, figure `m05_sensor_health_index.png`):

| Sensor | Spearman r | Mean abs. difference | Truly unhealthy days | Caught | False-warning days | Status agreement |
|---|---|---|---|---|---|---|
| Temperature | 0.69 | 5.2 points | 86 | 70 % | 19 (4.3 %) | 91 % |
| Rel. humidity | 0.65 | 5.0 points | 77 | 61 % | 23 (5.1 %) | 89 % |
| Pressure | 0.82 | 3.4 points | 71 | 75 % | 10 (2.2 %) | 94 % |

(First version: Spearman 0.53 / 0.70 / 0.69, ~49 % of unhealthy days caught.)

## 4c. Fault correction (`scripts/correction.py`)

Detection says when a sensor cannot be trusted; correction estimates what it should have
read. Candidate estimates for a flagged hour: `keep` (leave the reading), `interp` (straight
line between trusted readings), `expected` (the final detector's partner model: the
neighbour-station regression), `xreg` (other sensors, wind, rain, time), `blend`,
`expected_bias` (expected plus the sensor's average gap to `expected` over its last 48
trusted hours) and `mix`. The method is chosen per sensor and per length of flagged stretch
(1-3 h, 4-12 h, 13+ h) as the one with the lowest error against the true values on the 2018
validation draws (`model_correction_selection_val.csv`), then scored once on 2019-2020
(`model_correction_eval.csv`). Because faults are injected, the true value of every hour is
known.

Chosen: long stretches use the neighbour estimate for all three sensors; short stretches use
`xreg` (T) / `interp` (RH) / `expected` (P), medium ones `keep` (T, RH) / `expected_bias` (P); 4-12 h stretches of T and RH are left alone because they
are mostly false alarms where the reading is fine.

Test period, average absolute error (sensor units):

| Sensor | Faulty hours, as sent | After repair | Change | All hours, as sent -> repaired | Cost on false-alarm hours |
|---|---|---|---|---|---|
| Temperature | 2.44 °C | 0.72 °C | -71 % | 0.28 -> 0.12 °C | 0.94 °C on 362 h |
| Humidity | 8.73 % | 4.67 % | -47 % | 0.87 -> 0.62 % | 5.38 % on 289 h |
| Pressure | 1.98 hPa | 0.34 hPa | -83 % | 0.17 -> 0.04 hPa | 0.46 hPa on 274 h |

(Dropout hours have no reading, so they are not in the "as sent" figure; repaired they are
about 0.8 °C / 3.6 % / 0.45 hPa.) By type, spikes (T 10.7 -> 0.9 °C), stuck (3.4 -> 0.6),
offsets (2.9 -> 0.7) and drift (1.9 -> 0.7) improve most. **Noise faults** are
now partly repaired for T (1.3 -> 0.8 °C) because the jitter check flags them; humidity noise
(5.0 -> 5.0 %) is still barely flagged. Every false alarm replaces a good reading
with an estimate, which costs the amounts in the last column; for humidity that cost is
large (neighbour estimates of humidity are only good to about 5 %).

## 4d. 24-hour forecasting (`scripts/forecast.py`)

One gradient-boosting model per sensor; the lead time h = 1...24 is an input, so one model
answers every horizon. Inputs are known at the time of forecast only: current reading, changes
over 1-48 h, deviations from 6/24/168 h means, the other two sensors, wind, rain so far,
time of day and season (current and target hour) and the normal value for the target hour.
It predicts the change from the current reading. Trained on 2012-2017 clean data (every 3rd
hour as origin), 80 % band from the 2018 signed errors, tested on 2019-01 -> 2020-06 clean
readings against three baselines (`model_forecast_eval.csv`).

Average absolute error on the test period (forecast / best simple guess):

| Sensor | 1 h | 6 h | 24 h |
|---|---|---|---|
| Temperature | 0.53 / 0.89 °C (same as now) | 0.94 / 1.03 °C (yesterday) | 0.97 / 1.03 °C |
| Humidity | 3.44 / 4.12 % | 6.40 / 7.26 % | 7.10 / 7.26 % |
| Pressure | 0.32 / 0.56 hPa | 0.56 / 0.88 hPa | 0.81 / 0.88 hPa |

"Same as now" is far worse at 3-12 h (T 5.4 °C at 12 h); the stronger baseline is "same hour
yesterday", which the model beats by 1-6 % for T and RH from 12 h on and by 23 % for P at
12 h. The model's real value is in the first hours. The 80 % band holds 75-79 % of test cases.

**Forecasting from a broken sensor** (`model_forecast_faulted_input.csv`): origins within 24 h
of a fault in the sensor being forecast, scored against the clean future, 6 h ahead:

| Sensor | "Same as now" on raw | Forecast, raw readings | Forecast, repaired readings | Forecast, clean readings |
|---|---|---|---|---|
| Temperature | 4.44 °C | 1.54 | 1.08 | 1.02 |
| Humidity | 16.79 % | 8.12 | 7.29 | 6.83 |
| Pressure | 2.46 hPa | 1.18 | 0.59 | 0.53 |

Repairing first recovers about 90 % (T, P) and 64 % (RH) of the accuracy lost to the fault.

## 4e. Live app (`scripts/app.py`) and dashboard

- **Control room:** replays 2018–2020 hour by hour; at each new hour the engine runs every
  saved model on the readings received so far (≈0.3–0.5 s per hour for three weeks of
  context). Alerts are raised when an hour is 6 h old and confirmed at 36 h: in replays of
  Feb–Apr 2019, 14–16 % of brand-new verdicts changed later, 2–6 % at 6 h, ≈1 % at 36 h,
  because the features use hours on both sides.
- **Forecast page:** pick a moment (or jump to a real injected fault), choose raw or repaired
  readings as the forecaster's input, see the 24 h forecast with its 80 % range against what
  really happened and against the simple guesses.
- Live and Break pages draw the repaired estimate (green) over flagged hours; Break shows the
  error before and after repair.
- **Break the sensor:** inject any fault (type, start, duration, size) into clean data and see
  detection, time to first flag, diagnosis, health-index drop and the explanation;
  "Surprise me" hides the fault.
- **Incident explorer**, **Results**, **Neighbour stations** (map and comparison).
- Offline dashboard `outputs/dashboard/aws_dashboard.html` (≈1 MB, static summary).

## 4f. Overfitting check (`scripts/overfit_check.py`, `model_overfit_check.csv`)

The same measure on the years a model was fitted on (2012-17), on validation (2018) and on test
(2019-20), normal data unless stated:

| Measure | Fitted on | 2018 | Test |
|---|---|---|---|
| Forecast error, T, 1 h / 6 h / 24 h (°C) | 0.31 / 0.56 / 0.65 | 0.46 / 0.87 / 0.86 | 0.51 / 0.94 / 0.96 |
| Forecast error, RH, 1 h / 6 h / 24 h (%) | 2.1 / 3.8 / 4.7 | 3.0 / 5.9 / 6.6 | 3.3 / 6.3 / 7.1 |
| Forecast error, P, 1 h / 6 h / 24 h (hPa) | 0.25 / 0.40 / 0.62 | 0.30 / 0.53 / 0.73 | 0.31 / 0.54 / 0.80 |
| Neighbour check R² (T / RH / P) | 0.992 / 0.992 / 0.997 (out-of-fold 0.980 / 0.975 / 0.991) | 0.947 / 0.954 / 0.981 | 0.954 / 0.949 / 0.981 |
| Cross-sensor regression R² (T / RH / P) | 0.962 / 0.957 / 0.902 | 0.903 / 0.880 / 0.749 | 0.898 / 0.866 / 0.751 |
| Normal hours flagged by the final detector (T / RH / P) | 0.0 / 0.0 / 0.0 % | 0.9 / 1.4 / 0.2 % | 1.2 / 1.9 / 0.3 % |
| Fault type correct, faulty hours (T / RH / P) | 99.9 / 99.9 / 99.9 % | 64.5 / 80.4 / 87.4 % | 62.6 / 83.3 / 90.8 % |

Reading: gradient-boosting models always look better on the data they were fitted on (trees
fit their training rows closely), so the fitted-on column is not a fair score. What matters is
that 2018 and 2019-20 are close: test is only slightly worse than validation, and the
out-of-fold neighbour R² (0.975-0.991) is close to the test value. The diagnosis classifier
is the clearest case of memorising (near-perfect on its own training faults, 63-91 % on
new ones); that is why every reported figure comes from fault draws it never saw. The 2019
monsoon (wettest year) is the main reason the cross-sensor R² for pressure is lower than the
neighbour check's.

## 5. Findings

1. Simple QC rules catch spikes, stuck sensors and dropouts almost perfectly with very
   few false alarms (≈2 per 1000 h). ML is only needed for slow or subtle faults.
2. Drift and offset are the hard cases at a single station. Comparing with neighbours is what
   solves them: offsets caught rise from 0–50 % (rules) to 67–100 %.
3. Learning normal weather from a few years is fragile when the weather is unprecedented
   (2019 monsoon); deep models were the most affected.
4. Noise faults were almost never caught (0–12 %) because averaging over hours hides random
   noise. A jitter check (median hour-to-hour change of the neighbour residual over 24 h)
   raised the share of noise events caught to 75 % for T and P; humidity noise is still
   mostly missed (12 %). It also lifted overall test F1 from 0.71 to 0.78 (T) and 0.72 to
   0.79 (P) at unchanged false alarms.
5. Correction removes most of the error of detected faults (-47 % to -83 %), and repairing
   before forecasting recovers most of the accuracy a faulty sensor takes away.
6. On this smooth modelled data, "same hour yesterday" is a strong forecast baseline; the
   model's gain is largest in the first 6 hours.

## 6. Limitations and honest notes

- Faults are synthetic and idealised (clean ramps, fixed offsets). Real sensor faults are
  messier; results do not transfer directly to the real HACPL record.
- The base series and the neighbours are modelled data from the same source, smoother and more
  consistent with each other than real stations. Real neighbours have their own faults, gaps
  and local effects, so the neighbour check would be weaker on real data.
- The detector design was refined while test-period numbers were visible (persistence filter,
  false-alarm cap, out-of-fold residuals, final-detector selection, pooled validation draws).
  The repeat on two unseen fault draws (section 4) is the check against over-tuning; further
  changes should be judged on validation (2018) only.
- Final-detector false alarms on test (24–33 per 1000 h) exceed the 2 % budget set on 2018
  for temperature and humidity.
- Correction and forecasting were built after the detectors and use the same fault generator;
  the correction method was chosen on 2018 only. Neighbour estimates inherit the assumption
  that neighbours are fault-free, and false alarms are "repaired" too (cost in section 4c).
- The forecast is trained and scored on modelled, smooth data; on a real station it would need
  re-validation. The 80 % band is slightly narrow on test (75-79 % coverage).
- `models/*.joblib` files are tied to the scikit-learn version that created them; re-run
  `run_modeling.py` after changing versions. Re-training the deep models (`--deep`) can give
  slightly different weights on another machine.
- The diagnosis classifier is trained on faults from the same generator as the test faults,
  so diagnosis accuracy is optimistic. Used directly as a detector it reaches F1 0.48–0.67
  but with 3–13 % false alarms (reference only).

## 7. Files produced

| Path | Content |
|---|---|
| `data/neighbours/*.csv` | 6 neighbour locations (input, downloaded once) |
| `data/benchmark/base_series.csv` | clean base series + `base_reconstructed` flag |
| `data/benchmark/benchmark_series.csv` | train clean, 2018–2020 with labelled faults |
| `data/benchmark/validation_draws.csv` | 4 extra fault draws of 2018 (+ Dec 2017 context) |
| `data/benchmark/diagnosis_train_series.csv` | training years with faults (other seed) |
| `data/benchmark/fault_events.csv` | one row per injected event |
| `data/benchmark/detector_scores.csv` | every detector's score and flag per hour |
| `data/benchmark/diagnosis_predictions_test.csv` | flagged test hours: predicted type + confidence |
| `data/benchmark/sensor_health_hourly.csv`, `sensor_health_daily.csv` | health index inputs and daily scores |
| `models/` | climatology, detectors incl. neighbour model (per sensor), diagnosis classifiers, `deep_*.onnx` + `.json` |
| `models/correction.joblib`, `models/forecast_*.joblib` | repair method per sensor and gap length; forecast models and 80 % bands |
| `data/benchmark/corrected_test.csv` | repaired test series (used to score forecasts from repaired input) |
| `outputs/tables/model_*.csv` | metrics tables (detection, selection, by fault type, rules, diagnosis, health index, deep training, neighbour check, robustness) |
| `outputs/figures/models/m01–m08_*.png` | PR curves, recall by fault type, timeline, confusion matrices, health index, repair example, forecast from a broken sensor, overfitting check |
| `outputs/dashboard/aws_dashboard.html` | offline dashboard |
