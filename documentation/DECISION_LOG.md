# Decision Log — AWS Anomaly Detection and Probable Fault Diagnosis

Technical decisions for data preparation (1–10), modelling (11–18), monitoring (19–20) and
the upgrade (21–29: deep learning, neighbour stations, live app, web frontend). Revised on
2026-10-20 to match the code and data; the earlier version is kept in
`_backup_before_doc_fix_2026-10-20/documentation/DECISION_LOG.md`. Where a decision changed,
the change is stated.

---

### Decision 1: Dataset (revised)

**Decision:** Use Open-Meteo modelled hourly weather for the Mahabaleshwar coordinates
(17.923° N, 73.658° E), 2012-06-02 to 2020-06-07, with faults injected by code.

**Reason:** The real HACPL Mahabaleshwar AWS record (IITM; INCOIS ESSDP metadata file id
`eb5d3a96-f237-4953-98fc-6df72198815f`, 60-second readings) was not available to the team.
Modelled data plus injected faults gives a controlled test bed where every fault's position
and type is known, which makes evaluation possible.

**Change:** The earlier log described the data as the HACPL station record. That was wrong:
`scripts/fetch_raw_dataset.py` downloads from `archive-api.open-meteo.com`.

---

### Decision 2: Raw file is the fixed starting point

**Decision:** Keep `data/original/hacpl_mahabaleshwar_aws_raw.csv` unchanged by the pipeline.

**Evidence:** 70,277 rows × 7 columns. SHA-256
`9997a0e8432837e66bdb792b207dc5e448337fd39dc6de413abdccd02c315594`.
`fetch_raw_dataset.py` now refuses to overwrite the file unless run with `--force`.

**Change:** The earlier log said a checksum was verified before and after each run. No such
check exists in the code; the hash above is recorded for manual comparison.

---

### Decision 3: Keep wind and rainfall as context variables

**Decision:** Keep `wind_speed`, `wind_direction` and `rainfall` alongside temperature, RH and
pressure. Faults are injected only into temperature, RH and pressure.

**Reason / evidence:** They help tell weather from sensor faults. In the cleaned data, pressure
is lower in June–September (mean 862.4 vs 866.7 hPa) and falls with rain (hourly r = −0.42,
daily r = −0.60). The modelling stage uses them as inputs to the cross-variable regression.

---

### Decision 4: Parse timestamps and sort chronologically

**Decision:** Parse `timestamp` to datetime and sort; required for differences, rolling
windows and interpolation.

**Evidence:** The raw file is in time order except for 5 duplicate rows appended at the end
(rows 70,272–70,276).

---

### Decision 5: Remove duplicates

**Decision:** Drop exact duplicate rows, then keep the first row for any repeated timestamp.

**Evidence:** 5 exact duplicates (injected copies of rows 100, 500, 1200, 4500, 10000) removed;
70,272 rows remain = every hour in the date range.

---

### Decision 6: Validity bounds (corrected)

**Decision:** Set values outside these bounds to missing before interpolation:
temperature 0–50 °C, RH 0–100 %, pressure **800–950 hPa**.

**Evidence:** 3 values caught, all injected: 99.9 °C (row 25000), 150 % (row 38000),
200 hPa (row 42000). All valid pressures lie in 853–876 hPa.

**Change:** The earlier log said 820–950 hPa; the code uses 800–950. Neither choice changes the
result on this data.

---

### Decision 7: Short-gap interpolation (corrected)

**Decision:** Linear interpolation of up to 3 consecutive missing values.

**Evidence:** 2,602 values filled (2,599 missing + 3 out of range). The longest missing run in
the raw file is 3 hours, so every gap is filled and the cleaned file has no missing values.

**Change:** The earlier log said 2,600 values and that multi-day gaps were preserved. The file
has no multi-day gaps. Note for the future: on data with longer gaps, `interpolate(limit=3)`
fills the first 3 values of a long gap and leaves the rest, so a different method would be
needed to leave long gaps untouched.

---

### Decision 8: Keep real weather extremes (corrected evidence)

**Decision:** Do not delete values that are statistically unusual but physically valid
(e.g. 100 % RH, rain-cooled temperature drops).

**Evidence:** RH is ≥ 99 % in 39 % of June–September hours vs 2 % in other months; 92 % of rain
falls in June–September. Annual rainfall in the data is about 1,500–5,200 mm (2013–2019 average
≈ 3,060 mm).

**Change:** The earlier log cited "> 6000 mm annually"; no year in the data reaches that.

---

### Decision 9: Feature engineering (corrected count)

**Decision:** 21 engineered columns: `hour`, `day_of_week`, `month`, `day`, `year`, `season`,
`is_monsoon`; `hour_sin`, `hour_cos`, `month_sin`, `month_cos`; `temp_diff_1h`, `rh_diff_1h`,
`press_diff_1h`; `temp_roll_mean_6h`, `temp_roll_std_6h`, `rh_roll_mean_6h`,
`press_roll_mean_6h`, `temp_roll_mean_24h`, `rh_roll_mean_24h`, `press_roll_mean_24h`.

**Change:** The earlier log said 16 and listed 19. Only one rolling standard deviation exists
(`temp_roll_std_6h`).

---

### Decision 10: Two cleaned outputs (with a caveat)

**Decision:** `final_cleaned_dataset.csv` in physical units; `model_ready_dataset.csv` with 16
numeric columns standardised.

**Caveat:** That scaler is fitted on all years (it would leak test information), is not saved,
treats wind direction as a straight line, and leaves `season` as text. The modelling stage
therefore does not use `model_ready_dataset.csv` (Decision 14).

---

### Decision 11: Labelled synthetic fault benchmark

**Decision:** Inject 6 fault types — spike, stuck, drift, offset, noise, dropout — into
temperature, RH and pressure, with sizes and durations in `scripts/build_benchmark.py`, about
10 % of hours per sensor, never overlapping on one sensor.

**Reason:** Without labels, detectors cannot be evaluated and the diagnosis model cannot be
trained. A fixed random seed makes the benchmark reproducible.

---

### Decision 12: Rebuild a clean base series first

**Decision:** Before injecting the benchmark faults, undo the artifacts added by
`fetch_raw_dataset.py`: drop the 5 duplicates and re-interpolate the 2,599 gaps, 3 spikes and
the 6-hour stuck run (2,581 rows marked `base_reconstructed = 1`).

**Reason:** Otherwise those old, unlabelled faults would count as "normal" data.

---

### Decision 13: Chronological split

**Decision:** Train 2012-06 → 2017-12 (clean), validation 2018, test 2019-01 → 2020-06.
No shuffling.

**Reason:** Time series must be tested on later data than they were trained on. The diagnosis
classifier gets its own copy of the training years with faults from a different seed.

---

### Decision 14: Fit every statistic on training years only

**Decision:** Climatology, scalers and models are fitted on 2012–2017 only and saved in
`models/`. The regression residual's spread is estimated out-of-fold (5 time blocks), because
in-sample residuals understate errors on new years.

---

### Decision 15: Detectors and final choice

**Decision:** Compare QC rules, Isolation Forest, autoencoder, cross-variable regression and
an ensemble. Thresholds maximise validation F1 with ≤ 2 % false alarms. ML scores pass a 5-hour
persistence filter. The final detector per sensor is rules OR the ML detector that gives the
best validation F1 with them (rules alone allowed).

**Result (first version):** temperature and pressure → rules + regression; humidity → rules only.
**Result (now):** rules + neighbour-station check for all three sensors (Decisions 21–24).

---

### Decision 16: Diagnosis model

**Decision:** One gradient-boosting classifier per sensor (normal + 6 fault types, balanced
class weights). For each flagged hour it reports the most likely fault type and its
probability as the confidence.

---

### Decision 17: Event-level metrics

**Decision:** Report hour-level precision/recall/F1 and false alarms per 1000 normal hours, plus
event-level recall where an event counts as caught only if ≥ 20 % of its hours are flagged.

**Reason:** Counting an event as caught on a single flagged hour rewards detectors that
raise many false alarms.

---

### Decision 18: Robustness check on unseen fault draws

**Decision:** Repeat the full protocol with two new fault seeds (11 and 99).

**Reason:** The detector design was refined while test numbers were visible; new fault draws
check that the results were not tuned to one test set. First version: hybrid F1 within
0.46–0.60. Current version (rules + neighbour check): 0.66–0.71 (T), 0.60–0.65 (RH),
0.72–0.74 (P), same final detector in all draws (`outputs/tables/model_robustness_fault_seeds.csv`,
now produced by `scripts/robustness.py`, Decision 28).

---

### Decision 19: Sensor Health Index

**Decision:** Daily score per sensor = 100 × (1 − mean hourly penalty), penalty = severity of the
diagnosed fault type × diagnosis confidence for flagged hours. Severity: stuck 1.0, dropout 1.0,
drift 0.8, offset 0.8, noise 0.6, spike 0.5. Status bands Healthy ≥ 90, Watch 70–90,
Faulty < 70; station score = lowest sensor.

**Reason:** One interpretable number per sensor per day that weighs how much information a
fault destroys. Checked against the same formula on true labels: Spearman r 0.53–0.70, 0–5 %
false-warning days, ~49 % of unhealthy days caught (`model_health_index_eval.csv`).

---

### Decision 20: Offline single-file dashboard

**Decision:** `scripts/build_dashboard.py` writes one self-contained HTML file with the data and
hand-written canvas charts.

**Reason / alternatives:** Plotly or Streamlit could not be installed in the build environment,
and a single file opens by double-click without internet or installs, which suits a demo.

---

### Decision 21: Deep-learning detectors (LSTM autoencoder and Transformer)

**Decision:** Add two PyTorch models per sensor (`scripts/train_deep.py`, `deep_models.py`):
an LSTM autoencoder over 48 h of the sensor's own signal (score = reconstruction error) and a
Transformer encoder over 72 h of the other sensors, wind, rain and time that predicts the
sensor (score = standardised residual, like xreg). Trained on 2012-06 → 2016-12; 2017 held out
for early stopping and residual spread. Exported to ONNX, so running them needs only
`onnxruntime`, not PyTorch.

**Tried and changed:** the first Transformer predicted the *climatology anomaly*; it overfitted
after a few epochs (2017 hold-out R² 0.19–0.32, also with more dropout and weight decay).
Predicting the *reading itself* gave R² 0.76–0.90 (`model_deep_training.csv`).

**Result:** on 2018 the deep models won the hybrid selection for all three sensors, but on
2019–20 humidity and pressure got worse (F1 0.60 → 0.52 and 0.52 → 0.45; false alarms up to
3–5 % of normal hours). They are kept as compared detectors; the neighbour check replaced them
as the partner (Decision 24).

---

### Decision 22: Choose thresholds and the final detector on 5 fault draws of 2018

**Decision:** `build_benchmark.py` writes 4 extra independent fault draws of 2018
(`validation_draws.csv`); thresholds and the final detector are chosen on all 5 draws pooled.

**Why / honesty note:** added after seeing the 2018 → 2019-20 gap in Decision 21, on the
idea that one draw (~34 events per sensor) is too few to choose between detectors. It did
**not** change the choice; it is kept because pooled selection is more reliable. The cause of
the gap was the weather (Decision 23), not selection noise.

---

### Decision 23: Finding — 2019 was the wettest year in the record

**Evidence:** rainfall 5,183 mm in 2019 vs at most 3,650 mm in any training year (2012–2017).
Pressure false alarms of the Transformer on normal hours: 33 per 1000 h in the 2018 monsoon,
100 in the 2019 monsoon, 348 in June 2020. Rules stayed at ≈ 2 per 1000 h.

**Meaning:** detectors that learn "normal weather" from a few years mistake unprecedented
weather for sensor faults. A check that compares with nearby stations does not, because
extreme weather shows at the neighbours too.

---

### Decision 24: Neighbour-station check (spatial regression test)

**Decision:** Download the same Open-Meteo variables for 6 locations 15–59 km away (Panchgani,
Wai, Satara, Mahad, Poladpur, Koyna; `fetch_neighbours.py`). A gradient-boosting model fitted on
2012–2017 predicts this station from the neighbours' readings, their 24 h means and time;
score = largest standardised residual over 1 h / 24 h / 72 h (out-of-fold spread)
(`spatial.py`). Real weather services use this kind of spatial consistency check.

**Assumption:** neighbours are fault-free (no faults injected into them).

**Result:** chosen on pooled 2018 as the rules' partner for all three sensors. Test F1:
temperature 0.51 → 0.71, humidity 0.60 → 0.64, pressure 0.52 → 0.72; offsets caught 100 % for
temperature and pressure (was 17–33 %); pressure false alarms in the 2019 monsoon 21 per 1000 h
(Transformer: 100).

---

### Decision 25: Live app instead of a static page

**Decision:** Streamlit app (`scripts/app.py`) on top of an inference engine (`engine.py`)
that runs the saved models on any stretch of readings: control room (hour-by-hour replay),
break-the-sensor playground, incident explorer, results, neighbour map.

**Why:** a static dashboard only replays pre-computed results; the app shows the models
working on data they have not seen, including faults a viewer injects.

---

### Decision 26: Alert delay of 6 h, confirmation at 36 h (measured)

**Evidence:** the features use hours on both sides, so the newest verdicts can change.
Replays of Feb–Apr 2019 showed 14–16 % of brand-new verdicts change later, 2–6 % at 6 h old,
≈ 1 % at 36 h. The control room raises alerts at 6 h and confirms them at 36 h; withdrawn
alerts stay in the log.

---

### Decision 27: Explanations with SHAP

**Decision:** for each flagged hour the app states which QC rule fired (vs the largest value
in the clean years), the partner model's expected value, the inputs that drove the
cross-sensor estimate (SHAP on the regression), and the features that pushed the diagnosis
towards the chosen fault type (SHAP on the classifier), each with how unusual it is compared
with normal hours.

---

### Decision 28: Robustness check as a script

**Decision:** `scripts/robustness.py` re-runs the whole pipeline in a temporary copy for fault
seeds 11 and 99 and writes `model_robustness_fault_seeds.csv` (before, that table was made by
hand).

---

### Decision 29: Web frontend in HTML, CSS and JavaScript on a FastAPI backend

**Decision:** Replace Streamlit as the main interface with `server/api.py` (FastAPI, JSON
endpoints `/api/meta`, `/api/live`, `/api/explain`, `/api/break`, `/api/incidents`,
`/api/neighbours`, `/api/results`) and a hand-written frontend in `web/` (no framework,
no chart library: charts are SVG generated in JavaScript; hash routing; light/dark theme;
works down to phone width).

**Why:** the owner wanted the project to show web skills as well as ML. The backend reuses
`engine.py`, so results are identical to the Streamlit version, which is kept as
`scripts/app.py`.

**Design:** modelled on a thermohygrograph chart recorder (gridded chart paper, violet
recorder ink for readings, crimson for faults, a pen head at the "now" edge of the live
chart). Alert log state (raised → confirmed / withdrawn) is kept in the browser.

---

### Decision 30: Fault correction chosen per sensor and stretch length, with "leave it alone" allowed

**Decision:** `scripts/correction.py` replaces flagged readings by one of seven candidate
estimates (keep, straight-line interpolation, neighbour regression, cross-sensor regression,
blend, neighbour regression plus recent bias, mix). The method is chosen separately for
each sensor and for stretches of 1-3 h, 4-12 h and 13+ h, by lowest average error against
the true values on the 2018 validation draws; the test period is scored once.

**Why:** no single estimate is best everywhere: a straight line wins for short humidity gaps,
the neighbour estimate for long stretches, and for 4-12 h stretches of temperature and
humidity every estimate was worse than the reading (these stretches are mostly false
alarms). Adding `keep` as a candidate stops the repair doing harm there.

**Evidence (test):** error on faulty hours falls 68 % (T), 46 % (RH), 80 % (P). Noise faults
are not helped (barely flagged). Every false alarm is also "repaired" and costs 0.95 °C /
5.4 % / 0.45 hPa on those hours; this is reported, not hidden.

---

### Decision 31: One forecasting model per sensor with the lead time as an input

**Decision:** `scripts/forecast.py` trains one gradient-boosting model per sensor on stacked
(origin, horizon 1-24 h) rows. It sees only information available at forecast time and
predicts the change from the current reading. Errors are scored against "same as now",
"same hour yesterday" and the climatology.

**Why:** 24 separate models would be 72 files and give jumpy curves; one model with h as input
gives a smooth path and a 2 MB file per sensor. Predicting the change makes "no skill" equal
to the persistence baseline. "Same hour yesterday" was added after the first results because
"same as now" is a weak baseline beyond 3 h (T 5.4 °C error at 12 h): against the stronger
baseline the gain is 1-6 % for T and RH beyond 12 h, so the claim is limited to the first
hours (and pressure).

**Faulty input:** the forecaster is scored on test origins within 24 h of a fault, with raw,
repaired and clean inputs against the clean future. Repairing first recovers about 90-94 % (T, P)
and 65 % (RH) of the accuracy lost to the fault, which links the two new features.

**Housekeeping:** `robustness.py` calls `run_modeling.py --detection-only`, so the two new steps
are not repeated for each fault seed. The Forecast page lets a user choose raw or repaired
input to see the difference.


---

### Decision 32: A jitter check for random noise inside the neighbour check

**Decision:** `spatial.jitter_flag` flags an hour when the median hour-to-hour change of the
residual (reading minus neighbour estimate) over 24 h exceeds 2.0 times the normal 1 h residual
spread (after a 5 h median filter). It is OR-ed with the neighbour check's score flag, so the
final detector is still "rules OR neighbour check".

**Why:** noise was the one fault nearly invisible to every detector (0-12 % of events) because
hourly averages and persistence filters hide random scatter. Slow weather changes cancel in the
residual but random noise does not, and a rolling median ignores single spikes (the rules already
catch those). Candidates tried on the 2018 validation draws only: raw roughness (no gain),
neighbour-residual RMS (17 %+ false alarms), residual first-difference RMS (false alarms 8-70 %)
and the residual first-difference rolling median over 6/12/24 h with thresholds 0.8-2.5. The
24 h median at 2.0 was the best compromise.

**Result:** pooled validation F1 0.691 / 0.649 / 0.778 -> 0.743 / 0.653 / 0.824 (T / RH / P);
test F1 0.715 / 0.636 / 0.722 -> 0.778 / 0.644 / 0.792 with false alarms per 1000 h unchanged
(32.5 / 25.7 / 24.0); noise events caught 0 / 0 / 12 % -> 75 / 12 / 75 %. Humidity gains almost
nothing. The threshold was chosen on validation and the test set was read once afterwards. The
whole pipeline, correction and forecast were re-run.
