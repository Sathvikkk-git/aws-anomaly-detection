# Dataset Preparation Summary

**Project**: ML-Based Anomaly Detection and Probable Fault Diagnosis for Automatic Weather Station (AWS) Data  
**Data**: Open-Meteo modelled hourly weather for the Mahabaleshwar coordinates (17.923° N, 73.658° E), with sensor faults injected by code — not the HACPL station's own sensor record (see `README.md`).  
**Updated**: 2026-10-20

| Parameter | Raw | Cleaned |
| :--- | :--- | :--- |
| Rows | 70,277 | 70,272 |
| Columns | 7 | 28 (21 engineered) |
| Date range | 2012-06-02 to 2020-06-07 | same |
| Missing values | 2,599 (longest gap 3 h) | 0 (2,602 values interpolated, incl. 3 out-of-range) |
| Duplicate rows | 5 | 0 |
| Out-of-range values | 3 (99.9 °C, 150 % RH, 200 hPa) | set to missing, then interpolated |
| Stuck temperature runs (≥ 6 equal values) | 15 runs / 81 rows | unchanged (not flagged) |

## Where things are
- Raw data audit: `documentation/DATASET_AUDIT.md`
- Decisions: `documentation/DECISION_LOG.md`
- Modelling results: `documentation/MODELING_RESULTS.md`
- Tables: `outputs/tables/` (before/after comparison, raw statistics, missing-value analysis, `model_*.csv`)
- Cleaned data: `data/cleaned/final_cleaned_dataset.csv` (physical units), `data/cleaned/model_ready_dataset.csv` (scaled; not used for modelling, see Decision 10)
