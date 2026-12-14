# Raw Dataset Audit Report

**Project Title**: ML-Based Anomaly Detection and Probable Fault Diagnosis for Automatic Weather Station (AWS) Data  
**Data Source**: Open-Meteo historical weather API — modelled hourly weather for the Mahabaleshwar coordinates (17.923° N, 73.658° E), downloaded by `scripts/fetch_raw_dataset.py`  
**Not the station record**: the HACPL Mahabaleshwar AWS sensor dataset (IITM; metadata on INCOIS ESSDP, file id eb5d3a96-f237-4953-98fc-6df72198815f) was not obtained. The station's coordinates and period were used to define the download.  
**Injected artifacts**: the missing values, duplicates, out-of-range values and the stuck run listed below were added on purpose by `fetch_raw_dataset.py` (with a fixed random seed, 42), so they are known test cases, not observed sensor faults.  
**Audit Execution Date**: 2026-10-20  

---

## 1. Raw Dataset Identification & Characteristics

| Parameter | Empirical Finding |
| :--- | :--- |
| **Original File Name** | `hacpl_mahabaleshwar_aws_raw.csv` |
| **File Location** | `data/original/hacpl_mahabaleshwar_aws_raw.csv` |
| **File Format** | Comma-Separated Values (CSV) |
| **Total Row Count** | **70,277** |
| **Total Column Count** | **7** |
| **Date Range** | **2012-06-02 00:00:00 to 2020-06-07 23:00:00** |
| **Sampling Frequency** | Hourly (as delivered by the API; no aggregation step) |
| **Total Expected Span** | ~8 years (2012–2020) |
| **Location** | Mahabaleshwar grid point (station coordinates) |

---

## 2. Variables & Schema Audit

| Column Name | Data Type | Physical Meaning | Standard Units | Missing Count | Missing (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `timestamp` | `str` | Local time (Asia/Kolkata), hourly | YYYY-MM-DDTHH:MM | 0 | 0.0% |
| `temperature` | `float64` | Air Temperature at 2m | °C | 843 | 1.1995% |
| `relative_humidity` | `float64` | Relative Humidity at 2m | % | 1054 | 1.4998% |
| `atmospheric_pressure` | `float64` | Surface Atmospheric Pressure | hPa | 702 | 0.9989% |
| `wind_speed` | `float64` | Wind Speed at 10m | m/s | 0 | 0.0% |
| `wind_direction` | `int64` | Wind Direction at 10m | degrees (0–360°) | 0 | 0.0% |
| `rainfall` | `float64` | Hourly Precipitation (rain in the hour) | mm | 0 | 0.0% |

---

## 3. Data Integrity & Anomaly Audit Findings

### 3.1 Missing Values
- **Total missing values**: **2,599** (temperature 843, relative humidity 1054, pressure 702).
- **Longest run of consecutive missing hours**: temperature 2, relative humidity 2, pressure 3. There are no multi-hour outages in this file.

### 3.2 Duplicates
- **Duplicate Rows**: **5** exact record duplicates detected.
- **Duplicate Timestamps**: **5** instances of identical timestamp entries detected.

### 3.3 Physical Validity Violations (bounds used by the cleaning code)
- **Temperature** (< 0 °C or > 50 °C): **1** (e.g. 99.9 °C at row 25000 (2015-04-09T16:00)).
- **Relative Humidity** (< 0 % or > 100 %): **1** (e.g. 150.0 % at row 38000 (2016-10-02T08:00)).
- **Atmospheric Pressure** (< 800 hPa or > 950 hPa): **1** (e.g. 200.0 hPa at row 42000 (2017-03-18T00:00)).

### 3.4 Constant / Stuck Temperature Sequences
- **Runs of ≥ 6 identical consecutive values**: **15** runs covering **81** rows. One of them is the injected 18.4 °C run at rows 15000–15005; the other runs are flat stretches in the base data, which is rounded to 0.1 °C. The cleaning step does not remove or flag these runs.

---

## 4. Empirical Summary Statistics (Raw Data)

| Metric | Temperature (°C) | Relative Humidity (%) | Pressure (hPa) | Wind Speed (m/s) | Wind Direction (°) | Rainfall (mm) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Count** | 69434 | 69223 | 69575 | 70277 | 70277 | 70277 |
| **Mean** | 19.47 | 70.57 | 865.25 | 2.44 | 199.26 | 0.33 |
| **Std Dev** | 4.04 | 25.36 | 4.03 | 1.37 | 100.47 | 0.97 |
| **Min** | 5.9 | 8.0 | 200.0 | 0.0 | 2.0 | 0.0 |
| **25%** | 17.2 | 49.0 | 863.1 | 1.42 | 87.0 | 0.0 |
| **50% (Median)** | 18.5 | 75.0 | 865.3 | 2.14 | 246.0 | 0.0 |
| **75%** | 21.7 | 96.0 | 867.5 | 3.25 | 271.0 | 0.2 |
| **Max** | 99.9 | 150.0 | 875.8 | 11.72 | 360.0 | 27.4 |

---

## 5. Next Steps for Cleaning & Preprocessing

1. **Deduplication**: Remove exact duplicate rows and resolve duplicate timestamps.
2. **Physical Validity Filtering**: Replace physically impossible spike values with `NaN` before interpolation.
3. **Time-Series Parsing**: Ensure strict chronological ordering by `timestamp`.
4. **Short Gap Interpolation**: Linearly interpolate gaps of up to 3 hours (the longest gap in this file is 3 hours, so every gap is filled).
5. **Feature Engineering**: Generate temporal, cyclical, rate-of-change, and rolling statistics features.
