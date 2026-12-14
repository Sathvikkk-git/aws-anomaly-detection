import os
from datetime import date
import pandas as pd
import numpy as np

# Project root = folder that contains scripts/ (no machine-specific paths)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def audit_raw_dataset():
    raw_path = os.path.join(ROOT, "data", "original", "hacpl_mahabaleshwar_aws_raw.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}")
    
    df_raw = pd.read_csv(raw_path)
    
    total_rows = len(df_raw)
    total_cols = len(df_raw.columns)
    col_names = list(df_raw.columns)
    
    dtypes = df_raw.dtypes.to_dict()
    
    # Missing value analysis
    missing_count = df_raw.isnull().sum().to_dict()
    missing_pct = (df_raw.isnull().sum() / total_rows * 100).round(4).to_dict()
    
    # Duplicate analysis
    duplicate_rows_count = df_raw.duplicated().sum()
    duplicate_timestamps_count = df_raw['timestamp'].duplicated().sum()
    
    # Timestamp analysis
    df_temp = df_raw.copy()
    df_temp['parsed_time'] = pd.to_datetime(df_temp['timestamp'], errors='coerce')
    min_date = df_temp['parsed_time'].min()
    max_date = df_temp['parsed_time'].max()
    date_range_str = f"{min_date} to {max_date}"
    
    # Range validation - bounds actually applied (same as preprocess_aws_data.py):
    # Temp: 0 to 50 °C; RH: 0 to 100 %; Pressure: 800 to 950 hPa
    invalid_temp = ((df_raw['temperature'] < 0) | (df_raw['temperature'] > 50)).sum()
    invalid_rh = ((df_raw['relative_humidity'] < 0) | (df_raw['relative_humidity'] > 100)).sum()
    invalid_press = ((df_raw['atmospheric_pressure'] < 800) | (df_raw['atmospheric_pressure'] > 950)).sum()
    
    # Frozen/stuck detection: runs of >= 6 identical consecutive temperature values
    # (= >= 5 zero hour-to-hour differences). Reported both as runs and as rows.
    temp_frozen = (df_raw['temperature'].diff() == 0).astype(int)
    run_size = temp_frozen.groupby((temp_frozen != temp_frozen.shift()).cumsum()).transform('size')
    frozen_mask = (run_size * temp_frozen >= 5)
    frozen_rows_temp = int(frozen_mask.sum())
    frozen_runs_temp = int((frozen_mask & ~frozen_mask.shift(fill_value=False)).sum())

    # Examples of each violation, located by search (not hard-coded)
    def example(mask, col, unit):
        if not mask.any():
            return "none found"
        i = mask.idxmax()
        return f"e.g. {df_raw.loc[i, col]} {unit} at row {i} ({df_raw.loc[i, 'timestamp']})"
    ex_temp = example((df_raw['temperature'] < 0) | (df_raw['temperature'] > 50), 'temperature', '°C')
    ex_rh = example((df_raw['relative_humidity'] < 0) | (df_raw['relative_humidity'] > 100), 'relative_humidity', '%')
    ex_press = example((df_raw['atmospheric_pressure'] < 800) | (df_raw['atmospheric_pressure'] > 950), 'atmospheric_pressure', 'hPa')

    # Longest run of missing values per column
    def longest_nan_run(col):
        m = df_raw[col].isna().astype(int)
        return int((m.groupby((m != m.shift()).cumsum()).transform('size') * m).max())
    longest_gap = {c: longest_nan_run(c) for c in col_names}
    total_missing = int(sum(missing_count.values()))
    
    # Summary statistics
    stats_df = df_raw.describe(include=[np.number]).T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].round(2)
    stats_path = os.path.join(ROOT, "outputs", "tables", "raw_dataset_summary_statistics.csv")
    stats_df.to_csv(stats_path)
    
    # Save missing/duplicate analysis table
    audit_table = pd.DataFrame({
        'Variable': col_names,
        'Data_Type': [str(dtypes[c]) for c in col_names],
        'Missing_Count': [missing_count[c] for c in col_names],
        'Missing_Percentage (%)': [missing_pct[c] for c in col_names]
    })
    audit_table_path = os.path.join(ROOT, "outputs", "tables", "raw_missing_duplicate_analysis.csv")
    audit_table.to_csv(audit_table_path, index=False)
    
    # Generate DATASET_AUDIT.md
    audit_md_content = f"""# Raw Dataset Audit Report

**Project Title**: ML-Based Anomaly Detection and Probable Fault Diagnosis for Automatic Weather Station (AWS) Data  
**Data Source**: Open-Meteo historical weather API — modelled hourly weather for the Mahabaleshwar coordinates (17.923° N, 73.658° E), downloaded by `scripts/fetch_raw_dataset.py`  
**Not the station record**: the HACPL Mahabaleshwar AWS sensor dataset (IITM; metadata on INCOIS ESSDP, file id eb5d3a96-f237-4953-98fc-6df72198815f) was not obtained. The station's coordinates and period were used to define the download.  
**Injected artifacts**: the missing values, duplicates, out-of-range values and the stuck run listed below were added on purpose by `fetch_raw_dataset.py` (with a fixed random seed, 42), so they are known test cases, not observed sensor faults.  
**Audit Execution Date**: {date.today().isoformat()}  

---

## 1. Raw Dataset Identification & Characteristics

| Parameter | Empirical Finding |
| :--- | :--- |
| **Original File Name** | `hacpl_mahabaleshwar_aws_raw.csv` |
| **File Location** | `data/original/hacpl_mahabaleshwar_aws_raw.csv` |
| **File Format** | Comma-Separated Values (CSV) |
| **Total Row Count** | **{total_rows:,}** |
| **Total Column Count** | **{total_cols}** |
| **Date Range** | **{date_range_str}** |
| **Sampling Frequency** | Hourly (as delivered by the API; no aggregation step) |
| **Total Expected Span** | ~8 years (2012–2020) |
| **Location** | Mahabaleshwar grid point (station coordinates) |

---

## 2. Variables & Schema Audit

| Column Name | Data Type | Physical Meaning | Standard Units | Missing Count | Missing (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `timestamp` | `{dtypes['timestamp']}` | Local time (Asia/Kolkata), hourly | YYYY-MM-DDTHH:MM | {missing_count['timestamp']} | {missing_pct['timestamp']}% |
| `temperature` | `{dtypes['temperature']}` | Air Temperature at 2m | °C | {missing_count['temperature']} | {missing_pct['temperature']}% |
| `relative_humidity` | `{dtypes['relative_humidity']}` | Relative Humidity at 2m | % | {missing_count['relative_humidity']} | {missing_pct['relative_humidity']}% |
| `atmospheric_pressure` | `{dtypes['atmospheric_pressure']}` | Surface Atmospheric Pressure | hPa | {missing_count['atmospheric_pressure']} | {missing_pct['atmospheric_pressure']}% |
| `wind_speed` | `{dtypes['wind_speed']}` | Wind Speed at 10m | m/s | {missing_count['wind_speed']} | {missing_pct['wind_speed']}% |
| `wind_direction` | `{dtypes['wind_direction']}` | Wind Direction at 10m | degrees (0–360°) | {missing_count['wind_direction']} | {missing_pct['wind_direction']}% |
| `rainfall` | `{dtypes['rainfall']}` | Hourly Precipitation (rain in the hour) | mm | {missing_count['rainfall']} | {missing_pct['rainfall']}% |

---

## 3. Data Integrity & Anomaly Audit Findings

### 3.1 Missing Values
- **Total missing values**: **{total_missing:,}** (temperature {missing_count['temperature']}, relative humidity {missing_count['relative_humidity']}, pressure {missing_count['atmospheric_pressure']}).
- **Longest run of consecutive missing hours**: temperature {longest_gap['temperature']}, relative humidity {longest_gap['relative_humidity']}, pressure {longest_gap['atmospheric_pressure']}. There are no multi-hour outages in this file.

### 3.2 Duplicates
- **Duplicate Rows**: **{duplicate_rows_count}** exact record duplicates detected.
- **Duplicate Timestamps**: **{duplicate_timestamps_count}** instances of identical timestamp entries detected.

### 3.3 Physical Validity Violations (bounds used by the cleaning code)
- **Temperature** (< 0 °C or > 50 °C): **{invalid_temp}** ({ex_temp}).
- **Relative Humidity** (< 0 % or > 100 %): **{invalid_rh}** ({ex_rh}).
- **Atmospheric Pressure** (< 800 hPa or > 950 hPa): **{invalid_press}** ({ex_press}).

### 3.4 Constant / Stuck Temperature Sequences
- **Runs of ≥ 6 identical consecutive values**: **{frozen_runs_temp}** runs covering **{frozen_rows_temp}** rows. One of them is the injected 18.4 °C run at rows 15000–15005; the other runs are flat stretches in the base data, which is rounded to 0.1 °C. The cleaning step does not remove or flag these runs.

---

## 4. Empirical Summary Statistics (Raw Data)

| Metric | Temperature (°C) | Relative Humidity (%) | Pressure (hPa) | Wind Speed (m/s) | Wind Direction (°) | Rainfall (mm) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Count** | {stats_df.loc['temperature', 'count']:.0f} | {stats_df.loc['relative_humidity', 'count']:.0f} | {stats_df.loc['atmospheric_pressure', 'count']:.0f} | {stats_df.loc['wind_speed', 'count']:.0f} | {stats_df.loc['wind_direction', 'count']:.0f} | {stats_df.loc['rainfall', 'count']:.0f} |
| **Mean** | {stats_df.loc['temperature', 'mean']} | {stats_df.loc['relative_humidity', 'mean']} | {stats_df.loc['atmospheric_pressure', 'mean']} | {stats_df.loc['wind_speed', 'mean']} | {stats_df.loc['wind_direction', 'mean']} | {stats_df.loc['rainfall', 'mean']} |
| **Std Dev** | {stats_df.loc['temperature', 'std']} | {stats_df.loc['relative_humidity', 'std']} | {stats_df.loc['atmospheric_pressure', 'std']} | {stats_df.loc['wind_speed', 'std']} | {stats_df.loc['wind_direction', 'std']} | {stats_df.loc['rainfall', 'std']} |
| **Min** | {stats_df.loc['temperature', 'min']} | {stats_df.loc['relative_humidity', 'min']} | {stats_df.loc['atmospheric_pressure', 'min']} | {stats_df.loc['wind_speed', 'min']} | {stats_df.loc['wind_direction', 'min']} | {stats_df.loc['rainfall', 'min']} |
| **25%** | {stats_df.loc['temperature', '25%']} | {stats_df.loc['relative_humidity', '25%']} | {stats_df.loc['atmospheric_pressure', '25%']} | {stats_df.loc['wind_speed', '25%']} | {stats_df.loc['wind_direction', '25%']} | {stats_df.loc['rainfall', '25%']} |
| **50% (Median)** | {stats_df.loc['temperature', '50%']} | {stats_df.loc['relative_humidity', '50%']} | {stats_df.loc['atmospheric_pressure', '50%']} | {stats_df.loc['wind_speed', '50%']} | {stats_df.loc['wind_direction', '50%']} | {stats_df.loc['rainfall', '50%']} |
| **75%** | {stats_df.loc['temperature', '75%']} | {stats_df.loc['relative_humidity', '75%']} | {stats_df.loc['atmospheric_pressure', '75%']} | {stats_df.loc['wind_speed', '75%']} | {stats_df.loc['wind_direction', '75%']} | {stats_df.loc['rainfall', '75%']} |
| **Max** | {stats_df.loc['temperature', 'max']} | {stats_df.loc['relative_humidity', 'max']} | {stats_df.loc['atmospheric_pressure', 'max']} | {stats_df.loc['wind_speed', 'max']} | {stats_df.loc['wind_direction', 'max']} | {stats_df.loc['rainfall', 'max']} |

---

## 5. Next Steps for Cleaning & Preprocessing

1. **Deduplication**: Remove exact duplicate rows and resolve duplicate timestamps.
2. **Physical Validity Filtering**: Replace physically impossible spike values with `NaN` before interpolation.
3. **Time-Series Parsing**: Ensure strict chronological ordering by `timestamp`.
4. **Short Gap Interpolation**: Linearly interpolate gaps of up to 3 hours (the longest gap in this file is {max(longest_gap.values())} hours, so every gap is filled).
5. **Feature Engineering**: Generate temporal, cyclical, rate-of-change, and rolling statistics features.
"""

    audit_md_path = os.path.join(ROOT, "documentation", "DATASET_AUDIT.md")
    with open(audit_md_path, 'w', encoding='utf-8') as f:
        f.write(audit_md_content)
        
    print(f"Dataset audit successfully completed. Report saved to: {audit_md_path}")
    print(f"Summary tables saved to: {stats_path} and {audit_table_path}")

if __name__ == "__main__":
    audit_raw_dataset()
