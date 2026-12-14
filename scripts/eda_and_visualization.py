import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Project root = folder that contains scripts/ (no machine-specific paths)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Set global presentation aesthetic
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['figure.titlesize'] = 16

def generate_visualizations():
    print("Starting generation of presentation-quality visualizations...")
    
    base_dir = ROOT
    raw_path = os.path.join(base_dir, "data", "original", "hacpl_mahabaleshwar_aws_raw.csv")
    cleaned_path = os.path.join(base_dir, "data", "cleaned", "final_cleaned_dataset.csv")
    
    df_raw = pd.read_csv(raw_path)
    df_clean = pd.read_csv(cleaned_path)
    
    df_raw['timestamp'] = pd.to_datetime(df_raw['timestamp'])
    df_clean['timestamp'] = pd.to_datetime(df_clean['timestamp'])
    
    fig_dir = os.path.join(base_dir, "outputs", "figures")
    pres_dir = os.path.join(base_dir, "outputs", "figures", "presentation")
    os.makedirs(pres_dir, exist_ok=True)
    
    def save_fig(fig, name):
        p1 = os.path.join(fig_dir, name)
        p2 = os.path.join(pres_dir, name)
        fig.savefig(p1, dpi=300, bbox_inches='tight')
        fig.savefig(p2, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved: {name}")

    # Palette setup
    c_temp = '#d95f02'
    c_rh = '#7570b3'
    c_press = '#1b9e77'
    c_accent = '#e7298a'

    # 1. Temperature Over Time
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df_clean['timestamp'], df_clean['temperature'], color=c_temp, linewidth=0.8, alpha=0.85)
    ax.set_title("Mahabaleshwar (Open-Meteo modelled data) — Air Temperature Over Time (2012–2020)")
    ax.set_xlabel("Timestamp (Years)")
    ax.set_ylabel("Air Temperature (°C)")
    save_fig(fig, "01_temperature_time_series.png")

    # 2. Relative Humidity Over Time
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df_clean['timestamp'], df_clean['relative_humidity'], color=c_rh, linewidth=0.8, alpha=0.85)
    ax.set_title("Mahabaleshwar (Open-Meteo modelled data) — Relative Humidity Over Time (2012–2020)")
    ax.set_xlabel("Timestamp (Years)")
    ax.set_ylabel("Relative Humidity (%)")
    save_fig(fig, "02_relative_humidity_time_series.png")

    # 3. Atmospheric Pressure Over Time
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df_clean['timestamp'], df_clean['atmospheric_pressure'], color=c_press, linewidth=0.8, alpha=0.85)
    ax.set_title("Mahabaleshwar (Open-Meteo modelled data) — Atmospheric Pressure Over Time (2012–2020)")
    ax.set_xlabel("Timestamp (Years)")
    ax.set_ylabel("Atmospheric Pressure (hPa)")
    save_fig(fig, "03_atmospheric_pressure_time_series.png")

    # 4. Temperature Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df_clean['temperature'], kde=True, color=c_temp, ax=ax, bins=40, edgecolor='black', alpha=0.6)
    ax.set_title("Histogram & KDE — Air Temperature Distribution (°C)")
    ax.set_xlabel("Air Temperature (°C)")
    ax.set_ylabel("Observation Frequency")
    save_fig(fig, "04_temperature_distribution.png")

    # 5. Relative Humidity Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df_clean['relative_humidity'], kde=True, color=c_rh, ax=ax, bins=40, edgecolor='black', alpha=0.6)
    ax.set_title("Histogram & KDE — Relative Humidity Distribution (%)")
    ax.set_xlabel("Relative Humidity (%)")
    ax.set_ylabel("Observation Frequency")
    save_fig(fig, "05_relative_humidity_distribution.png")

    # 6. Atmospheric Pressure Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df_clean['atmospheric_pressure'], kde=True, color=c_press, ax=ax, bins=40, edgecolor='black', alpha=0.6)
    ax.set_title("Histogram & KDE — Atmospheric Pressure Distribution (hPa)")
    ax.set_xlabel("Atmospheric Pressure (hPa)")
    ax.set_ylabel("Observation Frequency")
    save_fig(fig, "06_atmospheric_pressure_distribution.png")

    # 7. Missing Value Visualization
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(df_raw[['temperature', 'relative_humidity', 'atmospheric_pressure', 'wind_speed', 'rainfall']].isnull().T, 
                cbar=False, cmap='YlOrRd', ax=ax, yticklabels=['Temp', 'RH', 'Press', 'Wind', 'Rain'])
    ax.set_title("Raw AWS Data Missing Value Heatmap Across Observations")
    ax.set_xlabel("Record Index")
    save_fig(fig, "07_missing_value_heatmap.png")

    # 8. Sampling / Time-Gap Visualization
    fig, ax = plt.subplots(figsize=(10, 4))
    # Use the de-duplicated, time-sorted series: the raw file has 5 duplicate rows appended
    # at the end, which produce meaningless negative/huge gaps if left in.
    ts_sorted = df_raw.drop_duplicates()['timestamp'].sort_values().drop_duplicates()
    time_diffs = (ts_sorted.diff().dt.total_seconds() / 3600.0).dropna()
    counts = time_diffs.value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color='#3182bd')
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha='center', va='bottom')
    ax.set_yscale('log')
    ax.set_title("Time Between Consecutive Observations (after removing duplicates)")
    ax.set_xlabel("Time Delta Between Observations (Hours)")
    ax.set_ylabel("Frequency (Log Scale)")
    save_fig(fig, "08_sampling_time_gaps.png")

    # 9. Box Plot for Temperature
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.boxplot(y=df_clean['temperature'], color=c_temp, ax=ax, width=0.4)
    ax.set_title("Boxplot — Air Temperature (°C)")
    ax.set_ylabel("Air Temperature (°C)")
    save_fig(fig, "09_temperature_boxplot.png")

    # 10. Box Plot for Relative Humidity
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.boxplot(y=df_clean['relative_humidity'], color=c_rh, ax=ax, width=0.4)
    ax.set_title("Boxplot — Relative Humidity (%)")
    ax.set_ylabel("Relative Humidity (%)")
    save_fig(fig, "10_relative_humidity_boxplot.png")

    # 11. Box Plot for Atmospheric Pressure
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.boxplot(y=df_clean['atmospheric_pressure'], color=c_press, ax=ax, width=0.4)
    ax.set_title("Boxplot — Atmospheric Pressure (hPa)")
    ax.set_ylabel("Atmospheric Pressure (hPa)")
    save_fig(fig, "11_atmospheric_pressure_boxplot.png")

    # 12. Correlation Matrix for Core Variables
    fig, ax = plt.subplots(figsize=(8, 6))
    corr_cols = ['temperature', 'relative_humidity', 'atmospheric_pressure', 'wind_speed', 'rainfall', 'temp_diff_1h', 'press_diff_1h']
    corr = df_clean[corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='Blues', vmin=-1, vmax=1, ax=ax, cbar_kws={'label': 'Pearson Correlation'})
    ax.set_title("Correlation Matrix — Core & Derived Meteorological Variables")
    save_fig(fig, "12_correlation_matrix.png")

    # 13. Rolling Statistics
    fig, ax = plt.subplots(figsize=(12, 5))
    sample_slice = df_clean.iloc[1000:2000]
    ax.plot(sample_slice['timestamp'], sample_slice['temperature'], label='Hourly Temp (°C)', color='gray', alpha=0.5)
    ax.plot(sample_slice['timestamp'], sample_slice['temp_roll_mean_6h'], label='6-Hour Rolling Mean', color=c_temp, linewidth=1.5)
    ax.plot(sample_slice['timestamp'], sample_slice['temp_roll_mean_24h'], label='24-Hour Rolling Mean', color=c_accent, linewidth=2)
    ax.set_title("Rolling Statistics Trend Analysis — Temperature Subset")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(loc='upper right')
    save_fig(fig, "13_rolling_statistics.png")

    # 14. Outlier / Spike Detection Visualization
    fig, ax = plt.subplots(figsize=(10, 5))
    raw_spike_slice = df_raw.iloc[24980:25020]
    ax.plot(raw_spike_slice['timestamp'], raw_spike_slice['temperature'], marker='o', color='red', label='Raw Temperature Log (Spike Reading)')
    ax.set_title("Injected 99.9 °C Temperature Spike (row 25000)")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Temperature (°C)")
    ax.axhline(50, color='black', linestyle='--', label='Validity Upper Bound Used (50 °C)')
    ax.legend()
    save_fig(fig, "14_outlier_spike_detection.png")

    # 15. Original vs Cleaned Comparison
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax1.plot(df_raw['timestamp'].iloc[24950:25050], df_raw['temperature'].iloc[24950:25050], color='red', label='Raw Dataset (Contains 99.9°C Spike)')
    ax1.set_title("Original Raw Dataset Temperature Profile")
    ax1.set_ylabel("Temperature (°C)")
    ax1.legend()

    ax2.plot(df_clean['timestamp'].iloc[24950:25050], df_clean['temperature'].iloc[24950:25050], color=c_temp, label='Cleaned Dataset (Interpolated & Filtered)')
    ax2.set_title("Final Cleaned Dataset Temperature Profile")
    ax2.set_xlabel("Timestamp")
    ax2.set_ylabel("Temperature (°C)")
    ax2.legend()
    save_fig(fig, "15_original_vs_cleaned_comparison.png")

    print(f"All 15 visualizations successfully saved to:\n  - {fig_dir}\n  - {pres_dir}")

if __name__ == "__main__":
    generate_visualizations()
