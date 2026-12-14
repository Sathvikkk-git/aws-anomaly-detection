import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Project root = folder that contains scripts/ (no machine-specific paths)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def preprocess_aws_data():
    print("Starting end-to-end AWS dataset preprocessing pipeline...")
    
    raw_path = os.path.join(ROOT, "data", "original", "hacpl_mahabaleshwar_aws_raw.csv")
    df_raw = pd.read_csv(raw_path)
    
    orig_rows = len(df_raw)
    orig_cols = len(df_raw.columns)
    orig_missing = df_raw.isnull().sum().sum()
    orig_dups = df_raw.duplicated().sum()
    
    # -------------------------------------------------------------
    # STEP 1: DEDUPLICATION & TIME PARSING
    # -------------------------------------------------------------
    print("Step 1: Deduplicating records and parsing timestamps...")
    # Remove exact duplicated rows
    df = df_raw.drop_duplicates().copy()
    rows_after_exact_dedup = len(df)
    exact_dups_removed = orig_rows - rows_after_exact_dedup
    
    # Parse timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Sort chronologically
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Deduplicate timestamps by keeping the first observation
    df = df.drop_duplicates(subset=['timestamp'], keep='first').reset_index(drop=True)
    ts_dups_removed = rows_after_exact_dedup - len(df)
    total_rows_removed = orig_rows - len(df)
    
    # -------------------------------------------------------------
    # STEP 2: PHYSICAL VALIDITY FILTERING
    # -------------------------------------------------------------
    print("Step 2: Enforcing physical validity bounds for Mahabaleshwar AWS...")
    # Physical validity bounds (as applied below):
    # Temperature: 0 °C to 50 °C
    # Relative Humidity: 0 % to 100 %
    # Atmospheric Pressure: 800 hPa to 950 hPa (valid values here lie in 853-876 hPa)
    
    invalid_temp_mask = (df['temperature'] < 0) | (df['temperature'] > 50)
    invalid_rh_mask = (df['relative_humidity'] < 0) | (df['relative_humidity'] > 100)
    invalid_press_mask = (df['atmospheric_pressure'] < 800) | (df['atmospheric_pressure'] > 950)
    
    invalid_temp_count = invalid_temp_mask.sum()
    invalid_rh_count = invalid_rh_mask.sum()
    invalid_press_count = invalid_press_mask.sum()
    total_invalid_values = invalid_temp_count + invalid_rh_count + invalid_press_count
    
    df.loc[invalid_temp_mask, 'temperature'] = np.nan
    df.loc[invalid_rh_mask, 'relative_humidity'] = np.nan
    df.loc[invalid_press_mask, 'atmospheric_pressure'] = np.nan
    
    # -------------------------------------------------------------
    # STEP 3: MISSING VALUE IMPUTATION / INTERPOLATION
    # -------------------------------------------------------------
    print("Step 3: Imputing missing values using linear time-series interpolation...")
    # Missing values before interpolation
    missing_before_interp = df[['temperature', 'relative_humidity', 'atmospheric_pressure']].isnull().sum().to_dict()
    
    # Linear interpolation, at most 3 consecutive values per gap. Note: in a longer gap
    # pandas would fill the first 3 values and leave the rest; this file has no gap
    # longer than 3 hours, so every missing value is filled. No "was imputed" flag is kept.
    # Wind and rainfall have no missing values, so the next three lines change nothing.
    df['temperature'] = df['temperature'].interpolate(method='linear', limit=3)
    df['relative_humidity'] = df['relative_humidity'].interpolate(method='linear', limit=3)
    df['atmospheric_pressure'] = df['atmospheric_pressure'].interpolate(method='linear', limit=3)
    df['wind_speed'] = df['wind_speed'].interpolate(method='linear', limit=3)
    df['wind_direction'] = df['wind_direction'].interpolate(method='linear', limit=3)
    df['rainfall'] = df['rainfall'].fillna(0.0)  # Precipitation missing assumed zero
    
    missing_after_interp = df[['temperature', 'relative_humidity', 'atmospheric_pressure']].isnull().sum().to_dict()
    final_missing_total = df.isnull().sum().sum()
    
    # -------------------------------------------------------------
    # STEP 4: FEATURE ENGINEERING
    # -------------------------------------------------------------
    print("Step 4: Performing temporal, cyclical, lag, and rolling feature engineering...")
    
    # Temporal features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['month'] = df['timestamp'].dt.month
    df['day'] = df['timestamp'].dt.day
    df['year'] = df['timestamp'].dt.year
    
    # Season classification (Monsoon in Mahabaleshwar: June to September)
    df['season'] = 'Winter'
    df.loc[df['month'].isin([3, 4, 5]), 'season'] = 'Pre-Monsoon'
    df.loc[df['month'].isin([6, 7, 8, 9]), 'season'] = 'Monsoon'
    df.loc[df['month'].isin([10, 11]), 'season'] = 'Post-Monsoon'
    df['is_monsoon'] = (df['season'] == 'Monsoon').astype(int)
    
    # Cyclical Encoding
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24.0).round(4)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24.0).round(4)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12.0).round(4)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12.0).round(4)
    
    # Lag & Rate of Change (1-hour difference)
    df['temp_diff_1h'] = df['temperature'].diff().fillna(0.0).round(2)
    df['rh_diff_1h'] = df['relative_humidity'].diff().fillna(0.0).round(2)
    df['press_diff_1h'] = df['atmospheric_pressure'].diff().fillna(0.0).round(2)
    
    # Rolling Statistics (6-hour and 24-hour windows)
    df['temp_roll_mean_6h'] = df['temperature'].rolling(window=6, min_periods=1).mean().round(2)
    df['temp_roll_std_6h'] = df['temperature'].rolling(window=6, min_periods=1).std().fillna(0.0).round(2)
    df['rh_roll_mean_6h'] = df['relative_humidity'].rolling(window=6, min_periods=1).mean().round(2)
    df['press_roll_mean_6h'] = df['atmospheric_pressure'].rolling(window=6, min_periods=1).mean().round(2)
    
    df['temp_roll_mean_24h'] = df['temperature'].rolling(window=24, min_periods=1).mean().round(2)
    df['rh_roll_mean_24h'] = df['relative_humidity'].rolling(window=24, min_periods=1).mean().round(2)
    df['press_roll_mean_24h'] = df['atmospheric_pressure'].rolling(window=24, min_periods=1).mean().round(2)
    
    final_rows = len(df)
    final_cols = len(df.columns)
    features_added = final_cols - orig_cols
    
    # -------------------------------------------------------------
    # STEP 5: SAVE CLEANED & MODEL-READY DATASETS
    # -------------------------------------------------------------
    print("Step 5: Saving cleaned dataset and model-ready dataset...")
    
    cleaned_path = os.path.join(ROOT, "data", "cleaned", "final_cleaned_dataset.csv")
    df.to_csv(cleaned_path, index=False)
    print(f"Human-readable cleaned dataset saved to: {cleaned_path}")
    
    # Create scaled model-ready dataset
    model_df = df.copy()
    num_cols_to_scale = [
        'temperature', 'relative_humidity', 'atmospheric_pressure',
        'wind_speed', 'wind_direction', 'rainfall',
        'temp_diff_1h', 'rh_diff_1h', 'press_diff_1h',
        'temp_roll_mean_6h', 'temp_roll_std_6h', 'rh_roll_mean_6h', 'press_roll_mean_6h',
        'temp_roll_mean_24h', 'rh_roll_mean_24h', 'press_roll_mean_24h'
    ]
    
    scaler = StandardScaler()
    model_df[num_cols_to_scale] = scaler.fit_transform(model_df[num_cols_to_scale]).round(4)
    
    model_ready_path = os.path.join(ROOT, "data", "cleaned", "model_ready_dataset.csv")
    model_df.to_csv(model_ready_path, index=False)
    print(f"Scaled model-ready dataset saved to: {model_ready_path}")
    
    # -------------------------------------------------------------
    # STEP 6: BEFORE / AFTER COMPARISON TABLE
    # -------------------------------------------------------------
    comparison_data = {
        'Metric / Attribute': [
            'Original Row Count',
            'Final Row Count',
            'Original Column Count',
            'Final Column Count',
            'Missing Values Before Preprocessing',
            'Missing Values After Preprocessing',
            'Duplicate Records Before',
            'Duplicate Records After',
            'Invalid Sensor Readings Handled',
            'Rows Removed (Duplicates/Corrupted)',
            'Rows Retained (%)',
            'Features Added',
            'Primary Scaler Applied'
        ],
        'Original Dataset': [
            f"{orig_rows:,}",
            f"{orig_rows:,}",
            f"{orig_cols}",
            f"{orig_cols}",
            f"{orig_missing:,}",
            f"{orig_missing:,}",
            f"{orig_dups}",
            f"{orig_dups}",
            "0",
            "0",
            "100.0%",
            "0",
            "None (Raw Units)"
        ],
        'Cleaned Dataset': [
            f"{orig_rows:,}",
            f"{final_rows:,}",
            f"{orig_cols}",
            f"{final_cols}",
            f"{orig_missing:,}",
            f"{final_missing_total:,}",
            f"{orig_dups}",
            "0",
            f"{total_invalid_values}",
            f"{total_rows_removed}",
            f"{(final_rows / orig_rows * 100):.2f}%",
            f"{features_added}",
            "StandardScaler (model_ready_dataset.csv only)"
        ]
    }
    
    comp_df = pd.DataFrame(comparison_data)
    comp_path = os.path.join(ROOT, "outputs", "tables", "dataset_before_after_comparison.csv")
    comp_df.to_csv(comp_path, index=False)
    print(f"Dataset before/after comparison table saved to: {comp_path}")
    print("Preprocessing completed successfully!")

if __name__ == "__main__":
    preprocess_aws_data()
