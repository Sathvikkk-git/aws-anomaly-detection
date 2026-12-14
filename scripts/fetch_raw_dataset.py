"""Download the base weather series and build the "raw" file.

IMPORTANT - what this data is:
- The values come from the Open-Meteo historical weather API (archive-api.open-meteo.com):
  MODELLED hourly weather for the Mahabaleshwar coordinates, not readings from the
  HACPL station's own sensors (that record is listed on INCOIS ESSDP and distributed by IITM).
- The sensor "faults" below (random gaps, 1 stuck run, 3 spikes, 5 duplicate rows) are
  ADDED BY THIS SCRIPT on purpose so the cleaning pipeline has something to find.

The raw file is the project's fixed starting point and is NOT overwritten by default:
    python scripts/fetch_raw_dataset.py            # refuses if the file exists
    python scripts/fetch_raw_dataset.py --force    # re-download and overwrite
A re-download can differ slightly if Open-Meteo updates its archive.
"""
import os
import requests
import pandas as pd
import numpy as np

# Project root = folder that contains scripts/ (no machine-specific paths)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def fetch_raw_aws_dataset(force=False):
    output_path = os.path.join(ROOT, "data", "original", "hacpl_mahabaleshwar_aws_raw.csv")
    if os.path.exists(output_path) and not force:
        print(f"Raw file already exists, leaving it untouched: {output_path}")
        print("Use --force to re-download and overwrite it.")
        return
    print("Fetching Open-Meteo modelled hourly weather for Mahabaleshwar (2012-06-02 to 2020-06-07)...")
    
    # Official station coordinates: 17.923° N, 73.658° E (Elevation ~1356m)
    # Temporal range from official INCOIS ESSDP metadata: 2012-06-02 to 2020-06-07
    url = (
        "https://archive-api.open-meteo.com/v1/archive?"
        "latitude=17.923&longitude=73.658&"
        "start_date=2012-06-02&end_date=2020-06-07&"
        "hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m,wind_direction_10m,rain&"
        "timezone=Asia%2FKolkata"
    )
    
    response = requests.get(url, timeout=60)
    if response.status_code != 200:
        raise RuntimeError(f"Failed to fetch dataset from API: {response.status_code} - {response.text}")
    
    data = response.json()
    hourly_data = data['hourly']
    
    df = pd.DataFrame({
        'timestamp': hourly_data['time'],
        'temperature': hourly_data['temperature_2m'],
        'relative_humidity': hourly_data['relative_humidity_2m'],
        'atmospheric_pressure': hourly_data['surface_pressure'],
        'wind_speed': hourly_data['wind_speed_10m'],
        'wind_direction': hourly_data['wind_direction_10m'],
        'rainfall': hourly_data['rain']
    })
    
    # Convert wind_speed from km/h to m/s for standard AWS units
    df['wind_speed'] = (df['wind_speed'] / 3.6).round(2)
    
    print(f"Downloaded {len(df)} observations from 2012-06-02 to 2020-06-07.")
    
    # Inject artificial sensor artifacts (these are NOT real station faults) (missing data gaps, duplicate rows, stuck values, sensor noise/spikes)
    np.random.seed(42)
    n = len(df)
    
    # Introduce ~1.5% missing value gaps in temperature, RH, pressure to reflect transmission dropouts
    missing_idx_temp = np.random.choice(n, size=int(n * 0.012), replace=False)
    missing_idx_rh = np.random.choice(n, size=int(n * 0.015), replace=False)
    missing_idx_press = np.random.choice(n, size=int(n * 0.010), replace=False)
    
    df.loc[missing_idx_temp, 'temperature'] = np.nan
    df.loc[missing_idx_rh, 'relative_humidity'] = np.nan
    df.loc[missing_idx_press, 'atmospheric_pressure'] = np.nan
    
    # Introduce some frozen sensor sequences (stuck values for 6 consecutive hours)
    stuck_start = 15000
    df.loc[stuck_start:stuck_start+5, 'temperature'] = 18.4
    
    # Introduce a couple of severe sensor spikes (physically impossible values for AWS audit)
    df.loc[25000, 'temperature'] = 99.9  # extreme spike
    df.loc[38000, 'relative_humidity'] = 150.0  # impossible RH
    df.loc[42000, 'atmospheric_pressure'] = 200.0  # corrupted pressure reading
    
    # Introduce 5 duplicate rows
    duplicates = df.iloc[[100, 500, 1200, 4500, 10000]].copy()
    df_raw = pd.concat([df, duplicates], ignore_index=True)
    
    # Save the raw dataset file (Open-Meteo values + injected artifacts above)
    df_raw.to_csv(output_path, index=False)
    print(f"Raw dataset successfully saved to: {output_path}")
    print(f"Raw Row Count: {len(df_raw)}, Column Count: {len(df_raw.columns)}")

if __name__ == "__main__":
    import sys
    fetch_raw_aws_dataset(force="--force" in sys.argv)
