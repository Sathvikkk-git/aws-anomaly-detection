"""Download hourly weather for 6 locations around Mahabaleshwar (the "neighbour stations").

Run once on a computer with internet:

    python scripts/fetch_neighbours.py

Same source, variables, period and time zone as fetch_raw_dataset.py (Open-Meteo
historical archive, modelled data). Writes data/neighbours/<name>.csv and
data/neighbours/neighbours_meta.csv (requested and actual grid coordinates, elevation).
Already-downloaded locations are skipped; add --force to download again.

Why: real weather services check a station against its neighbours ("spatial
consistency"). A slow drift or offset looks like weather at one station, but not
when nearby stations disagree with it.
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "neighbours"

# town, latitude, longitude (approximate town centres, 10-60 km from Mahabaleshwar)
NEIGHBOURS = [
    ("panchgani", 17.925, 73.800),
    ("wai",       17.953, 73.890),
    ("satara",    17.680, 74.000),
    ("mahad",     18.083, 73.417),
    ("poladpur",  17.983, 73.467),
    ("koyna",     17.400, 73.750),
]

URL = "https://archive-api.open-meteo.com/v1/archive"
PARAMS = {
    "start_date": "2012-06-02",
    "end_date": "2020-06-07",
    "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,rain",
    "timezone": "Asia/Kolkata",
}


def fetch(lat, lon):
    for attempt in range(6):
        r = requests.get(URL, params={**PARAMS, "latitude": lat, "longitude": lon}, timeout=120)
        if r.status_code == 429:          # rate limit: wait and retry
            wait = 30 * (attempt + 1)
            print(f"   rate-limited, waiting {wait} s ...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Open-Meteo kept rate-limiting; try again later.")


def main(force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for name, lat, lon in NEIGHBOURS:
        path = OUT / f"{name}.csv"
        if path.exists() and not force:
            print(f"{name}: already downloaded, skipping")
            continue
        print(f"{name}: downloading ({lat}, {lon}) ...")
        js = fetch(lat, lon)
        h = js["hourly"]
        df = pd.DataFrame({
            "timestamp": h["time"],
            "temperature": h["temperature_2m"],
            "relative_humidity": h["relative_humidity_2m"],
            "atmospheric_pressure": h["surface_pressure"],
            "rainfall": h["rain"],
        })
        df.to_csv(path, index=False)
        meta.append({"name": name, "req_lat": lat, "req_lon": lon,
                     "grid_lat": js.get("latitude"), "grid_lon": js.get("longitude"),
                     "elevation_m": js.get("elevation"), "rows": len(df)})
        print(f"   {len(df)} rows, grid cell ({js.get('latitude')}, {js.get('longitude')}),"
              f" elevation {js.get('elevation')} m")
        # record metadata after every location, so an interrupted run keeps it
        mpath = OUT / "neighbours_meta.csv"
        old = pd.read_csv(mpath) if mpath.exists() else pd.DataFrame()
        m = pd.concat([old, pd.DataFrame(meta)]).drop_duplicates("name", keep="last")
        m.to_csv(mpath, index=False)
        time.sleep(5)
    print(f"\nDone. Files in {OUT}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
