from pathlib import Path
import time
import requests
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RAW_WEATHER_DIR = BASE_DIR / "data" / "raw" / "weather_multistation"
RAW_WEATHER_DIR.mkdir(parents=True, exist_ok=True)

# Koordinat geografis 5 SPKU Dinas Lingkungan Hidup DKI Jakarta
STATIONS_META = {
    "DKI1": {"name": "Bundaran HI",   "lat": -6.1947, "lon": 106.8230},
    "DKI2": {"name": "Kelapa Gading", "lat": -6.1536, "lon": 106.9108},
    "DKI3": {"name": "Jagakarsa",     "lat": -6.3569, "lon": 106.8037},
    "DKI4": {"name": "Lubang Buaya",  "lat": -6.2889, "lon": 106.9092},
    "DKI5": {"name": "Kebon Jeruk",   "lat": -6.2074, "lon": 106.7528},
}

DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "shortwave_radiation_sum",
]

URL = "https://archive-api.open-meteo.com/v1/archive"

for code, info in STATIONS_META.items():
    params = {
        "latitude": info["lat"],
        "longitude": info["lon"],
        "start_date": "2024-01-01",
        "end_date": "2025-11-30",
        "daily": ",".join(DAILY_VARS),
        "timezone": "Asia/Jakarta",
    }
    resp = requests.get(URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    df_w = pd.DataFrame(payload["daily"])
    df_w.rename(columns={"time": "tanggal"}, inplace=True)
    df_w["stasiun"] = code
    out_path = RAW_WEATHER_DIR / f"weather_{code.lower()}.csv"
    df_w.to_csv(out_path, index=False)
    print(f"[OK] {code} ({info['name']}): {len(df_w)} baris tersimpan -> {out_path.name}")
    time.sleep(1.0)

print("\nSelesai mengunduh data cuaca 5 stasiun DKI Jakarta.")