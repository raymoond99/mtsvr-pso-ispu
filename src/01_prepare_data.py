from pathlib import Path
import pandas as pd

# Deteksi otomatis folder utama proyek (aman dijalankan dari VS Code maupun terminal)
BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# 1. Baca dan bersihkan data ISPU DKI Jakarta (2024-2025)
ispu_path = RAW_DIR / "data-indeks-standar-pencemar-udara-(ispu)-di-provinsi-dki-jakarta-komponen-data.xlsx"
df_ispu = pd.read_excel(ispu_path, sheet_name="Data")

# Rakit kolom tanggal yang valid & buang tanggal ilegal (misal 31 Sep 2025)
df_ispu["tahun"] = df_ispu["periode_data"] // 100
df_ispu["date"] = pd.to_datetime(
    dict(year=df_ispu["tahun"], month=df_ispu["bulan"], day=df_ispu["tanggal"]),
    errors="coerce"
)
df_ispu = df_ispu.dropna(subset=["date"]).copy()

# Seragamkan kode stasiun dan filter khusus DKI1 (Bundaran HI)
df_ispu["stasiun_kode"] = df_ispu["stasiun"].astype(str).str.extract(r"(DKI\d)")
df_dki1 = df_ispu[df_ispu["stasiun_kode"] == "DKI1"].sort_values("date").reset_index(drop=True)

polutan_map = {
    "pm_sepuluh": "pm10",
    "pm_duakomalima": "pm25",
    "sulfur_dioksida": "so2",
    "karbon_monoksida": "co",
    "ozon": "o3",
    "nitrogen_dioksida": "no2",
}
df_dki1 = df_dki1[["date", "stasiun_kode"] + list(polutan_map.keys())].rename(columns=polutan_map)

# 2. Baca dan bersihkan data cuaca harian Open-Meteo (Kemayoran)
weather_path = RAW_DIR / "open-meteo-6.15S106.84E6m.csv"
df_weather = pd.read_csv(weather_path, skiprows=3)
df_weather["date"] = pd.to_datetime(df_weather["time"])

weather_map = {
    "temperature_2m_mean (°C)": "temp_mean",
    "temperature_2m_max (°C)": "temp_max",
    "temperature_2m_min (°C)": "temp_min",
    "relative_humidity_2m_mean (%)": "humidity_mean",
    "precipitation_sum (mm)": "precipitation",
    "wind_speed_10m_mean (km/h)": "wind_mean",
    "wind_speed_10m_max (km/h)": "wind_max",
    "shortwave_radiation_sum (MJ/m²)": "solar_radiation",
}
df_weather = df_weather[["date"] + list(weather_map.keys())].rename(columns=weather_map)

# 3. Gabungkan (inner join) berdasarkan tanggal
df_merged = pd.merge(df_dki1, df_weather, on="date", how="inner")

# Simpan hasil penggabungan ke data/processed/
output_path = PROCESSED_DIR / "dki1_weather_merged.csv"
df_merged.to_csv(output_path, index=False)

# Verifikasi output
print("=== DATA PREPARATION SELESAI ===")
print(f"File tersimpan di : {output_path}")
print(f"Ukuran dataset    : {df_merged.shape[0]} baris x {df_merged.shape[1]} kolom")
print(f"Rentang tanggal   : {df_merged['date'].min().date()} s.d. {df_merged['date'].max().date()}")
print("\nJumlah missing value per kolom (akan diimputasi setelah train-test split):")
print(df_merged.isna().sum()[df_merged.isna().sum() > 0])