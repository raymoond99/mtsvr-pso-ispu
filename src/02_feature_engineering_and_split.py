from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Deteksi otomatis folder utama proyek (sinkron dengan 01_prepare_data.py)
BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
PROCESSED_DIR = BASE_DIR / "data" / "processed"
INPUT_CSV = PROCESSED_DIR / "dki1_weather_merged.csv"

# 1. Baca dataset gabungan hasil 01_prepare_data.py
df = pd.read_csv(INPUT_CSV)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

POLL_COLS = ["pm10", "pm25", "so2", "co", "o3", "no2"]
WEATHER_COLS = [
    "temp_mean", "temp_max", "temp_min",
    "humidity_mean", "precipitation",
    "wind_mean", "wind_max", "solar_radiation"
]

# Pastikan seluruh kolom numerik bertipe float
for col in POLL_COLS + WEATHER_COLS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 2. Chronological Split 80% Train / 20% Test SEBELUM imputasi & scaling (bebas data leakage)
split_idx = int(len(df) * 0.80)  # 560 baris Train, 140 baris Test
df_train_raw = df.iloc[:split_idx].copy().reset_index(drop=True)
df_test_raw = df.iloc[split_idx:].copy().reset_index(drop=True)

# 3. Imputasi Kausal Bebas Data Leakage
# - Train: interpolasi linear internal pada blok latih saja
df_train_imp = df_train_raw.copy()
df_train_imp[POLL_COLS] = df_train_imp[POLL_COLS].interpolate(method="linear").bfill().ffill()

# - Test: causal forward-fill (hanya memakai nilai terakhir sampai hari t, tidak melihat t+1)
last_train_vals = df_train_imp[POLL_COLS].iloc[-1]
df_test_imp = df_test_raw.copy()
for col in POLL_COLS:
    s = df_test_imp[col].copy()
    if pd.isna(s.iloc[0]):
        s.iloc[0] = last_train_vals[col]
    df_test_imp[col] = s.ffill()

# 4. Pembentukan Fitur Lag (t, t-1, t-2), Meteorologi, Siklik Kalender, & Target (t+1)
def build_supervised(df_block: pd.DataFrame, history_tail: pd.DataFrame | None = None) -> pd.DataFrame:
    if history_tail is not None:
        offset = len(history_tail)
        work = pd.concat([history_tail, df_block], ignore_index=True)
    else:
        offset = 0
        work = df_block.copy().reset_index(drop=True)

    feat = pd.DataFrame(index=work.index)
    feat["date"] = work["date"]

    # A. Fitur lag lintas-polutan: t, t-1, t-2 (6 x 3 = 18 fitur)
    for col in POLL_COLS:
        feat[f"{col}_t"] = work[col]
        feat[f"{col}_t-1"] = work[col].shift(1)
        feat[f"{col}_t-2"] = work[col].shift(2)

    # B. Variabel meteorologi harian pada hari t (8 fitur)
    for col in WEATHER_COLS:
        feat[f"{col}_t"] = work[col]

    # C. Fitur siklik kalender & akhir pekan pada hari t (5 fitur)
    month = work["date"].dt.month
    dow = work["date"].dt.dayofweek
    feat["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    feat["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["is_weekend"] = (dow >= 5).astype(float)

    # D. Target 6 parameter ISPU pada hari t+1
    target = pd.DataFrame(index=work.index)
    target["target_date"] = work["date"].shift(-1)
    for col in POLL_COLS:
        target[f"{col}_t+1"] = work[col].shift(-1)

    combined = pd.concat([feat, target], axis=1)
    if offset > 0:
        combined = combined.iloc[offset:].reset_index(drop=True)

    return combined.dropna().reset_index(drop=True)

train_sup = build_supervised(df_train_imp)
test_sup = build_supervised(df_test_imp, history_tail=df_train_imp.iloc[-2:])

target_cols = [f"{p}_t+1" for p in POLL_COLS]
feature_cols_all = [c for c in train_sup.columns if c not in ["date", "target_date"] + target_cols]
feature_cols_no_weather = [c for c in feature_cols_all if not any(c.startswith(w) for w in WEATHER_COLS)]

# 5. MinMaxScaler fit HANYA pada Train, lalu transform ke Train & Test
scaler_X = MinMaxScaler(feature_range=(0, 1))
scaler_Y = MinMaxScaler(feature_range=(0, 1))

X_train_scaled = pd.DataFrame(scaler_X.fit_transform(train_sup[feature_cols_all]), columns=feature_cols_all)
X_test_scaled = pd.DataFrame(scaler_X.transform(test_sup[feature_cols_all]), columns=feature_cols_all)
Y_train_scaled = pd.DataFrame(scaler_Y.fit_transform(train_sup[target_cols]), columns=target_cols)
Y_test_scaled = pd.DataFrame(scaler_Y.transform(test_sup[target_cols]), columns=target_cols)

# 6. Simpan seluruh artefak prapemrosesan ke data/processed/
train_sup.to_csv(PROCESSED_DIR / "train_supervised_unscaled.csv", index=False)
test_sup.to_csv(PROCESSED_DIR / "test_supervised_unscaled.csv", index=False)
X_train_scaled.to_csv(PROCESSED_DIR / "X_train_scaled.csv", index=False)
X_test_scaled.to_csv(PROCESSED_DIR / "X_test_scaled.csv", index=False)
Y_train_scaled.to_csv(PROCESSED_DIR / "Y_train_scaled.csv", index=False)
Y_test_scaled.to_csv(PROCESSED_DIR / "Y_test_scaled.csv", index=False)
joblib.dump({"scaler_X": scaler_X, "scaler_Y": scaler_Y}, PROCESSED_DIR / "scalers.joblib")

with open(PROCESSED_DIR / "feature_spec.json", "w") as f:
    json.dump({
        "feature_cols_all": feature_cols_all,
        "feature_cols_no_weather": feature_cols_no_weather,
        "target_cols": target_cols,
        "pollutants": POLL_COLS,
        "weather": WEATHER_COLS
    }, f, indent=2)

# Verifikasi output
print("=== FEATURE ENGINEERING & SPLIT SELESAI ===")
print(f"Train supervised : X={X_train_scaled.shape}, Y={Y_train_scaled.shape} "
      f"({train_sup['target_date'].min().date()} s.d. {train_sup['target_date'].max().date()})")
print(f"Test supervised  : X={X_test_scaled.shape}, Y={Y_test_scaled.shape} "
      f"({test_sup['target_date'].min().date()} s.d. {test_sup['target_date'].max().date()})")
print(f"Fitur penuh      : {len(feature_cols_all)} kolom | Tanpa cuaca (ablasi): {len(feature_cols_no_weather)} kolom")
print(f"Sisa missing     : Train={X_train_scaled.isna().sum().sum()}, Test={X_test_scaled.isna().sum().sum()}")