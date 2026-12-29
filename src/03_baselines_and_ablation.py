from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 1. Setup path & muat artefak prapemrosesan
BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

X_train = pd.read_csv(PROCESSED_DIR / "X_train_scaled.csv")
X_test = pd.read_csv(PROCESSED_DIR / "X_test_scaled.csv")
Y_train_scaled = pd.read_csv(PROCESSED_DIR / "Y_train_scaled.csv")
Y_test_scaled = pd.read_csv(PROCESSED_DIR / "Y_test_scaled.csv")

train_unscaled = pd.read_csv(PROCESSED_DIR / "train_supervised_unscaled.csv")
test_unscaled = pd.read_csv(PROCESSED_DIR / "test_supervised_unscaled.csv")

scalers = joblib.load(PROCESSED_DIR / "scalers.joblib")
scaler_Y = scalers["scaler_Y"]

with open(PROCESSED_DIR / "feature_spec.json", "r") as f:
    spec = json.load(f)

POLL_COLS = spec["pollutants"]
TARGET_COLS = spec["target_cols"]
FEATS_ALL = spec["feature_cols_all"]
FEATS_NO_WEATHER = spec["feature_cols_no_weather"]

Y_true_orig = test_unscaled[TARGET_COLS].values
Y_prev_orig = test_unscaled[[f"{p}_t" for p in POLL_COLS]].values  # nilai hari t untuk Persistence & DA

# 2. Fungsi evaluasi metrik lengkap (skala asli ISPU)
def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prev: np.ndarray, model_name: str) -> pd.DataFrame:
    rows = []
    for idx, pol in enumerate(POLL_COLS):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        y0 = y_prev[:, idx]

        rmse = np.sqrt(mean_squared_error(yt, yp))
        mae = mean_absolute_error(yt, yp)
        mape = np.mean(np.abs((yt - yp) / np.clip(yt, 1e-8, None))) * 100.0
        r2 = r2_score(yt, yp)

        # Directional Accuracy (DA): ketepatan arah naik/turun dibanding hari t
        actual_dir = np.sign(yt - y0)
        pred_dir = np.sign(yp - y0)
        da = np.mean(actual_dir == pred_dir) * 100.0

        rows.append({
            "Model": model_name,
            "Parameter": pol.upper(),
            "RMSE": rmse,
            "MAE": mae,
            "MAPE (%)": mape,
            "R2": r2,
            "DA (%)": da
        })

    df_res = pd.DataFrame(rows)
    avg_row = pd.DataFrame([{
        "Model": model_name,
        "Parameter": "RATA-RATA",
        "RMSE": df_res["RMSE"].mean(),
        "MAE": df_res["MAE"].mean(),
        "MAPE (%)": df_res["MAPE (%)"].mean(),
        "R2": df_res["R2"].mean(),
        "DA (%)": df_res["DA (%)"].mean()
    }])
    return pd.concat([df_res, avg_row], ignore_index=True)

all_results = []
predictions_store = {"target_date": test_unscaled["target_date"]}

# =========================================================================
# MODEL 1: Persistence (Naive: Y_{t+1} = Y_t)
# =========================================================================
y_pred_persist = Y_prev_orig.copy()
all_results.append(evaluate_predictions(Y_true_orig, y_pred_persist, Y_prev_orig, "Persistence (Naive)"))

# =========================================================================
# MODEL 2: MT-SVR Default / Statis (31 Fitur Penuh)
# =========================================================================
svr_default = MultiOutputRegressor(SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1))
svr_default.fit(X_train[FEATS_ALL], Y_train_scaled.values)
y_pred_def_scaled = svr_default.predict(X_test[FEATS_ALL])
y_pred_def = scaler_Y.inverse_transform(y_pred_def_scaled)
all_results.append(evaluate_predictions(Y_true_orig, y_pred_def, Y_prev_orig, "MT-SVR Default (31 Fitur)"))

# =========================================================================
# MODEL 3: Studi Ablasi — MT-SVR Default Tanpa Meteorologi (23 Fitur)
# =========================================================================
svr_no_weather = MultiOutputRegressor(SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1))
svr_no_weather.fit(X_train[FEATS_NO_WEATHER], Y_train_scaled.values)
y_pred_nw_scaled = svr_no_weather.predict(X_test[FEATS_NO_WEATHER])
y_pred_nw = scaler_Y.inverse_transform(y_pred_nw_scaled)
all_results.append(evaluate_predictions(Y_true_orig, y_pred_nw, Y_prev_orig, "MT-SVR Default (23 Fitur - Tanpa Cuaca)"))

# =========================================================================
# MODEL 4: MT-SVR + Grid Search (TimeSeriesSplit 5-Fold, 31 Fitur Penuh)
# =========================================================================
t0 = time.time()
tscv = TimeSeriesSplit(n_splits=5)
param_grid = {
    "estimator__C": [0.1, 1.0, 10.0, 50.0, 100.0],
    "estimator__gamma": ["scale", 0.001, 0.01, 0.1, 1.0],
    "estimator__epsilon": [0.01, 0.05, 0.1]
}

grid_search = GridSearchCV(
    estimator=MultiOutputRegressor(SVR(kernel="rbf")),
    param_grid=param_grid,
    cv=tscv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)
grid_search.fit(X_train[FEATS_ALL], Y_train_scaled.values)
gs_time = time.time() - t0

y_pred_gs_scaled = grid_search.predict(X_test[FEATS_ALL])
y_pred_gs = scaler_Y.inverse_transform(y_pred_gs_scaled)
all_results.append(evaluate_predictions(Y_true_orig, y_pred_gs, Y_prev_orig, "MT-SVR Grid Search (31 Fitur)"))

# =========================================================================
# MODEL 5: Studi Ablasi — MT-SVR Grid Search Tanpa Meteorologi (23 Fitur)
# =========================================================================
grid_search_nw = GridSearchCV(
    estimator=MultiOutputRegressor(SVR(kernel="rbf")),
    param_grid=param_grid,
    cv=tscv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)
grid_search_nw.fit(X_train[FEATS_NO_WEATHER], Y_train_scaled.values)
y_pred_gs_nw_scaled = grid_search_nw.predict(X_test[FEATS_NO_WEATHER])
y_pred_gs_nw = scaler_Y.inverse_transform(y_pred_gs_nw_scaled)
all_results.append(evaluate_predictions(Y_true_orig, y_pred_gs_nw, Y_prev_orig, "MT-SVR Grid Search (23 Fitur - Tanpa Cuaca)"))

# Gabungkan & simpan hasil
df_summary = pd.concat(all_results, ignore_index=True)
df_summary.to_csv(RESULTS_DIR / "03_baseline_ablation_metrics.csv", index=False)

# Simpan prediksi test untuk perbandingan dengan PSO-SBAC nanti
for idx, pol in enumerate(POLL_COLS):
    predictions_store[f"{pol}_true"] = Y_true_orig[:, idx]
    predictions_store[f"{pol}_persist"] = y_pred_persist[:, idx]
    predictions_store[f"{pol}_svr_default"] = y_pred_def[:, idx]
    predictions_store[f"{pol}_svr_gridsearch"] = y_pred_gs[:, idx]
pd.DataFrame(predictions_store).to_csv(RESULTS_DIR / "03_baseline_test_predictions.csv", index=False)

with open(RESULTS_DIR / "03_gridsearch_best_params.json", "w") as f:
    json.dump({
        "best_params_full_31": grid_search.best_params_,
        "best_cv_neg_rmse_full_31": float(grid_search.best_score_),
        "runtime_sec_full_31": round(gs_time, 2),
        "best_params_no_weather_23": grid_search_nw.best_params_,
        "best_cv_neg_rmse_no_weather_23": float(grid_search_nw.best_score_)
    }, f, indent=2)

# Cetak ringkasan utama ke terminal
print("=== RINGKASAN RATA-RATA KINERJA BASELINE & ABLASI (TEST SET) ===")
avg_only = df_summary[df_summary["Parameter"] == "RATA-RATA"].drop(columns=["Parameter"])
print(avg_only.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print(f"\nBest Params Grid Search (31 Fitur) : {grid_search.best_params_} (waktu: {gs_time:.2f} dtk)")
print(f"Best Params Grid Search (23 Fitur) : {grid_search_nw.best_params_}")
print("\n=== RINCIAN PER PARAMETER: MT-SVR GRID SEARCH (31 FITUR) ===")
gs_detail = df_summary[df_summary["Model"] == "MT-SVR Grid Search (31 Fitur)"].drop(columns=["Model"])
print(gs_detail.to_string(index=False, float_format=lambda x: f"{x:.4f}"))