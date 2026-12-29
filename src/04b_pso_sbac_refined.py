from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import wilcoxon

# =========================================================================
# 1. SETUP PATH & MUAT ARTEFAK DATA
# =========================================================================
BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

X_train = pd.read_csv(PROCESSED_DIR / "X_train_scaled.csv").values
X_test = pd.read_csv(PROCESSED_DIR / "X_test_scaled.csv").values
Y_train_scaled = pd.read_csv(PROCESSED_DIR / "Y_train_scaled.csv").values
Y_test_scaled = pd.read_csv(PROCESSED_DIR / "Y_test_scaled.csv").values

test_unscaled = pd.read_csv(PROCESSED_DIR / "test_supervised_unscaled.csv")
scalers = joblib.load(PROCESSED_DIR / "scalers.joblib")
scaler_Y = scalers["scaler_Y"]

with open(PROCESSED_DIR / "feature_spec.json", "r") as f:
    spec = json.load(f)

POLL_COLS = spec["pollutants"]
TARGET_COLS = spec["target_cols"]
N_TARGETS = len(POLL_COLS)

Y_true_orig = test_unscaled[TARGET_COLS].values
Y_prev_orig = test_unscaled[[f"{p}_t" for p in POLL_COLS]].values

# =========================================================================
# 2. EXPANDING-WINDOW TIME-SERIES CV (MIN TRAIN = 277 HARI, 4 FOLD x 70 HARI)
# =========================================================================
# Menghindari bias sampel kecil di fold awal serta mencakup kedua siklus musim
n_tr = len(X_train)  # 557 hari
val_size = 70
n_folds = 4
CV_SPLITS = []
for f_i in range(n_folds):
    val_end = n_tr - (n_folds - 1 - f_i) * val_size
    val_start = val_end - val_size
    tr_idx = np.arange(0, val_start)
    val_idx = np.arange(val_start, val_end)
    CV_SPLITS.append((tr_idx, val_idx))

# =========================================================================
# 3. RUANG PENCARIAN KONTINU 3-DIMENSI (SHARED MT-SVR: log10(C), log10(gamma), epsilon)
# =========================================================================
DIM = 3
LB = np.array([-1.0, -3.5, 0.005], dtype=float)   # C >= 0.1, gamma >= 0.000316, eps >= 0.005
UB = np.array([2.0,  0.0,  0.150], dtype=float)   # C <= 100, gamma <= 1.0,      eps <= 0.15
V_MAX = 0.2 * (UB - LB)

def evaluate_particle(pos: np.ndarray) -> float:
    """Fitness = rata-rata CV RMSE (skala [0,1]) across 4 expanding folds & 6 targets."""
    C_val = 10.0 ** pos[0]
    gamma_val = 10.0 ** pos[1]
    eps_val = pos[2]

    fold_errs = []
    for tr_idx, val_idx in CV_SPLITS:
        model = MultiOutputRegressor(SVR(kernel="rbf", C=C_val, gamma=gamma_val, epsilon=eps_val))
        model.fit(X_train[tr_idx], Y_train_scaled[tr_idx])
        pred = model.predict(X_train[val_idx])
        # Rata-rata RMSE across 6 target pada fold ini
        per_target_rmse = np.sqrt(np.mean((Y_train_scaled[val_idx] - pred) ** 2, axis=0))
        fold_errs.append(np.mean(per_target_rmse))
    return float(np.mean(fold_errs))

def evaluate_swarm(positions: np.ndarray) -> np.ndarray:
    return np.array(
        Parallel(n_jobs=-1)(delayed(evaluate_particle)(pos) for pos in positions),
        dtype=float
    )

# =========================================================================
# 4. PSO STANDAR vs PSO-SBAC (CHAOTIC INITIALIZATION + SIGMOID ACCELERATION)
# =========================================================================
def logistic_chaotic_init(n_particles: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.uniform(0.05, 0.95, size=(n_particles, dim))
    for fixed in (0.25, 0.50, 0.75):
        z = np.where(np.isclose(z, fixed, atol=1e-4), z + 0.013, z)
    for _ in range(15):
        z = 4.0 * z * (1.0 - z)
    return LB + z * (UB - LB)

def run_pso(variant: str, n_particles: int = 30, max_iter: int = 50, seed: int = 42):
    rng = np.random.default_rng(seed)

    if variant == "PSO-SBAC":
        X = logistic_chaotic_init(n_particles, DIM, rng)
    else:
        X = rng.uniform(LB, UB, size=(n_particles, DIM))

    V = rng.uniform(-V_MAX, V_MAX, size=(n_particles, DIM))
    fitness = evaluate_swarm(X)

    pbest_X = X.copy()
    pbest_fit = fitness.copy()
    g_idx = int(np.argmin(pbest_fit))
    gbest_X = pbest_X[g_idx].copy()
    gbest_fit = float(pbest_fit[g_idx])

    history = [gbest_fit]

    w_max, w_min = 0.9, 0.4
    c1_init, c1_final = 2.5, 0.5
    c2_init, c2_final = 0.5, 2.5
    k_sig = 10.0

    for t in range(1, max_iter + 1):
        ratio = t / max_iter
        w = w_max - (w_max - w_min) * ratio

        if variant == "PSO-STD":
            c1, c2 = 2.0, 2.0
        elif variant == "PSO-SBAC":
            sig = 1.0 / (1.0 + np.exp(-k_sig * (ratio - 0.5)))
            c1 = c1_init + (c1_final - c1_init) * sig
            c2 = c2_init + (c2_final - c2_init) * sig
        else:
            raise ValueError(f"Unknown variant: {variant}")

        r1 = rng.random((n_particles, DIM))
        r2 = rng.random((n_particles, DIM))

        V = w * V + c1 * r1 * (pbest_X - X) + c2 * r2 * (gbest_X - X)
        V = np.clip(V, -V_MAX, V_MAX)
        X = np.clip(X + V, LB, UB)

        fitness = evaluate_swarm(X)
        improved = fitness < pbest_fit
        pbest_X[improved] = X[improved]
        pbest_fit[improved] = fitness[improved]

        g_idx = int(np.argmin(pbest_fit))
        if pbest_fit[g_idx] < gbest_fit:
            gbest_fit = float(pbest_fit[g_idx])
            gbest_X = pbest_X[g_idx].copy()

        history.append(gbest_fit)

    return gbest_X, gbest_fit, np.array(history)

def predict_with_params(pos: np.ndarray) -> np.ndarray:
    C_val = 10.0 ** pos[0]
    gamma_val = 10.0 ** pos[1]
    eps_val = pos[2]
    model = MultiOutputRegressor(SVR(kernel="rbf", C=C_val, gamma=gamma_val, epsilon=eps_val))
    model.fit(X_train, Y_train_scaled)
    preds_scaled = model.predict(X_test)
    return scaler_Y.inverse_transform(preds_scaled)

def evaluate_test_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prev: np.ndarray, model_name: str) -> pd.DataFrame:
    rows = []
    for idx, pol in enumerate(POLL_COLS):
        yt, yp, y0 = y_true[:, idx], y_pred[:, idx], y_prev[:, idx]
        rmse = np.sqrt(mean_squared_error(yt, yp))
        mae = mean_absolute_error(yt, yp)
        mape = np.mean(np.abs((yt - yp) / np.clip(yt, 1e-8, None))) * 100.0
        r2 = r2_score(yt, yp)
        da = np.mean(np.sign(yt - y0) == np.sign(yp - y0)) * 100.0
        rows.append({
            "Model": model_name, "Parameter": pol.upper(),
            "RMSE": rmse, "MAE": mae, "MAPE (%)": mape, "R2": r2, "DA (%)": da
        })
    df_res = pd.DataFrame(rows)
    avg_row = pd.DataFrame([{
        "Model": model_name, "Parameter": "RATA-RATA",
        "RMSE": df_res["RMSE"].mean(), "MAE": df_res["MAE"].mean(),
        "MAPE (%)": df_res["MAPE (%)"].mean(), "R2": df_res["R2"].mean(),
        "DA (%)": df_res["DA (%)"].mean()
    }])
    return pd.concat([df_res, avg_row], ignore_index=True)

# =========================================================================
# 5. EKSPERIMEN 10 INDEPENDENT RUNS (3D SHARED MT-SVR)
# =========================================================================
N_RUNS = 10
N_PARTICLES = 30
MAX_ITER = 50
SEEDS = [101 + i * 17 for i in range(N_RUNS)]

runs_summary = []
conv_curves = {"PSO-STD": [], "PSO-SBAC": []}
best_overall = {}

for variant in ["PSO-STD", "PSO-SBAC"]:
    print(f"\n=== MENJALANKAN {variant} 3D-SHARED ({N_RUNS} RUNS x {N_PARTICLES} PARTIKEL x {MAX_ITER} ITERASI) ===")
    best_run_fit = np.inf
    best_run_pos = None

    for r_i, sd in enumerate(SEEDS):
        t0 = time.time()
        g_pos, g_fit, hist = run_pso(variant, n_particles=N_PARTICLES, max_iter=MAX_ITER, seed=sd)
        elapsed = time.time() - t0

        y_pred_test = predict_with_params(g_pos)
        df_m = evaluate_test_metrics(Y_true_orig, y_pred_test, Y_prev_orig, variant)
        avg_m = df_m[df_m["Parameter"] == "RATA-RATA"].iloc[0]

        runs_summary.append({
            "Variant": variant, "Run": r_i + 1, "Seed": sd,
            "CV_Fitness": g_fit,
            "C": 10.0 ** g_pos[0], "gamma": 10.0 ** g_pos[1], "epsilon": g_pos[2],
            "Test_RMSE": avg_m["RMSE"], "Test_MAE": avg_m["MAE"],
            "Test_MAPE": avg_m["MAPE (%)"], "Test_R2": avg_m["R2"],
            "Test_DA": avg_m["DA (%)"], "Runtime_sec": elapsed
        })
        conv_curves[variant].append(hist)

        if g_fit < best_run_fit:
            best_run_fit = g_fit
            best_run_pos = g_pos.copy()

        print(f"  Run {r_i+1:02d} (seed={sd}) | CV_RMSE={g_fit:.5f} | "
              f"C={10**g_pos[0]:6.2f}, g={10**g_pos[1]:.5f}, eps={g_pos[2]:.4f} | "
              f"Test_RMSE={avg_m['RMSE']:.4f} | Test_R2={avg_m['R2']:.4f} | {elapsed:.1f}s")

    best_overall[variant] = (best_run_pos, best_run_fit)

df_runs = pd.DataFrame(runs_summary)
df_runs.to_csv(RESULTS_DIR / "04b_pso_3d_multirun_stability.csv", index=False)

conv_df = pd.DataFrame({
    "Iterasi": np.arange(MAX_ITER + 1),
    "PSO_STD_Mean": np.mean(conv_curves["PSO-STD"], axis=0),
    "PSO_STD_Std": np.std(conv_curves["PSO-STD"], axis=0),
    "PSO_SBAC_Mean": np.mean(conv_curves["PSO-SBAC"], axis=0),
    "PSO_SBAC_Std": np.std(conv_curves["PSO-SBAC"], axis=0),
})
conv_df.to_csv(RESULTS_DIR / "04b_pso_3d_convergence_curves.csv", index=False)

std_runs = df_runs[df_runs["Variant"] == "PSO-STD"].sort_values("Run")
sbac_runs = df_runs[df_runs["Variant"] == "PSO-SBAC"].sort_values("Run")
w_cv_stat, w_cv_p = wilcoxon(sbac_runs["CV_Fitness"].values, std_runs["CV_Fitness"].values)
w_te_stat, w_te_p = wilcoxon(sbac_runs["Test_RMSE"].values, std_runs["Test_RMSE"].values)

detail_tables = []
decoded_params = {}
preds_df = pd.read_csv(RESULTS_DIR / "03_baseline_test_predictions.csv")

for variant, col_tag in [("PSO-STD", "mtsvr_pso_std"), ("PSO-SBAC", "mtsvr_pso_sbac")]:
    pos_best, fit_best = best_overall[variant]
    y_pred_best = predict_with_params(pos_best)
    detail_tables.append(evaluate_test_metrics(Y_true_orig, y_pred_best, Y_prev_orig, f"MT-SVR + {variant}"))

    decoded_params[variant] = {
        "best_cv_fitness": fit_best,
        "shared_params": {
            "C": round(float(10.0 ** pos_best[0]), 6),
            "gamma": round(float(10.0 ** pos_best[1]), 6),
            "epsilon": round(float(pos_best[2]), 6)
        }
    }
    for j, pol in enumerate(POLL_COLS):
        preds_df[f"{pol}_{col_tag}"] = y_pred_best[:, j]

df_detail_all = pd.concat(detail_tables, ignore_index=True)
df_detail_all.to_csv(RESULTS_DIR / "04b_pso_3d_best_test_metrics.csv", index=False)
preds_df.to_csv(RESULTS_DIR / "04b_all_models_test_predictions.csv", index=False)

with open(RESULTS_DIR / "04b_pso_3d_best_hyperparams.json", "w") as f:
    json.dump({
        "wilcoxon_cv_fitness": {"stat": float(w_cv_stat), "p_value": float(w_cv_p)},
        "wilcoxon_test_rmse": {"stat": float(w_te_stat), "p_value": float(w_te_p)},
        "hyperparameters": decoded_params
    }, f, indent=2)

print("\n=== STABILITAS 10 RUNS 3D-SHARED (MEAN ± STD) ===")
stab = df_runs.groupby("Variant")[["CV_Fitness", "Test_RMSE", "Test_MAE", "Test_MAPE", "Test_R2", "Test_DA"]].agg(["mean", "std"])
print(stab.to_string(float_format=lambda x: f"{x:.4f}"))
print(f"\nWilcoxon Signed-Rank Test (PSO-SBAC vs PSO-STD): CV_Fitness p={w_cv_p:.5f} | Test_RMSE p={w_te_p:.5f}")

print("\n=== RINCIAN PER PARAMETER: MT-SVR + PSO-SBAC 3D-SHARED (BEST RUN) ===")
sbac_detail = df_detail_all[df_detail_all["Model"] == "MT-SVR + PSO-SBAC"].drop(columns=["Model"])
print(sbac_detail.to_string(index=False, float_format=lambda x: f"{x:.4f}"))