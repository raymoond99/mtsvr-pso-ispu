import os
os.environ["PYTHONWARNINGS"] = "ignore"

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, f1_score, precision_recall_fscore_support
)

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# =========================================================================
# KONFIGURASI PIPELINE SCOPUS Q3 (SKENARIO 5: DYNAMIC SPATIAL + RESIDUAL)
# =========================================================================
BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RAW_DIR = BASE_DIR / "data" / "raw"
WEATHER_DIR = RAW_DIR / "weather_multistation"
OUT_DIR = BASE_DIR / "results" / "multistation_scopus"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STATIONS = ["DKI1", "DKI2", "DKI3", "DKI4", "DKI5"]
POLL_COLS = ["pm10", "pm25", "so2", "co", "o3", "no2"]

N_RUNS = 10
SEEDS = [101 + i * 17 for i in range(N_RUNS)]
N_PARTICLES = 25
MAX_ITER = 40

DIM = 3
LB = np.array([-1.0, -3.5, 0.005], dtype=float)
UB = np.array([2.0,  0.0,  0.150], dtype=float)
V_MAX = 0.2 * (UB - LB)


# =========================================================================
# 1. PEMUATAN DATA MENTAH & REKAYASA FITUR SPASIAL-TEMPORAL DINAMIS
# =========================================================================
def load_raw_ispu_all_stations() -> pd.DataFrame:
    candidates = [
        p for p in RAW_DIR.glob("*")
        if p.is_file() and p.suffix.lower() in {".xlsx", ".xls"}
        and not p.name.startswith("~$")
    ]
    if not candidates:
        raise FileNotFoundError(f"File dataset ISPU (.xlsx/.xls) tidak ditemukan di {RAW_DIR}")

    frames = []
    for fp in sorted(candidates):
        print(f"Membaca file Excel ISPU: {fp.name}", flush=True)
        xl = pd.ExcelFile(fp)
        for sh in xl.sheet_names:
            sub = xl.parse(sh)
            sub.columns = [str(c).strip().lower().replace(".", "").replace(" ", "_") for c in sub.columns]
            sub = sub.loc[:, ~sub.columns.duplicated()]
            frames.append(sub)

    df = pd.concat(frames, ignore_index=True)

    dt_series = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    if "periode_data" in df.columns and "tanggal" in df.columns:
        per_num = pd.to_numeric(df["periode_data"], errors="coerce")
        day_num = pd.to_numeric(df["tanggal"], errors="coerce")
        m = per_num.notna() & day_num.between(1, 31)
        ym_str = per_num.loc[m].round().astype("Int64").astype(str)
        idx_ym6 = ym_str.index[ym_str.str.len() == 6]
        if len(idx_ym6) > 0:
            s_comb = (
                ym_str.loc[idx_ym6]
                + "-"
                + day_num.loc[idx_ym6].round().astype(int).astype(str).str.zfill(2)
            )
            dt_series.loc[idx_ym6] = pd.to_datetime(s_comb, format="%Y%m-%d", errors="coerce")

    if dt_series.notna().sum() < 100:
        date_col = next(c for c in df.columns if "tanggal" in c or "date" in c)
        dt_series = pd.to_datetime(df[date_col], errors="coerce")

    df["tanggal_dt"] = pd.to_datetime(dt_series, errors="coerce")
    df = df.dropna(subset=["tanggal_dt"]).copy()
    df["tanggal"] = df["tanggal_dt"].dt.normalize()
    df["tgl_key"] = df["tanggal"].dt.strftime("%Y-%m-%d")

    st_col = next(c for c in df.columns if "stasiun" in c or "lokasi" in c)
    df["stasiun_kode"] = (
        df[st_col].astype(str).str.upper().str.extract(r"(DKI\s*[1-5])")[0]
        .str.replace(r"\s+", "", regex=True)
    )
    df = df[df["stasiun_kode"].isin(STATIONS)].copy()

    col_candidates = {
        "pm10": ["pm10", "pm_10", "pm_sepuluh"],
        "pm25": ["pm25", "pm2_5", "pm_25", "pm_duakomalima"],
        "so2": ["so2", "so_2", "sulfur_dioksida"],
        "co": ["co", "karbon_monoksida"],
        "o3": ["o3", "o_3", "ozon"],
        "no2": ["no2", "no_2", "nitrogen_dioksida"],
    }
    rename_dict = {}
    for target_col, aliases in col_candidates.items():
        if target_col in df.columns:
            continue
        matched = next((a for a in aliases if a in df.columns), None) or next(
            (c for c in df.columns if any(a in c for a in aliases)), None
        )
        rename_dict[matched] = target_col

    df = df.rename(columns=rename_dict)
    df = df.loc[:, ~df.columns.duplicated()]

    for p in POLL_COLS:
        df[p] = pd.to_numeric(df[p], errors="coerce")
        df.loc[df[p] <= 0, p] = np.nan

    df = (
        df.sort_values(["stasiun_kode", "tanggal"])
        .drop_duplicates(subset=["stasiun_kode", "tgl_key"], keep="last")
        .reset_index(drop=True)
    )
    return df[["tanggal", "tgl_key", "stasiun_kode"] + POLL_COLS]


def build_wide_pollutants(raw_ispu: pd.DataFrame, full_dates: pd.DataFrame) -> pd.DataFrame:
    wide = full_dates[["tanggal", "tgl_key"]].copy()
    for st in STATIONS:
        sub = full_dates[["tgl_key"]].merge(
            raw_ispu[raw_ispu["stasiun_kode"] == st][["tgl_key"] + POLL_COLS],
            on="tgl_key", how="left"
        )
        for p in POLL_COLS:
            wide[f"{st}_{p}"] = sub[p].values
    return wide


def build_station_features(raw_ispu: pd.DataFrame, wide_raw: pd.DataFrame, st_code: str, full_dates: pd.DataFrame):
    df_st = raw_ispu[raw_ispu["stasiun_kode"] == st_code][["tgl_key"] + POLL_COLS]
    df_w = pd.read_csv(WEATHER_DIR / f"weather_{st_code.lower()}.csv")
    df_w["tgl_key"] = pd.to_datetime(df_w["tanggal"]).dt.strftime("%Y-%m-%d")
    weather_cols = [c for c in df_w.columns if c not in {"tanggal", "tgl_key", "stasiun"}]

    df_raw = (
        full_dates[["tanggal", "tgl_key"]]
        .merge(df_st, on="tgl_key", how="left")
        .merge(df_w[["tgl_key"] + weather_cols], on="tgl_key", how="left")
    )
    obs_mask_raw = df_raw[POLL_COLS].notna().values

    num_cols = POLL_COLS + weather_cols
    df = df_raw.copy()
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    split_raw_idx = int(len(df) * 0.80)
    train_medians = df.iloc[:split_raw_idx][num_cols].median().fillna(0.0)
    df[num_cols] = df[num_cols].ffill(limit=3).fillna(train_medians).bfill().fillna(0.0)

    feat = pd.DataFrame({"tanggal": df["tanggal"]})
    other_sts = [o for o in STATIONS if o != st_code]

    for p in POLL_COLS:
        # Fitur temporal lokal (murni masa lalu t-1 ke belakang)
        feat[f"{p}_lag1"] = df[p].shift(1).bfill().fillna(0.0)
        feat[f"{p}_lag2"] = df[p].shift(2).bfill().fillna(0.0)
        feat[f"{p}_roll3_l1"] = df[p].shift(1).rolling(3, min_periods=1).mean().bfill().fillna(0.0)
        feat[f"{p}_roll7_l1"] = df[p].shift(1).rolling(7, min_periods=1).mean().bfill().fillna(0.0)
        feat[f"{p}_ema3_l1"] = df[p].shift(1).ewm(span=3, adjust=False).mean().bfill().fillna(0.0)

        # Rata-rata dinamis 4 stasiun tetangga yang aktif pada hari-t
        neigh_mat = wide_raw[[f"{o}_{p}" for o in other_sts]].copy()
        city_mean_t = neigh_mat.mean(axis=1)
        city_med = city_mean_t.iloc[:split_raw_idx].median()
        if pd.isna(city_med):
            city_med = 0.0
        city_mean_filled = city_mean_t.ffill(limit=3).fillna(city_med).bfill().fillna(0.0)

        feat[f"city_mean_{p}_t"] = city_mean_filled
        feat[f"city_diff_{p}_t"] = (city_mean_filled - city_mean_filled.shift(1)).fillna(0.0)

        # Imputasi spasial dinamis berbasis rasio train untuk tetangga yang mati (>2 hari)
        for o in other_sts:
            s_o = wide_raw[f"{o}_{p}"].copy()
            med_o = s_o.iloc[:split_raw_idx].median()
            if pd.isna(med_o):
                med_o = 0.0
            mean_o_tr = s_o.iloc[:split_raw_idx].mean()
            mean_c_tr = city_mean_t.iloc[:split_raw_idx].mean()
            ratio = (mean_o_tr + 1e-6) / (mean_c_tr + 1e-6) if (pd.notna(mean_o_tr) and pd.notna(mean_c_tr)) else 1.0
            feat[f"sp_{o}_{p}_t"] = s_o.ffill(limit=2).fillna(city_mean_filled * ratio).fillna(med_o).bfill().fillna(0.0)

    for w in weather_cols:
        feat[w] = df[w].fillna(0.0)

    dow = df["tanggal"].dt.dayofweek
    doy = df["tanggal"].dt.dayofyear
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feat["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    target_cols = [f"{p}_target" for p in POLL_COLS]
    prev_cols = [f"{p}_prev" for p in POLL_COLS]
    for p in POLL_COLS:
        feat[f"{p}_target"] = df[p]
        feat[f"{p}_prev"] = df[p].shift(1).bfill().fillna(0.0)

    obs_mask = obs_mask_raw[1:]
    feat = feat.iloc[1:].reset_index(drop=True)
    feature_cols = [c for c in feat.columns if c not in (["tanggal"] + target_cols + prev_cols)]
    return feat, feature_cols, target_cols, prev_cols, obs_mask


# =========================================================================
# 2. METRIK REGRESI (OBSERVED-ONLY MASKED) & KLASIFIKASI ISPU
# =========================================================================
def compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prev: np.ndarray, obs_mask: np.ndarray):
    rmses, maes, mapes, r2s, das = [], [], [], [], []
    for j in range(len(POLL_COLS)):
        ok = obs_mask[:, j]
        if ok.sum() < 5:
            ok = np.ones(len(y_true), dtype=bool)
        yt, yp, y0 = y_true[ok, j], y_pred[ok, j], y_prev[ok, j]
        rmses.append(np.sqrt(mean_squared_error(yt, yp)))
        maes.append(mean_absolute_error(yt, yp))
        mapes.append(np.mean(np.abs((yt - yp) / np.clip(yt, 1e-8, None))) * 100.0)
        r2s.append(r2_score(yt, yp))
        das.append(np.mean(np.sign(yt - y0) == np.sign(yp - y0)) * 100.0)

    valid_flat = obs_mask.ravel()
    pooled_r2 = float(r2_score(y_true.ravel()[valid_flat], y_pred.ravel()[valid_flat]))
    row_ok = obs_mask.all(axis=1)
    vw_r2 = (
        float(r2_score(y_true[row_ok], y_pred[row_ok], multioutput="variance_weighted"))
        if row_ok.sum() >= 10 else float(np.mean(r2s))
    )

    return {
        "RMSE": float(np.mean(rmses)),
        "MAE": float(np.mean(maes)),
        "MAPE (%)": float(np.mean(mapes)),
        "R2": float(np.mean(r2s)),
        "VW_R2": vw_r2,
        "Pooled_R2": pooled_r2,
        "DA (%)": float(np.mean(das)),
        "PM25_RMSE": float(rmses[1]),
        "PM25_R2": float(r2s[1]),
        "PM10_R2": float(r2s[0]),
        "SO2_R2": float(r2s[2]),
        "CO_R2": float(r2s[3]),
        "O3_R2": float(r2s[4]),
        "NO2_R2": float(r2s[5]),
    }


CAT_ORDER = ["BAIK", "SEDANG", "TIDAK SEHAT"]


def map_ispu_cat(vals: np.ndarray, unhealthy_thresh: float = 100.0):
    return np.array([
        "BAIK" if v <= 50.0 else ("SEDANG" if v <= unhealthy_thresh else "TIDAK SEHAT")
        for v in vals
    ])


def compute_cls_metrics(y_true_mat: np.ndarray, y_pred_mat: np.ndarray, unhealthy_thresh: float = 100.0):
    c_true = map_ispu_cat(np.max(y_true_mat, axis=1), unhealthy_thresh=100.0)
    c_pred = map_ispu_cat(np.max(y_pred_mat, axis=1), unhealthy_thresh=unhealthy_thresh)
    acc = accuracy_score(c_true, c_pred) * 100.0
    macro_f1 = f1_score(c_true, c_pred, labels=CAT_ORDER, average="macro", zero_division=0) * 100.0
    _, rec, f1c, _ = precision_recall_fscore_support(c_true, c_pred, labels=CAT_ORDER, zero_division=0)
    return {
        "Accuracy (%)": float(acc),
        "Macro_F1 (%)": float(macro_f1),
        "Recall_TidakSehat (%)": float(rec[2] * 100.0),
        "F1_TidakSehat (%)": float(f1c[2] * 100.0),
    }


# =========================================================================
# 3. PRECOMPUTED KERNEL + PER-TARGET PSO-STD vs PSO-SBAC (CEPAT & BERSIH)
# =========================================================================
def make_expanding_splits(n_tr: int, val_size: int = 70, n_folds: int = 4):
    splits = []
    for f_i in range(n_folds):
        val_end = n_tr - (n_folds - 1 - f_i) * val_size
        val_start = val_end - val_size
        splits.append((np.arange(0, val_start), np.arange(val_start, val_end)))
    return splits


def precompute_sq_dists(X_tr: np.ndarray, cv_splits):
    fold_cache = []
    for tr_i, va_i in cv_splits:
        X_f_tr, X_f_va = X_tr[tr_i], X_tr[va_i]
        sq_tr = np.sum(X_f_tr ** 2, axis=1, keepdims=True)
        d2_tr = np.maximum(sq_tr + sq_tr.T - 2.0 * (X_f_tr @ X_f_tr.T), 0.0)
        sq_va = np.sum(X_f_va ** 2, axis=1, keepdims=True)
        d2_va = np.maximum(sq_va + sq_tr.T - 2.0 * (X_f_va @ X_f_tr.T), 0.0)
        fold_cache.append((tr_i, va_i, d2_tr, d2_va))
    return fold_cache


def eval_particle_single_target(pos, fold_cache, y_tr_1d):
    C_val, g_val, eps_val = 10.0 ** pos[0], 10.0 ** pos[1], pos[2]
    fold_errs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_i, va_i, d2_tr, d2_va in fold_cache:
            K_tr = np.exp(-g_val * d2_tr)
            K_va = np.exp(-g_val * d2_va)
            svr = SVR(kernel="precomputed", C=C_val, epsilon=eps_val, tol=1e-2, cache_size=500, max_iter=5000)
            svr.fit(K_tr, y_tr_1d[tr_i])
            pred = svr.predict(K_va)
            fold_errs.append(np.sqrt(np.mean((y_tr_1d[va_i] - pred) ** 2)))
    return float(np.mean(fold_errs))


def logistic_chaotic_init(n_particles: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.uniform(0.05, 0.95, size=(n_particles, dim))
    for fixed in (0.25, 0.50, 0.75):
        z = np.where(np.isclose(z, fixed, atol=1e-4), z + 0.013, z)
    for _ in range(15):
        z = 4.0 * z * (1.0 - z)
    return LB + z * (UB - LB)


def run_single_pso_target(variant: str, fold_cache, y_tr_1d: np.ndarray, n_particles: int, max_iter: int, seed: int):
    rng = np.random.default_rng(seed)
    X = logistic_chaotic_init(n_particles, DIM, rng) if variant == "PSO-SBAC" else rng.uniform(LB, UB, (n_particles, DIM))
    V = rng.uniform(-V_MAX, V_MAX, (n_particles, DIM))
    fit = np.array([eval_particle_single_target(p, fold_cache, y_tr_1d) for p in X], dtype=float)

    pbest_X, pbest_fit = X.copy(), fit.copy()
    g_idx = int(np.argmin(pbest_fit))
    gbest_X, gbest_fit = pbest_X[g_idx].copy(), float(pbest_fit[g_idx])

    for t in range(1, max_iter + 1):
        ratio = t / max_iter
        w = 0.9 - 0.5 * ratio
        if variant == "PSO-STD":
            c1, c2 = 2.0, 2.0
        else:
            sig = 1.0 / (1.0 + np.exp(-10.0 * (ratio - 0.5)))
            c1, c2 = 2.5 - 2.0 * sig, 0.5 + 2.0 * sig

        r1, r2 = rng.random((n_particles, DIM)), rng.random((n_particles, DIM))
        V = np.clip(w * V + c1 * r1 * (pbest_X - X) + c2 * r2 * (gbest_X - X), -V_MAX, V_MAX)
        X = np.clip(X + V, LB, UB)

        fit = np.array([eval_particle_single_target(p, fold_cache, y_tr_1d) for p in X], dtype=float)
        imp = fit < pbest_fit
        pbest_X[imp], pbest_fit[imp] = X[imp], fit[imp]
        g_idx = int(np.argmin(pbest_fit))
        if pbest_fit[g_idx] < gbest_fit:
            gbest_fit, gbest_X = float(pbest_fit[g_idx]), pbest_X[g_idx].copy()

    return gbest_X, gbest_fit


def run_single_pso_all_targets(variant: str, fold_cache, Y_tr_sc: np.ndarray, n_particles: int, max_iter: int, seed: int):
    warnings.simplefilter("ignore")
    n_targets = Y_tr_sc.shape[1]
    pos_mat = np.zeros((n_targets, DIM), dtype=float)
    fit_vec = np.zeros(n_targets, dtype=float)
    for j in range(n_targets):
        g_pos, g_fit = run_single_pso_target(
            variant, fold_cache, Y_tr_sc[:, j], n_particles, max_iter, seed + j * 1009
        )
        pos_mat[j] = g_pos
        fit_vec[j] = g_fit
    return pos_mat, float(np.mean(fit_vec))


def fit_predict_per_target_svr(pos_mat: np.ndarray, X_tr: np.ndarray, Y_tr_delta_sc: np.ndarray,
                               X_te: np.ndarray, scaler_Y: MinMaxScaler, Y_te_prev: np.ndarray):
    n_targets = Y_tr_delta_sc.shape[1]
    Y_pred_delta_sc = np.zeros((len(X_te), n_targets), dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for j in range(n_targets):
            C_j, g_j, eps_j = 10.0 ** pos_mat[j, 0], 10.0 ** pos_mat[j, 1], pos_mat[j, 2]
            svr = SVR(kernel="rbf", C=C_j, gamma=g_j, epsilon=eps_j, tol=1e-3, max_iter=30000)
            svr.fit(X_tr, Y_tr_delta_sc[:, j])
            Y_pred_delta_sc[:, j] = svr.predict(X_te)
    return scaler_Y.inverse_transform(Y_pred_delta_sc) + Y_te_prev


def run_grid_search_per_target(fold_cache, X_tr: np.ndarray, Y_tr_delta_sc: np.ndarray):
    warnings.simplefilter("ignore")
    g_scale = float(1.0 / (X_tr.shape[1] * max(float(X_tr.var()), 1e-8)))
    grid = list(ParameterGrid({
        "C": [0.1, 1.0, 10.0, 50.0, 100.0],
        "gamma": [g_scale, 0.0005, 0.001, 0.005, 0.01, 0.05],
        "epsilon": [0.01, 0.05, 0.1],
    }))

    def solve_target(j: int):
        warnings.simplefilter("ignore")
        y_j = Y_tr_delta_sc[:, j]
        best_err, best_pos = np.inf, None
        for p in grid:
            pos = np.array([np.log10(p["C"]), np.log10(p["gamma"]), p["epsilon"]], dtype=float)
            err = eval_particle_single_target(pos, fold_cache, y_j)
            if err < best_err:
                best_err, best_pos = err, pos
        return best_pos

    best_positions = Parallel(n_jobs=-1)(delayed(solve_target)(j) for j in range(Y_tr_delta_sc.shape[1]))
    return np.vstack(best_positions)


def calibrate_unhealthy_threshold_residual(pos_mat: np.ndarray, X_tr: np.ndarray, Y_tr_delta_sc: np.ndarray,
                                           Y_tr_orig: np.ndarray, Y_tr_prev: np.ndarray,
                                           scaler_Y: MinMaxScaler, cv_splits):
    oof_preds, oof_trues = [], []
    for tr_i, va_i in cv_splits:
        pr_orig = fit_predict_per_target_svr(
            pos_mat, X_tr[tr_i], Y_tr_delta_sc[tr_i], X_tr[va_i], scaler_Y, Y_tr_prev[va_i]
        )
        oof_preds.append(np.max(pr_orig, axis=1))
        oof_trues.append(np.max(Y_tr_orig[va_i], axis=1))

    y_p = np.concatenate(oof_preds)
    y_t = map_ispu_cat(np.concatenate(oof_trues), unhealthy_thresh=100.0)
    best_th, best_score = 100.0, -1.0
    # Rentang kalibrasi konservatif [90, 100] agar presisi tetap terjaga
    for th in np.arange(90.0, 101.0, 1.0):
        score = f1_score(y_t, map_ispu_cat(y_p, float(th)), labels=CAT_ORDER, average="macro", zero_division=0)
        if score > best_score:
            best_score, best_th = score, float(th)
    return best_th


# =========================================================================
# 4. EKSEKUSI LINTAS 5 STASIUN (DKI1 s.d. DKI5)
# =========================================================================
if __name__ == "__main__":
    t_global = time.time()
    raw_ispu = load_raw_ispu_all_stations()
    dates = pd.date_range(raw_ispu["tanggal"].min(), raw_ispu["tanggal"].max(), freq="D")
    full_dates = pd.DataFrame({"tanggal": dates, "tgl_key": dates.strftime("%Y-%m-%d")})
    wide_raw = build_wide_pollutants(raw_ispu, full_dates)

    print(
        f"Data ISPU valid: {len(raw_ispu)} baris | Rentang: {full_dates['tgl_key'].min()} s.d. {full_dates['tgl_key'].max()}",
        flush=True,
    )
    print(
        f"Konfigurasi: Dynamic Spatial + Residual Target (y_t - y_t-1) | Per-Target PSO ({N_PARTICLES}p x {MAX_ITER}it x {N_RUNS} runs)",
        flush=True,
    )

    all_reg_rows, all_cls_rows, all_runs_rows, all_best_params = [], [], [], []
    model_names = [
        "Persistence",
        "MT-SVR Default",
        "MT-SVR Grid Search",
        "MT-Random Forest",
        "MT-XGBoost",
        "MT-SVR + PSO-STD",
        "MT-SVR + PSO-SBAC",
    ]

    for st in STATIONS:
        t_st = time.time()
        print(f"\n==================== MEMPROSES STASIUN {st} ====================", flush=True)
        feat, fcols, tcols, pcols, obs_mask = build_station_features(raw_ispu, wide_raw, st, full_dates)

        n_tr = int(len(feat) * 0.80)
        X_tr_raw = feat.iloc[:n_tr][fcols].values
        X_te_raw = feat.iloc[n_tr:][fcols].values
        Y_tr_orig = feat.iloc[:n_tr][tcols].values
        Y_te_orig = feat.iloc[n_tr:][tcols].values
        Y_tr_prev = feat.iloc[:n_tr][pcols].values
        Y_te_prev = feat.iloc[n_tr:][pcols].values
        m_te = obs_mask[n_tr:]

        # Target residual (Delta = y_t - y_{t-1}) untuk menetralkan sensor drift
        Y_tr_delta = Y_tr_orig - Y_tr_prev

        sx, sy = MinMaxScaler(), MinMaxScaler()
        X_tr = sx.fit_transform(X_tr_raw)
        X_te = sx.transform(X_te_raw)
        Y_tr_delta_sc = sy.fit_transform(Y_tr_delta)

        cv_splits = make_expanding_splits(len(X_tr), val_size=70, n_folds=4)
        fold_cache = precompute_sq_dists(X_tr, cv_splits)

        preds = {}

        # 1. Persistence (Delta = 0)
        preds["Persistence"] = Y_te_prev.copy()

        # 2. MT-SVR Default (pada target residual agar adil)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m_def = MultiOutputRegressor(SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.1, max_iter=30000)).fit(X_tr, Y_tr_delta_sc)
            preds["MT-SVR Default"] = sy.inverse_transform(m_def.predict(X_te)) + Y_te_prev

        # 3. MT-SVR Grid Search (Per-Target, Precomputed Kernel)
        best_gs_pos = run_grid_search_per_target(fold_cache, X_tr, Y_tr_delta_sc)
        preds["MT-SVR Grid Search"] = fit_predict_per_target_svr(best_gs_pos, X_tr, Y_tr_delta_sc, X_te, sy, Y_te_prev)

        # 4. MT-Random Forest (pada target residual)
        m_rf = MultiOutputRegressor(RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)).fit(X_tr, Y_tr_delta_sc)
        preds["MT-Random Forest"] = sy.inverse_transform(m_rf.predict(X_te)) + Y_te_prev

        # 5. MT-XGBoost (pada target residual)
        base_gb = (
            XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbosity=0)
            if HAS_XGB else
            HistGradientBoostingRegressor(max_iter=200, max_depth=5, learning_rate=0.05, random_state=42)
        )
        m_gb = MultiOutputRegressor(base_gb).fit(X_tr, Y_tr_delta_sc)
        preds["MT-XGBoost"] = sy.inverse_transform(m_gb.predict(X_te)) + Y_te_prev

        # 6 & 7. Per-Target PSO-STD vs PSO-SBAC (10 Independent Runs Paralel)
        best_sbac_pos = None
        for variant, label in [("PSO-STD", "MT-SVR + PSO-STD"), ("PSO-SBAC", "MT-SVR + PSO-SBAC")]:
            run_results = Parallel(n_jobs=-1)(
                delayed(run_single_pso_all_targets)(variant, fold_cache, Y_tr_delta_sc, N_PARTICLES, MAX_ITER, sd)
                for sd in SEEDS
            )
            best_fit, best_pos_mat = np.inf, None
            for r_i, (sd, (pos_mat, mean_cv_fit)) in enumerate(zip(SEEDS, run_results)):
                y_pr_tmp = fit_predict_per_target_svr(pos_mat, X_tr, Y_tr_delta_sc, X_te, sy, Y_te_prev)
                rm_tmp = compute_reg_metrics(Y_te_orig, y_pr_tmp, Y_te_prev, m_te)
                # Simpan hyperparameter PM2.5 (index 1) agar kompatibel penuh dengan skrip 08
                all_runs_rows.append({
                    "Stasiun": st, "Variant": variant, "Run": r_i + 1, "Seed": sd,
                    "CV_Fitness": mean_cv_fit, "Test_RMSE": rm_tmp["RMSE"], "Test_R2": rm_tmp["R2"],
                    "C": 10.0 ** pos_mat[1, 0], "gamma": 10.0 ** pos_mat[1, 1], "epsilon": pos_mat[1, 2],
                })
                if mean_cv_fit < best_fit:
                    best_fit, best_pos_mat = mean_cv_fit, pos_mat.copy()

            preds[label] = fit_predict_per_target_svr(best_pos_mat, X_tr, Y_tr_delta_sc, X_te, sy, Y_te_prev)
            if variant == "PSO-SBAC":
                best_sbac_pos = best_pos_mat.copy()
                for j, p_name in enumerate(POLL_COLS):
                    all_best_params.append({
                        "Stasiun": st, "Polutan": p_name.upper(),
                        "C": 10.0 ** best_sbac_pos[j, 0],
                        "gamma": 10.0 ** best_sbac_pos[j, 1],
                        "epsilon": best_sbac_pos[j, 2],
                    })

        # Kalibrasi OOF konservatif [90, 100] pada MT-SVR + PSO-SBAC
        cal_thresh = calibrate_unhealthy_threshold_residual(
            best_sbac_pos, X_tr, Y_tr_delta_sc, Y_tr_orig, Y_tr_prev, sy, cv_splits
        )

        # Evaluasi akhir semua model
        for m_name in model_names:
            Y_pr = preds[m_name]
            rm = compute_reg_metrics(Y_te_orig, Y_pr, Y_te_prev, m_te)
            rm["Stasiun"], rm["Model"] = st, m_name
            all_reg_rows.append(rm)

            cm_std = compute_cls_metrics(Y_te_orig, Y_pr, unhealthy_thresh=100.0)
            cm_std["Stasiun"], cm_std["Model"], cm_std["Threshold_Mode"] = st, m_name, "Baku (100)"
            all_cls_rows.append(cm_std)

            if m_name == "MT-SVR + PSO-SBAC":
                cm_cal = compute_cls_metrics(Y_te_orig, Y_pr, unhealthy_thresh=cal_thresh)
                cm_cal["Stasiun"] = st
                cm_cal["Model"] = f"MT-SVR + PSO-SBAC (Calibrated={cal_thresh:.0f})"
                cm_cal["Threshold_Mode"] = f"Terkalibrasi ({cal_thresh:.0f})"
                all_cls_rows.append(cm_cal)

        # Simpan bertahap tiap stasiun selesai
        pd.DataFrame(all_reg_rows).to_csv(OUT_DIR / "scopus_multistation_regression.csv", index=False)
        pd.DataFrame(all_cls_rows).to_csv(OUT_DIR / "scopus_multistation_classification.csv", index=False)
        pd.DataFrame(all_runs_rows).to_csv(OUT_DIR / "scopus_multistation_pso_runs.csv", index=False)
        pd.DataFrame(all_best_params).to_csv(OUT_DIR / "scopus_multistation_best_params_per_target.csv", index=False)

        r_sbac = [r for r in all_reg_rows if r["Stasiun"] == st and r["Model"] == "MT-SVR + PSO-SBAC"][0]
        print(
            f"Selesai {st} ({time.time() - t_st:.1f}s) | RMSE={r_sbac['RMSE']:.4f} "
            f"| MeanR2={r_sbac['R2']:.4f} | VW_R2={r_sbac['VW_R2']:.4f} | PM25_R2={r_sbac['PM25_R2']:.4f} "
            f"| [PM10:{r_sbac['PM10_R2']:.2f} SO2:{r_sbac['SO2_R2']:.2f} CO:{r_sbac['CO_R2']:.2f} O3:{r_sbac['O3_R2']:.2f} NO2:{r_sbac['NO2_R2']:.2f}]",
            flush=True,
        )

    print(f"\nSELESAI SEMUA 5 STASIUN DALAM {(time.time() - t_global) / 60:.2f} MENIT!", flush=True)