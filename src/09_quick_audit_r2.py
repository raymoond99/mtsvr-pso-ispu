from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RAW_DIR = BASE_DIR / "data" / "raw"
WEATHER_DIR = RAW_DIR / "weather_multistation"

STATIONS = ["DKI1", "DKI2", "DKI3", "DKI4", "DKI5"]
POLL_COLS = ["pm10", "pm25", "so2", "co", "o3", "no2"]


def load_raw_ispu_all_stations() -> pd.DataFrame:
    candidates = [
        p for p in RAW_DIR.glob("*")
        if p.is_file() and p.suffix.lower() in {".xlsx", ".xls"} and not p.name.startswith("~$")
    ]
    if not candidates:
        raise FileNotFoundError(f"Tidak ada file .xlsx/.xls di {RAW_DIR}")

    frames = []
    for fp in sorted(candidates):
        print(f"  Membaca Excel: {fp.name}", flush=True)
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
            s_comb = ym_str.loc[idx_ym6] + "-" + day_num.loc[idx_ym6].round().astype(int).astype(str).str.zfill(2)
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
        if matched is None:
            raise KeyError(f"Kolom {target_col} tidak ditemukan. Kolom tersedia: {list(df.columns)}")
        rename_dict[matched] = target_col
    df = df.rename(columns=rename_dict)
    df = df.loc[:, ~df.columns.duplicated()]

    for p in POLL_COLS:
        df[p] = pd.to_numeric(df[p], errors="coerce")
        df.loc[df[p] <= 0, p] = np.nan

    out = (
        df.sort_values(["stasiun_kode", "tanggal"])
        .drop_duplicates(subset=["stasiun_kode", "tgl_key"], keep="last")
        .reset_index(drop=True)
    )[["tanggal", "tgl_key", "stasiun_kode"] + POLL_COLS]

    print(
        f"  Data ISPU valid: {len(out)} baris | Rentang: {out['tgl_key'].min()} s.d. {out['tgl_key'].max()}",
        flush=True,
    )
    print(f"  Jumlah per stasiun: {out['stasiun_kode'].value_counts().sort_index().to_dict()}", flush=True)
    if len(out) == 0:
        raise ValueError("raw_ispu kosong! Cek format kolom tanggal/stasiun di file Excel.")
    return out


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


def build_station_data(raw_ispu: pd.DataFrame, wide_raw: pd.DataFrame, st_code: str, full_dates: pd.DataFrame):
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
    if obs_mask_raw.sum() == 0:
        raise ValueError(f"Merge gagal untuk {st_code}: 0 nilai polutan cocok dengan full_dates!")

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
        feat[f"{p}_lag1"] = df[p].shift(1).bfill().fillna(0.0)
        feat[f"{p}_lag2"] = df[p].shift(2).bfill().fillna(0.0)
        feat[f"{p}_roll3_l1"] = df[p].shift(1).rolling(3, min_periods=1).mean().bfill().fillna(0.0)
        for o in other_sts:
            s_o = wide_raw[f"{o}_{p}"].copy()
            med_o = s_o.iloc[:split_raw_idx].median()
            if pd.isna(med_o):
                med_o = 0.0
            feat[f"sp_{o}_{p}_t"] = s_o.ffill(limit=3).fillna(med_o).bfill().fillna(0.0)

    for w in weather_cols:
        feat[w] = df[w].fillna(0.0)

    dow, doy = df["tanggal"].dt.dayofweek, df["tanggal"].dt.dayofyear
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feat["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    target_cols = [f"{p}_target" for p in POLL_COLS]
    for p in POLL_COLS:
        feat[f"{p}_target"] = df[p]

    obs_mask = obs_mask_raw[1:]
    feat = feat.iloc[1:].reset_index(drop=True)
    fcols = [c for c in feat.columns if c not in (["tanggal"] + target_cols)]
    return feat, fcols, target_cols, obs_mask


def run_scenario(
    name: str,
    datasets: dict,
    scaler_type: str = "minmax",
    max_iter: int = 15000,
    clip_outliers: bool = False,
    per_target_tune: bool = False,
    top_k_features: int | None = None,
):
    grid = [
        (1.0, "scale", 0.05), (2.0, "scale", 0.02), (5.0, "scale", 0.02),
        (10.0, 0.01, 0.02), (10.0, 0.003, 0.02), (30.0, 0.003, 0.01),
        (50.0, 0.001, 0.01), (100.0, 0.0005, 0.01), (20.0, 0.01, 0.05),
    ]
    st_r2, st_pm25, st_rmse, st_vw = [], [], [], []
    per_poll = {p: [] for p in POLL_COLS}

    for st in STATIONS:
        feat, fcols, tcols, obs_mask = datasets[st]
        n_tr = int(len(feat) * 0.80)
        X_tr_raw = np.nan_to_num(feat.iloc[:n_tr][fcols].values.copy(), nan=0.0, posinf=0.0, neginf=0.0)
        X_te_raw = np.nan_to_num(feat.iloc[n_tr:][fcols].values.copy(), nan=0.0, posinf=0.0, neginf=0.0)
        Y_tr_raw = np.nan_to_num(feat.iloc[:n_tr][tcols].values.copy(), nan=0.0, posinf=0.0, neginf=0.0)
        Y_te_orig = np.nan_to_num(feat.iloc[n_tr:][tcols].values.copy(), nan=0.0, posinf=0.0, neginf=0.0)
        m_te = obs_mask[n_tr:]

        if clip_outliers:
            for j in range(6):
                lo, hi = np.quantile(Y_tr_raw[:, j], [0.005, 0.995])
                Y_tr_raw[:, j] = np.clip(Y_tr_raw[:, j], lo, hi)

        sx = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
        sy = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
        X_tr = sx.fit_transform(X_tr_raw)
        X_te = sx.transform(X_te_raw)
        Y_tr_sc = sy.fit_transform(Y_tr_raw)

        Y_pred_sc = np.zeros_like(Y_te_orig)
        iv = int(len(X_tr) * 0.80)

        for j in range(6):
            if top_k_features is not None and top_k_features < X_tr.shape[1]:
                y_j = Y_tr_sc[:, j]
                y_c = y_j - y_j.mean()
                x_c = X_tr - X_tr.mean(axis=0, keepdims=True)
                denom = (np.linalg.norm(x_c, axis=0) * np.linalg.norm(y_c)) + 1e-12
                corrs = np.abs((x_c.T @ y_c) / denom)
                idx_sel = np.argsort(corrs)[::-1][:top_k_features]
            else:
                idx_sel = np.arange(X_tr.shape[1])

            Xtr_j, Xte_j = X_tr[:, idx_sel], X_te[:, idx_sel]

            if per_target_tune:
                best_err, best_p = 1e9, grid[0]
                for C, g, ep in grid:
                    m = SVR(kernel="rbf", C=C, gamma=g, epsilon=ep, max_iter=max_iter)
                    m.fit(Xtr_j[:iv], Y_tr_sc[:iv, j])
                    err = np.mean((Y_tr_sc[iv:, j] - m.predict(Xtr_j[iv:])) ** 2)
                    if err < best_err:
                        best_err, best_p = err, (C, g, ep)
                C, g, ep = best_p
            else:
                C, g, ep = (10.0, 0.005, 0.02)

            m = SVR(kernel="rbf", C=C, gamma=g, epsilon=ep, max_iter=max_iter)
            m.fit(Xtr_j, Y_tr_sc[:, j])
            Y_pred_sc[:, j] = m.predict(Xte_j)

        Y_pred = sy.inverse_transform(Y_pred_sc)

        r2s, rmses = [], []
        for j, p in enumerate(POLL_COLS):
            ok = m_te[:, j]
            if ok.sum() < 5:
                ok = np.ones(len(Y_te_orig), dtype=bool)
            r2s.append(r2_score(Y_te_orig[ok, j], Y_pred[ok, j]))
            rmses.append(np.sqrt(mean_squared_error(Y_te_orig[ok, j], Y_pred[ok, j])))
            per_poll[p].append(r2s[-1])

        row_ok = m_te.all(axis=1)
        vw = r2_score(Y_te_orig[row_ok], Y_pred[row_ok], multioutput="variance_weighted") if row_ok.sum() >= 10 else float(np.mean(r2s))
        st_r2.append(np.mean(r2s))
        st_pm25.append(r2s[1])
        st_rmse.append(np.mean(rmses))
        st_vw.append(vw)

    p_str = " ".join(f"{p.upper()}:{np.mean(per_poll[p]):.2f}" for p in POLL_COLS)
    print(
        f"{name:38s} | MeanR2={np.mean(st_r2):.4f} | VW_R2={np.mean(st_vw):.4f} "
        f"| PM2.5={np.mean(st_pm25):.4f} | RMSE={np.mean(st_rmse):.4f} | {p_str}",
        flush=True,
    )


if __name__ == "__main__":
    t0 = time.time()
    print("Memuat dataset mentah...", flush=True)
    raw_ispu = load_raw_ispu_all_stations()

    dates = pd.date_range(raw_ispu["tanggal"].min(), raw_ispu["tanggal"].max(), freq="D")
    full_dates = pd.DataFrame({"tanggal": dates, "tgl_key": dates.strftime("%Y-%m-%d")})

    wide_raw = build_wide_pollutants(raw_ispu, full_dates)
    datasets = {st: build_station_data(raw_ispu, wide_raw, st, full_dates) for st in STATIONS}

    print("\n=== HASIL AUDIT CEPAT PENINGKATAN R2 (5 STASIUN DKI1-DKI5, CHRONO 80/20) ===")
    run_scenario("A. Baseline (MinMax, 3D, 15k)", datasets, "minmax", 15000, False, False, None)
    run_scenario("B. StandardScaler + Full Converge", datasets, "standard", -1, False, False, None)
    run_scenario("C. B + Train Outlier Clip (0.5-99.5%)", datasets, "standard", -1, True, False, None)
    run_scenario("D. C + Per-Target SVR Tuning", datasets, "standard", -1, True, True, None)
    run_scenario("E. D + Top-30 Corr Feature Selection", datasets, "standard", -1, True, True, 30)
    run_scenario("F. D + Top-20 Corr Feature Selection", datasets, "standard", -1, True, True, 20)
    run_scenario("G. D + Top-12 Corr Feature Selection", datasets, "standard", -1, True, True, 12)
    print(f"\nSelesai dalam {time.time() - t0:.1f} detik!")