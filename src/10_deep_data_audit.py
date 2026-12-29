from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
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
    frames = []
    for fp in sorted(candidates):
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
        rename_dict[matched] = target_col
    df = df.rename(columns=rename_dict)
    df = df.loc[:, ~df.columns.duplicated()]

    for p in POLL_COLS:
        df[p] = pd.to_numeric(df[p], errors="coerce")
        df.loc[df[p] <= 0, p] = np.nan

    return (
        df.sort_values(["stasiun_kode", "tanggal"])
        .drop_duplicates(subset=["stasiun_kode", "tgl_key"], keep="last")
        .reset_index(drop=True)
    )[["tanggal", "tgl_key", "stasiun_kode"] + POLL_COLS]


def audit_raw_data(raw_ispu: pd.DataFrame, full_dates: pd.DataFrame):
    print("\n" + "=" * 90)
    print("BAGIAN 1: AUDIT DATA MENTAH (MISSING, FLATLINE >=4 HARI, DRIFT TRAIN vs TEST)")
    print("=" * 90)
    rows = []
    for st in STATIONS:
        sub = full_dates[["tgl_key"]].merge(
            raw_ispu[raw_ispu["stasiun_kode"] == st][["tgl_key"] + POLL_COLS],
            on="tgl_key", how="left"
        )
        n_tr = int(len(sub) * 0.80)
        for p in POLL_COLS:
            s = sub[p]
            s_tr, s_te = s.iloc[:n_tr], s.iloc[n_tr:]
            # Hitung hari sensor macet (nilai sama persis >= 4 hari berturut-turut)
            same = (s == s.shift(1)) & s.notna()
            run_id = (~same).cumsum()
            run_lens = same.groupby(run_id).sum()
            max_flat = int(run_lens.max() + 1) if len(run_lens) > 0 and run_lens.max() > 0 else 1
            flat_days = int(run_lens[run_lens >= 3].sum())

            mu_tr, mu_te = s_tr.mean(), s_te.mean()
            shift_pct = ((mu_te - mu_tr) / (mu_tr + 1e-8)) * 100.0
            ac1_te = s_te.autocorr(lag=1)
            rows.append({
                "St": st, "Pol": p.upper(),
                "Miss_Tr": int(s_tr.isna().sum()),
                "Miss_Te": int(s_te.isna().sum()),
                "MaxFlat": max_flat,
                "FlatDays": flat_days,
                "Mean_Tr": round(mu_tr, 1),
                "Mean_Te": round(mu_te, 1),
                "Shift(%)": round(shift_pct, 1),
                "Std_Tr": round(s_tr.std(), 1),
                "Std_Te": round(s_te.std(), 1),
                "AC1_Te": round(ac1_te, 2) if pd.notna(ac1_te) else np.nan,
            })
    df_aud = pd.DataFrame(rows)
    # Tampilkan yang bermasalah (Miss_Te >= 5 atau MaxFlat >= 4 atau |Shift| >= 20%)
    flagged = df_aud[(df_aud["Miss_Te"] >= 5) | (df_aud["MaxFlat"] >= 4) | (df_aud["Shift(%)"].abs() >= 20.0)]
    print("Temuan Anomali / Drift Signifikan:")
    print(flagged.to_string(index=False))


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


def build_station_dataset(raw_ispu: pd.DataFrame, wide_raw: pd.DataFrame, st_code: str,
                          full_dates: pd.DataFrame, dynamic_spatial: bool = False):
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
        feat[f"{p}_lag1"] = df[p].shift(1).bfill().fillna(0.0)
        feat[f"{p}_lag2"] = df[p].shift(2).bfill().fillna(0.0)
        feat[f"{p}_roll3_l1"] = df[p].shift(1).rolling(3, min_periods=1).mean().bfill().fillna(0.0)

        # Rata-rata dinamis 4 stasiun tetangga yang AKTIF pada hari-t (zero leakage)
        neigh_mat = wide_raw[[f"{o}_{p}" for o in other_sts]].copy()
        city_mean_t = neigh_mat.mean(axis=1)
        city_med = city_mean_t.iloc[:split_raw_idx].median()
        city_mean_filled = city_mean_t.ffill(limit=3).fillna(city_med).bfill().fillna(0.0)

        if dynamic_spatial:
            feat[f"{p}_roll7_l1"] = df[p].shift(1).rolling(7, min_periods=1).mean().bfill().fillna(0.0)
            feat[f"{p}_ema3_l1"] = df[p].shift(1).ewm(span=3, adjust=False).mean().bfill().fillna(0.0)
            feat[f"city_mean_{p}_t"] = city_mean_filled
            feat[f"city_diff_{p}_t"] = (city_mean_filled - city_mean_filled.shift(1)).fillna(0.0)

        for o in other_sts:
            s_o = wide_raw[f"{o}_{p}"].copy()
            med_o = s_o.iloc[:split_raw_idx].median()
            if pd.isna(med_o):
                med_o = 0.0
            if dynamic_spatial:
                # Jika sensor tetangga mati (>3 hari), pakai rata-rata stasiun tetangga aktif hari itu
                # disesuaikan skala rasio rata-rata train (bebas leakage)
                ratio = (s_o.iloc[:split_raw_idx].mean() + 1e-6) / (city_mean_t.iloc[:split_raw_idx].mean() + 1e-6)
                s_fill = s_o.ffill(limit=2).fillna(city_mean_filled * ratio).fillna(med_o).bfill().fillna(0.0)
                feat[f"sp_{o}_{p}_t"] = s_fill
            else:
                feat[f"sp_{o}_{p}_t"] = s_o.ffill(limit=3).fillna(med_o).bfill().fillna(0.0)

    for w in weather_cols:
        feat[w] = df[w].fillna(0.0)

    dow, doy = df["tanggal"].dt.dayofweek, df["tanggal"].dt.dayofyear
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    feat["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    feat["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    target_cols = [f"{p}_target" for p in POLL_COLS]
    base_cols = [f"{p}_base" for p in POLL_COLS]
    for p in POLL_COLS:
        feat[f"{p}_target"] = df[p]
        feat[f"{p}_base"] = df[p].shift(1).bfill().fillna(0.0)

    obs_mask = obs_mask_raw[1:]
    feat = feat.iloc[1:].reset_index(drop=True)
    fcols = [c for c in feat.columns if c not in (["tanggal"] + target_cols + base_cols)]
    return feat, fcols, target_cols, base_cols, weather_cols, obs_mask


def get_focused_cols(fcols: list[str], p: str, weather_cols: list[str]) -> list[int]:
    # Pasangan kimia/fisika atmosfer yang saling terkait
    coupled = {
        "pm10": ["pm10", "pm25"],
        "pm25": ["pm25", "pm10", "co"],
        "so2": ["so2"],
        "co": ["co", "no2", "pm25"],
        "o3": ["o3", "no2"],
        "no2": ["no2", "co", "o3"],
    }
    keep_polls = coupled[p]
    cal_cols = {"dow_sin", "dow_cos", "doy_sin", "doy_cos"}
    idx = []
    for i, c in enumerate(fcols):
        if c in weather_cols or c in cal_cols:
            idx.append(i)
        elif any((f"_{kp}_" in c) or c.startswith(f"{kp}_") for kp in keep_polls):
            idx.append(i)
    return idx


def fit_eval_svr(X_tr, y_tr, X_te, grid, per_target=True):
    iv = int(len(X_tr) * 0.78)
    if not per_target:
        m = SVR(kernel="rbf", C=10.0, gamma=0.005, epsilon=0.02, max_iter=20000).fit(X_tr, y_tr)
        val_err = float(np.mean((y_tr[iv:] - SVR(kernel="rbf", C=10.0, gamma=0.005, epsilon=0.02, max_iter=20000).fit(X_tr[:iv], y_tr[:iv]).predict(X_tr[iv:])) ** 2))
        return m.predict(X_te), val_err

    best_err, best_p = 1e9, grid[0]
    for C, g, ep in grid:
        m = SVR(kernel="rbf", C=C, gamma=g, epsilon=ep, max_iter=20000).fit(X_tr[:iv], y_tr[:iv])
        err = float(np.mean((y_tr[iv:] - m.predict(X_tr[iv:])) ** 2))
        if err < best_err:
            best_err, best_p = err, (C, g, ep)
    C, g, ep = best_p
    m_full = SVR(kernel="rbf", C=C, gamma=g, epsilon=ep, max_iter=20000).fit(X_tr, y_tr)
    return m_full.predict(X_te), best_err


def eval_experiment(name: str, datasets: dict, per_target=True, mode="direct_full", clip_train=False):
    # Grid khusus untuk MinMaxScaler [0, 1]
    grid = [
        (1.0, 0.05, 0.02), (2.0, 0.02, 0.02), (5.0, 0.01, 0.02), (5.0, 0.05, 0.02),
        (10.0, 0.005, 0.02), (10.0, 0.02, 0.01), (30.0, 0.005, 0.01),
        (50.0, 0.002, 0.01), (100.0, 0.001, 0.01), (100.0, 0.0005, 0.005),
    ]
    st_r2, st_pm25, st_rmse, st_vw = [], [], [], []
    per_poll = {p: [] for p in POLL_COLS}

    for st in STATIONS:
        feat, fcols, tcols, bcols, wcols, obs_mask = datasets[st]
        n_tr = int(len(feat) * 0.80)
        X_tr_raw = feat.iloc[:n_tr][fcols].values.copy()
        X_te_raw = feat.iloc[n_tr:][fcols].values.copy()
        Y_tr_orig = feat.iloc[:n_tr][tcols].values.copy()
        Y_te_orig = feat.iloc[n_tr:][tcols].values.copy()
        B_tr = feat.iloc[:n_tr][bcols].values.copy()
        B_te = feat.iloc[n_tr:][bcols].values.copy()
        m_te = obs_mask[n_tr:]

        if clip_train:
            for j in range(6):
                lo, hi = np.quantile(Y_tr_orig[:, j], [0.005, 0.995])
                Y_tr_orig[:, j] = np.clip(Y_tr_orig[:, j], lo, hi)

        sx = MinMaxScaler()
        X_tr = sx.fit_transform(X_tr_raw)
        X_te = sx.transform(X_te_raw)

        Y_pred = np.zeros_like(Y_te_orig)

        for j, p in enumerate(POLL_COLS):
            idx_full = np.arange(X_tr.shape[1])
            idx_foc = np.array(get_focused_cols(fcols, p, wcols))

            # Helper untuk 1 kandidat (direct vs delta, full vs focused)
            def run_candidate(use_delta: bool, idx_cols):
                y_fit_tr = (Y_tr_orig[:, j] - B_tr[:, j]) if use_delta else Y_tr_orig[:, j]
                sy_j = MinMaxScaler()
                y_sc = sy_j.fit_transform(y_fit_tr.reshape(-1, 1)).ravel()
                pred_sc, val_mse_sc = fit_eval_svr(X_tr[:, idx_cols], y_sc, X_te[:, idx_cols], grid, per_target=per_target)
                pred_fit = sy_j.inverse_transform(pred_sc.reshape(-1, 1)).ravel()
                pred_orig = (pred_fit + B_te[:, j]) if use_delta else pred_fit
                # Ubah val_mse ke skala asli supaya perbandingan Direct vs Delta adil!
                scale_range = float(sy_j.data_range_[0]) if sy_j.data_range_[0] > 0 else 1.0
                val_rmse_orig = float(np.sqrt(val_mse_sc) * scale_range)
                return pred_orig, val_rmse_orig

            if mode == "direct_full":
                Y_pred[:, j], _ = run_candidate(False, idx_full)
            elif mode == "direct_focused":
                Y_pred[:, j], _ = run_candidate(False, idx_foc)
            elif mode == "delta_full":
                Y_pred[:, j], _ = run_candidate(True, idx_full)
            elif mode == "delta_focused":
                Y_pred[:, j], _ = run_candidate(True, idx_foc)
            elif mode == "hybrid_auto":
                cands = [
                    run_candidate(False, idx_full),
                    run_candidate(False, idx_foc),
                    run_candidate(True, idx_full),
                    run_candidate(True, idx_foc),
                ]
                best_cand = min(cands, key=lambda x: x[1])
                Y_pred[:, j] = best_cand[0]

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
        f"{name:42s} | MeanR2={np.mean(st_r2):.4f} | VW_R2={np.mean(st_vw):.4f} "
        f"| PM2.5={np.mean(st_pm25):.4f} | RMSE={np.mean(st_rmse):.4f} | {p_str}",
        flush=True,
    )


if __name__ == "__main__":
    t0 = time.time()
    raw_ispu = load_raw_ispu_all_stations()
    dates = pd.date_range(raw_ispu["tanggal"].min(), raw_ispu["tanggal"].max(), freq="D")
    full_dates = pd.DataFrame({"tanggal": dates, "tgl_key": dates.strftime("%Y-%m-%d")})

    audit_raw_data(raw_ispu, full_dates)

    ds_base = {st: build_station_dataset(raw_ispu, build_wide_pollutants(raw_ispu, full_dates), st, full_dates, dynamic_spatial=False) for st in STATIONS}
    wide = build_wide_pollutants(raw_ispu, full_dates)
    ds_dyn = {st: build_station_dataset(raw_ispu, wide, st, full_dates, dynamic_spatial=True) for st in STATIONS}

    print("\n" + "=" * 90)
    print("BAGIAN 2: UJI CEPAT PERBAIKAN BERBASIS MinMaxScaler (ZERO DATA LEAKAGE)")
    print("=" * 90)
    eval_experiment("1. Baseline MinMax (Fixed 3D)", ds_base, per_target=False, mode="direct_full")
    eval_experiment("2. MinMax + Per-Target Tuning", ds_base, per_target=True, mode="direct_full")
    eval_experiment("3. 2 + Dynamic Spatial Impute + Roll7", ds_dyn, per_target=True, mode="direct_full")
    eval_experiment("4. 3 + Domain-Focused Features/Target", ds_dyn, per_target=True, mode="direct_focused")
    eval_experiment("5. 3 + Delta/Residual Target (y_t-y_t-1)", ds_dyn, per_target=True, mode="delta_full")
    eval_experiment("6. 3 + Delta + Domain-Focused Features", ds_dyn, per_target=True, mode="delta_focused")
    eval_experiment("7. Hybrid Auto-Select (Inner Val CV)", ds_dyn, per_target=True, mode="hybrid_auto", clip_train=True)
    print(f"\nSelesai dalam {time.time() - t0:.1f} detik!")