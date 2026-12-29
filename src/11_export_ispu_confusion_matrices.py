import os
os.environ["PYTHONWARNINGS"] = "ignore"

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.metrics import (
    confusion_matrix, accuracy_score, f1_score, precision_recall_fscore_support
)

BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RAW_DIR = BASE_DIR / "data" / "raw"
WEATHER_DIR = RAW_DIR / "weather_multistation"
OUT_DIR = BASE_DIR / "results" / "multistation_scopus"

STATIONS = ["DKI1", "DKI2", "DKI3", "DKI4", "DKI5"]
POLL_COLS = ["pm10", "pm25", "so2", "co", "o3", "no2"]
CAT_ORDER = ["BAIK", "SEDANG", "TIDAK SEHAT"]

# Ambang kalibrasi OOF dari hasil Table 4B (resti_tables_summary.txt)
CAL_THRESH = {
    "DKI1": 99.0,
    "DKI2": 98.0,
    "DKI3": 95.0,
    "DKI4": 90.0,
    "DKI5": 98.0,
}


def parse_dates_robust(df: pd.DataFrame) -> pd.Series:
    dt_series = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")

    if "periode_data" in df.columns and "tanggal" in df.columns:
        per_clean = (
            df["periode_data"]
            .astype(str)
            .str.replace(r"\.0$", "", regex=True)
            .str.replace(r"[^0-9]", "", regex=True)
            .str.slice(0, 6)
        )
        day_num = pd.to_numeric(df["tanggal"], errors="coerce")
        m = (per_clean.str.len() == 6) & day_num.between(1, 31)
        if m.any():
            yyyy = per_clean.loc[m].str.slice(0, 4)
            mm = per_clean.loc[m].str.slice(4, 6)
            dd = day_num.loc[m].round().astype(int).astype(str).str.zfill(2)
            s_comb = yyyy + "-" + mm + "-" + dd
            dt_series.loc[m] = pd.to_datetime(s_comb, format="%Y-%m-%d", errors="coerce")

    # Fallback hanya untuk kolom tanggal asli (abaikan integer 1..31 agar tidak jadi 1970-01-01)
    if dt_series.notna().sum() < len(df):
        date_col = next((c for c in df.columns if "tanggal" in c or "date" in c), None)
        if date_col is not None:
            col_vals = df[date_col]
            if np.issubdtype(col_vals.dtype, np.datetime64):
                parsed = pd.to_datetime(col_vals, errors="coerce")
            else:
                num_check = pd.to_numeric(col_vals, errors="coerce")
                non_small_int = ~(num_check.notna() & num_check.between(1, 31))
                parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
                if non_small_int.any():
                    try:
                        parsed.loc[non_small_int] = pd.to_datetime(
                            col_vals.loc[non_small_int], errors="coerce", format="mixed"
                        )
                    except TypeError:
                        parsed.loc[non_small_int] = pd.to_datetime(
                            col_vals.loc[non_small_int], errors="coerce"
                        )
            dt_series = dt_series.fillna(parsed.where(parsed.dt.year >= 2000, pd.NaT))

    return dt_series


def load_raw_ispu_all_stations() -> pd.DataFrame:
    candidates = [
        p for p in RAW_DIR.glob("*")
        if p.is_file() and p.suffix.lower() in {".xlsx", ".xls"}
        and not p.name.startswith("~$")
    ]
    if not candidates:
        raise FileNotFoundError(f"Tidak ada file Excel ISPU (.xlsx/.xls) di {RAW_DIR}")

    frames = []
    for fp in sorted(candidates):
        print(f"Membaca Excel: {fp.name}", flush=True)
        xl = pd.ExcelFile(fp)
        for sh in xl.sheet_names:
            sub = xl.parse(sh)
            sub.columns = [str(c).strip().lower().replace(".", "").replace(" ", "_") for c in sub.columns]
            sub = sub.loc[:, ~sub.columns.duplicated()]
            print(f"  Sheet '{sh}': {len(sub)} baris", flush=True)
            frames.append(sub)
    df = pd.concat(frames, ignore_index=True)

    df["tanggal_dt"] = parse_dates_robust(df)
    df = df.dropna(subset=["tanggal_dt"]).copy()
    if df.empty:
        raise ValueError(
            "Gagal mem-parse tanggal ISPU. Kolom tersedia: " + str(list(df.columns))
        )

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
        if matched is not None:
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
    df_w["tgl_key"] = pd.to_datetime(df_w["tanggal"], errors="coerce").dt.strftime("%Y-%m-%d")
    df_w = df_w.dropna(subset=["tgl_key"]).drop_duplicates(subset=["tgl_key"], keep="last")
    weather_cols = [c for c in df_w.columns if c not in {"tanggal", "tgl_key", "stasiun"}]

    df_raw = (
        full_dates[["tanggal", "tgl_key"]]
        .merge(df_st, on="tgl_key", how="left")
        .merge(df_w[["tgl_key"] + weather_cols], on="tgl_key", how="left")
    )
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
        feat[f"{p}_roll7_l1"] = df[p].shift(1).rolling(7, min_periods=1).mean().bfill().fillna(0.0)
        feat[f"{p}_ema3_l1"] = df[p].shift(1).ewm(span=3, adjust=False).mean().bfill().fillna(0.0)

        neigh_mat = wide_raw[[f"{o}_{p}" for o in other_sts]].copy()
        city_mean_t = neigh_mat.mean(axis=1)
        city_med = city_mean_t.iloc[:split_raw_idx].median()
        if pd.isna(city_med):
            city_med = 0.0
        city_mean_filled = city_mean_t.ffill(limit=3).fillna(city_med).bfill().fillna(0.0)

        feat[f"city_mean_{p}_t"] = city_mean_filled
        feat[f"city_diff_{p}_t"] = (city_mean_filled - city_mean_filled.shift(1)).fillna(0.0)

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

    feat = feat.iloc[1:].reset_index(drop=True)
    feature_cols = [c for c in feat.columns if c not in (["tanggal"] + target_cols + prev_cols)]
    return feat, feature_cols, target_cols, prev_cols


def map_ispu_cat(vals: np.ndarray, unhealthy_thresh: float = 100.0):
    return np.array([
        "BAIK" if v <= 50.0 else ("SEDANG" if v <= unhealthy_thresh else "TIDAK SEHAT")
        for v in vals
    ])


def format_cm(cm: np.ndarray) -> str:
    df_cm = pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in CAT_ORDER],
        columns=[f"Pred_{c}" for c in CAT_ORDER],
    )
    return df_cm.to_string()


def format_per_class(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    prec, rec, f1c, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=CAT_ORDER, zero_division=0
    )
    df_cls = pd.DataFrame({
        "Class": CAT_ORDER,
        "Support": sup.astype(int),
        "Precision(%)": np.round(prec * 100.0, 2),
        "Recall(%)": np.round(rec * 100.0, 2),
        "F1(%)": np.round(f1c * 100.0, 2),
    })
    return df_cls.to_string(index=False)


if __name__ == "__main__":
    t0 = time.time()
    best_params = pd.read_csv(OUT_DIR / "scopus_multistation_best_params_per_target.csv")
    best_params["Stasiun"] = best_params["Stasiun"].astype(str).str.strip().str.upper()
    best_params["Polutan"] = best_params["Polutan"].astype(str).str.strip().str.upper()

    raw_ispu = load_raw_ispu_all_stations()
    dates = pd.date_range(raw_ispu["tanggal"].min(), raw_ispu["tanggal"].max(), freq="D")
    full_dates = pd.DataFrame({"tanggal": dates, "tgl_key": dates.strftime("%Y-%m-%d")})

    print(
        f"Total raw ISPU: {len(raw_ispu)} | Rentang: {full_dates['tgl_key'].min()} s.d. {full_dates['tgl_key'].max()} "
        f"| Total full_dates: {len(full_dates)}",
        flush=True,
    )
    print(f"Per stasiun: {raw_ispu['stasiun_kode'].value_counts().sort_index().to_dict()}", flush=True)

    if len(full_dates) < 30:
        raise ValueError(
            f"Rentang tanggal terlalu pendek ({len(full_dates)} hari). "
            f"Cek sample tanggal:\n{raw_ispu[['tanggal', 'tgl_key', 'stasiun_kode']].head(10)}"
        )

    wide_raw = build_wide_pollutants(raw_ispu, full_dates)

    lines = []
    lines.append("=" * 80)
    lines.append("ISPU TEST-SET SUPPORT COUNTS & FULL CONFUSION MATRICES (MT-SVR + PSO-SBAC)")
    lines.append("=" * 80)

    all_true_cats = []
    all_pred_std = []
    all_pred_cal = []
    support_rows = []

    for st in STATIONS:
        feat, fcols, tcols, pcols = build_station_features(raw_ispu, wide_raw, st, full_dates)
        n_tr = int(len(feat) * 0.80)
        X_tr_raw = feat.iloc[:n_tr][fcols].values
        X_te_raw = feat.iloc[n_tr:][fcols].values
        Y_tr_orig = feat.iloc[:n_tr][tcols].values
        Y_te_orig = feat.iloc[n_tr:][tcols].values
        Y_tr_prev = feat.iloc[:n_tr][pcols].values
        Y_te_prev = feat.iloc[n_tr:][pcols].values

        print(f"  {st}: feat={feat.shape}, n_tr={n_tr}, X_tr_raw={X_tr_raw.shape}, X_te_raw={X_te_raw.shape}", flush=True)
        if len(X_tr_raw) == 0 or len(X_te_raw) == 0:
            raise ValueError(f"Data train/test kosong untuk {st}: train={X_tr_raw.shape}, test={X_te_raw.shape}")

        sx, sy = MinMaxScaler(), MinMaxScaler()
        X_tr = sx.fit_transform(X_tr_raw)
        X_te = sx.transform(X_te_raw)
        Y_tr_delta_sc = sy.fit_transform(Y_tr_orig - Y_tr_prev)

        Y_pred_delta_sc = np.zeros((len(X_te), len(POLL_COLS)), dtype=float)
        for j, p_name in enumerate(POLL_COLS):
            row_p = best_params[
                (best_params["Stasiun"] == st) & (best_params["Polutan"] == p_name.upper())
            ].iloc[0]
            svr = SVR(
                kernel="rbf",
                C=float(row_p["C"]),
                gamma=float(row_p["gamma"]),
                epsilon=float(row_p["epsilon"]),
                tol=1e-3,
                max_iter=30000,
            )
            svr.fit(X_tr, Y_tr_delta_sc[:, j])
            Y_pred_delta_sc[:, j] = svr.predict(X_te)

        Y_pred = sy.inverse_transform(Y_pred_delta_sc) + Y_te_prev
        y_true_cat = map_ispu_cat(np.max(Y_te_orig, axis=1), 100.0)
        y_pred_std = map_ispu_cat(np.max(Y_pred, axis=1), 100.0)
        y_pred_cal = map_ispu_cat(np.max(Y_pred, axis=1), CAL_THRESH[st])

        all_true_cats.append(y_true_cat)
        all_pred_std.append(y_pred_std)
        all_pred_cal.append(y_pred_cal)

        counts = {c: int(np.sum(y_true_cat == c)) for c in CAT_ORDER}
        support_rows.append({"Stasiun": st, **counts, "Total": len(y_true_cat)})

        cm_std = confusion_matrix(y_true_cat, y_pred_std, labels=CAT_ORDER)
        cm_cal = confusion_matrix(y_true_cat, y_pred_cal, labels=CAT_ORDER)

        acc_std = accuracy_score(y_true_cat, y_pred_std) * 100.0
        f1_std = f1_score(y_true_cat, y_pred_std, labels=CAT_ORDER, average="macro", zero_division=0) * 100.0
        acc_cal = accuracy_score(y_true_cat, y_pred_cal) * 100.0
        f1_cal = f1_score(y_true_cat, y_pred_cal, labels=CAT_ORDER, average="macro", zero_division=0) * 100.0

        lines.append(f"\n--- {st} (Support: BAIK={counts['BAIK']}, SEDANG={counts['SEDANG']}, TIDAK SEHAT={counts['TIDAK SEHAT']}, Total={len(y_true_cat)}) ---")
        lines.append(f"[Standard Threshold = 100] Acc={acc_std:.2f}%, MacroF1={f1_std:.2f}%")
        lines.append(format_cm(cm_std))
        lines.append(format_per_class(y_true_cat, y_pred_std))
        lines.append(f"\n[OOF-Calibrated Threshold = {CAL_THRESH[st]:.0f}] Acc={acc_cal:.2f}%, MacroF1={f1_cal:.2f}%")
        lines.append(format_cm(cm_cal))
        lines.append(format_per_class(y_true_cat, y_pred_cal))

    df_sup = pd.DataFrame(support_rows)
    lines.append("\n" + "=" * 80)
    lines.append("SUMMARY: TEST-SET SUPPORT COUNTS PER STATION")
    lines.append("=" * 80)
    lines.append(df_sup.to_string(index=False))

    yt_all = np.concatenate(all_true_cats)
    yp_std_all = np.concatenate(all_pred_std)
    yp_cal_all = np.concatenate(all_pred_cal)

    lines.append("\n" + "=" * 80)
    lines.append(f"POOLED 5-STATION CONFUSION MATRIX (N = {len(yt_all)} STATION-DAYS)")
    lines.append("=" * 80)
    lines.append("[Standard Threshold = 100]")
    lines.append(format_cm(confusion_matrix(yt_all, yp_std_all, labels=CAT_ORDER)))
    lines.append(format_per_class(yt_all, yp_std_all))
    lines.append("\n[OOF-Calibrated Thresholds]")
    lines.append(format_cm(confusion_matrix(yt_all, yp_cal_all, labels=CAT_ORDER)))
    lines.append(format_per_class(yt_all, yp_cal_all))

    report = "\n".join(lines)
    print(report)
    out_file = OUT_DIR / "ispu_confusion_matrices_and_support.txt"
    out_file.write_text(report, encoding="utf-8")
    print(f"\nTersimpan di: {out_file} ({time.time() - t0:.1f} detik)")