from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================================================================
# 1. KONFIGURASI PATH & PEMUATAN HASIL 5 STASIUN
# =========================================================================
BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RES_DIR = BASE_DIR / "results" / "multistation_scopus"
FIG_DIR = RES_DIR / "figures_resti"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df_reg = pd.read_csv(RES_DIR / "scopus_multistation_regression.csv")
df_cls = pd.read_csv(RES_DIR / "scopus_multistation_classification.csv")
df_runs = pd.read_csv(RES_DIR / "scopus_multistation_pso_runs.csv")

STATIONS = ["DKI1", "DKI2", "DKI3", "DKI4", "DKI5"]
MODEL_ORDER = [
    "Persistence",
    "MT-SVR Default",
    "MT-XGBoost",
    "MT-Random Forest",
    "MT-SVR Grid Search",
    "MT-SVR + PSO-STD",
    "MT-SVR + PSO-SBAC",
]

# Gaya plot bersih (light-mode) standar publikasi 300 DPI
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "grid.color": "#DDDDDD",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

report_lines = []
def log(text=""):
    print(text)
    report_lines.append(text)

# =========================================================================
# 2. TABEL 1 & 2: REGRESI AGREGAT & RINCIAN PER STASIUN + UJI FRIEDMAN
# =========================================================================
log("=" * 80)
log("TABLE 1: AGGREGATE REGRESSION PERFORMANCE ACROSS 5 SPKU STATIONS (MEAN +/- SD)")
log("=" * 80)
agg_rows = []
for m in MODEL_ORDER:
    sub = df_reg[df_reg["Model"] == m]
    agg_rows.append({
        "Model": m,
        "RMSE": f"{sub['RMSE'].mean():.4f} ± {sub['RMSE'].std():.4f}",
        "MAE": f"{sub['MAE'].mean():.4f} ± {sub['MAE'].std():.4f}",
        "MAPE (%)": f"{sub['MAPE (%)'].mean():.2f} ± {sub['MAPE (%)'].std():.2f}",
        "R2": f"{sub['R2'].mean():.4f} ± {sub['R2'].std():.4f}",
        "DA (%)": f"{sub['DA (%)'].mean():.2f} ± {sub['DA (%)'].std():.2f}",
        "PM2.5 RMSE": f"{sub['PM25_RMSE'].mean():.4f} ± {sub['PM25_RMSE'].std():.4f}",
        "PM2.5 R2": f"{sub['PM25_R2'].mean():.4f} ± {sub['PM25_R2'].std():.4f}",
    })
df_t1 = pd.DataFrame(agg_rows)
log(df_t1.to_string(index=False))

# Uji Friedman lintas 7 model pada 5 stasiun (berdasarkan RMSE dan R2)
piv_rmse = df_reg.pivot(index="Stasiun", columns="Model", values="RMSE").loc[STATIONS, MODEL_ORDER]
piv_r2 = df_reg.pivot(index="Stasiun", columns="Model", values="R2").loc[STATIONS, MODEL_ORDER]
piv_pm25_rmse = df_reg.pivot(index="Stasiun", columns="Model", values="PM25_RMSE").loc[STATIONS, MODEL_ORDER]
piv_pm25_r2 = df_reg.pivot(index="Stasiun", columns="Model", values="PM25_R2").loc[STATIONS, MODEL_ORDER]

stat_f_rmse, p_f_rmse = friedmanchisquare(*[piv_rmse[m].values for m in MODEL_ORDER])
stat_f_r2, p_f_r2 = friedmanchisquare(*[piv_r2[m].values for m in MODEL_ORDER])
mean_ranks_rmse = piv_rmse.rank(axis=1, ascending=True).mean(axis=0)

log(f"\nFriedman Test Across 7 Models (5 Stations) — RMSE: chi2={stat_f_rmse:.4f}, p={p_f_rmse:.6f}")
log(f"Friedman Test Across 7 Models (5 Stations) — R2  : chi2={stat_f_r2:.4f}, p={p_f_r2:.6f}")
log("Average Friedman Rank (RMSE, lower is better):")
for m, rk in mean_ranks_rmse.sort_values().items():
    log(f"  {m:22s}: {rk:.2f}")

log("\n" + "=" * 80)
log("TABLE 2A: PER-STATION TEST RMSE (DKI1-DKI5)")
log("=" * 80)
log(piv_rmse.to_string(float_format=lambda x: f"{x:.4f}"))

log("\n" + "=" * 80)
log("TABLE 2B: PER-STATION TEST R2 (DKI1-DKI5)")
log("=" * 80)
log(piv_r2.to_string(float_format=lambda x: f"{x:.4f}"))

log("\n" + "=" * 80)
log("TABLE 2C: PER-STATION PM2.5 RMSE & R2 (MT-SVR + PSO-SBAC vs BEST BASELINES)")
log("=" * 80)
pm25_comp = pd.DataFrame({
    "SVR_SBAC_RMSE": piv_pm25_rmse["MT-SVR + PSO-SBAC"],
    "SVR_GS_RMSE": piv_pm25_rmse["MT-SVR Grid Search"],
    "RF_RMSE": piv_pm25_rmse["MT-Random Forest"],
    "XGB_RMSE": piv_pm25_rmse["MT-XGBoost"],
    "SVR_SBAC_R2": piv_pm25_r2["MT-SVR + PSO-SBAC"],
    "RF_R2": piv_pm25_r2["MT-Random Forest"],
    "XGB_R2": piv_pm25_r2["MT-XGBoost"],
})
log(pm25_comp.to_string(float_format=lambda x: f"{x:.4f}"))

# =========================================================================
# 3. TABEL 3: STABILITAS PSO-STD vs PSO-SBAC (10 RUNS/STASIUN + POOLED 50)
# =========================================================================
def safe_wilcoxon(a, b):
    diff = np.asarray(a) - np.asarray(b)
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    stat, p = wilcoxon(a, b)
    return float(stat), float(p)

log("\n" + "=" * 80)
log("TABLE 3: PSO-STD vs PSO-SBAC STABILITY, BEST HYPERPARAMETERS & WILCOXON TEST")
log("=" * 80)
pso_rows = []
for st in STATIONS:
    s_std = df_runs[(df_runs["Stasiun"] == st) & (df_runs["Variant"] == "PSO-STD")].sort_values("Run")
    s_sbac = df_runs[(df_runs["Stasiun"] == st) & (df_runs["Variant"] == "PSO-SBAC")].sort_values("Run")
    _, p_cv = safe_wilcoxon(s_sbac["CV_Fitness"].values, s_std["CV_Fitness"].values)
    _, p_te = safe_wilcoxon(s_sbac["Test_RMSE"].values, s_std["Test_RMSE"].values)

    best_row = s_sbac.loc[s_sbac["CV_Fitness"].idxmin()]
    pso_rows.append({
        "Station": st,
        "STD_CV (Mean±SD)": f"{s_std['CV_Fitness'].mean():.6f} ± {s_std['CV_Fitness'].std():.6f}",
        "SBAC_CV (Mean±SD)": f"{s_sbac['CV_Fitness'].mean():.6f} ± {s_sbac['CV_Fitness'].std():.6f}",
        "p_CV": f"{p_cv:.4f}",
        "STD_RMSE (Mean±SD)": f"{s_std['Test_RMSE'].mean():.4f} ± {s_std['Test_RMSE'].std():.4f}",
        "SBAC_RMSE (Mean±SD)": f"{s_sbac['Test_RMSE'].mean():.4f} ± {s_sbac['Test_RMSE'].std():.4f}",
        "p_RMSE": f"{p_te:.4f}",
        "Best_C": f"{best_row['C']:.2f}",
        "Best_gamma": f"{best_row['gamma']:.5f}",
        "Best_eps": f"{best_row['epsilon']:.5f}",
    })

std_all = df_runs[df_runs["Variant"] == "PSO-STD"].sort_values(["Stasiun", "Run"])
sbac_all = df_runs[df_runs["Variant"] == "PSO-SBAC"].sort_values(["Stasiun", "Run"])
_, p_cv_50 = safe_wilcoxon(sbac_all["CV_Fitness"].values, std_all["CV_Fitness"].values)
_, p_te_50 = safe_wilcoxon(sbac_all["Test_RMSE"].values, std_all["Test_RMSE"].values)

pso_rows.append({
    "Station": "POOLED (50)",
    "STD_CV (Mean±SD)": f"{std_all['CV_Fitness'].mean():.6f} ± {std_all['CV_Fitness'].std():.6f}",
    "SBAC_CV (Mean±SD)": f"{sbac_all['CV_Fitness'].mean():.6f} ± {sbac_all['CV_Fitness'].std():.6f}",
    "p_CV": f"{p_cv_50:.6f}",
    "STD_RMSE (Mean±SD)": f"{std_all['Test_RMSE'].mean():.4f} ± {std_all['Test_RMSE'].std():.4f}",
    "SBAC_RMSE (Mean±SD)": f"{sbac_all['Test_RMSE'].mean():.4f} ± {sbac_all['Test_RMSE'].std():.4f}",
    "p_RMSE": f"{p_te_50:.6f}",
    "Best_C": "-",
    "Best_gamma": "-",
    "Best_eps": "-",
})
df_t3 = pd.DataFrame(pso_rows)
log(df_t3.to_string(index=False))

# =========================================================================
# 4. TABEL 4: KLASIFIKASI ISPU AGREGAT (CALIBRATED DIGABUNG 5 STASIUN)
# =========================================================================
df_cls["Model_Clean"] = df_cls["Model"].apply(
    lambda x: "MT-SVR + PSO-SBAC (Calibrated)" if str(x).startswith("MT-SVR + PSO-SBAC (Calibrated") else x
)

CLS_ORDER = MODEL_ORDER + ["MT-SVR + PSO-SBAC (Calibrated)"]

log("\n" + "=" * 80)
log("TABLE 4A: AGGREGATE ISPU CLASSIFICATION ACROSS 5 STATIONS (MEAN +/- SD)")
log("=" * 80)
cls_agg = []
for m in CLS_ORDER:
    sub = df_cls[df_cls["Model_Clean"] == m]
    cls_agg.append({
        "Model": m,
        "Accuracy (%)": f"{sub['Accuracy (%)'].mean():.2f} ± {sub['Accuracy (%)'].std():.2f}",
        "Macro F1 (%)": f"{sub['Macro_F1 (%)'].mean():.2f} ± {sub['Macro_F1 (%)'].std():.2f}",
        "Recall Unhealthy (%)": f"{sub['Recall_TidakSehat (%)'].mean():.2f} ± {sub['Recall_TidakSehat (%)'].std():.2f}",
        "F1 Unhealthy (%)": f"{sub['F1_TidakSehat (%)'].mean():.2f} ± {sub['F1_TidakSehat (%)'].std():.2f}",
    })
df_t4a = pd.DataFrame(cls_agg)
log(df_t4a.to_string(index=False))

log("\n" + "=" * 80)
log("TABLE 4B: PER-STATION ISPU CALIBRATION GAIN (STANDARD=100 vs OOF-CALIBRATED)")
log("=" * 80)
c_std = df_cls[df_cls["Model_Clean"] == "MT-SVR + PSO-SBAC"].set_index("Stasiun").loc[STATIONS]
c_cal = df_cls[df_cls["Model_Clean"] == "MT-SVR + PSO-SBAC (Calibrated)"].set_index("Stasiun").loc[STATIONS]
cal_comp = pd.DataFrame({
    "Cal_Thresh": c_cal["Threshold_Mode"].values,
    "Acc_Std (%)": c_std["Accuracy (%)"].values,
    "Acc_Cal (%)": c_cal["Accuracy (%)"].values,
    "MacroF1_Std (%)": c_std["Macro_F1 (%)"].values,
    "MacroF1_Cal (%)": c_cal["Macro_F1 (%)"].values,
    "Rec_Unhealthy_Std (%)": c_std["Recall_TidakSehat (%)"].values,
    "Rec_Unhealthy_Cal (%)": c_cal["Recall_TidakSehat (%)"].values,
    "F1_Unhealthy_Std (%)": c_std["F1_TidakSehat (%)"].values,
    "F1_Unhealthy_Cal (%)": c_cal["F1_TidakSehat (%)"].values,
}, index=STATIONS)
log(cal_comp.to_string(float_format=lambda x: f"{x:.2f}"))

# Simpan dump ringkasan teks & tabel CSV bersih
(RES_DIR / "resti_tables_summary.txt").write_text("\n".join(report_lines), encoding="utf-8")
df_t1.to_csv(RES_DIR / "table1_aggregate_regression.csv", index=False)
df_t3.to_csv(RES_DIR / "table3_pso_wilcoxon.csv", index=False)
df_t4a.to_csv(RES_DIR / "table4_aggregate_classification.csv", index=False)

# =========================================================================
# 5. EKSPOR 4 GRAFIK PUBLIKASI 300 DPI (CLEAN LIGHT-MODE)
# =========================================================================

# --- FIG 1: Aggregate RMSE & R2 Across 5 Stations ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)
short_labels = ["Persist.", "SVR-Def", "MT-XGB", "MT-RF", "SVR-GS", "PSO-STD", "PSO-SBAC"]
colors = ["#9E9E9E", "#BDBDBD", "#64B5F6", "#4DB6AC", "#FFB74D", "#5C6BC0", "#1565C0"]

means_rmse = [df_reg[df_reg["Model"] == m]["RMSE"].mean() for m in MODEL_ORDER]
stds_rmse = [df_reg[df_reg["Model"] == m]["RMSE"].std() for m in MODEL_ORDER]
bars1 = axes[0].bar(short_labels, means_rmse, yerr=stds_rmse, capsize=4, color=colors, edgecolor="#222222", linewidth=0.7)
axes[0].set_ylabel("Mean Test RMSE (ISPU Units)")
axes[0].set_title("(a) Mean Test RMSE Across 5 Stations (Lower is Better)")
axes[0].grid(axis="y", alpha=0.6)
axes[0].set_ylim(0, max(means_rmse) + 2.6)
for b, val in zip(bars1, means_rmse):
    axes[0].text(b.get_x() + b.get_width() / 2, val + 0.15, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
axes[0].tick_params(axis="x", rotation=22)

means_r2 = [df_reg[df_reg["Model"] == m]["R2"].mean() for m in MODEL_ORDER]
means_pm25_r2 = [df_reg[df_reg["Model"] == m]["PM25_R2"].mean() for m in MODEL_ORDER]
x = np.arange(len(short_labels))
w = 0.36
axes[1].bar(x - w/2, means_r2, width=w, label="Multi-Pollutant Avg $R^2$", color="#1976D2", edgecolor="#222222", linewidth=0.7)
axes[1].bar(x + w/2, means_pm25_r2, width=w, label="$PM_{2.5}$ $R^2$", color="#FF8F00", edgecolor="#222222", linewidth=0.7)
axes[1].axhline(0, color="#333333", linewidth=0.8)
axes[1].set_xticks(x)
axes[1].set_xticklabels(short_labels, rotation=22)
axes[1].set_ylabel("Coefficient of Determination ($R^2$)")
axes[1].set_title("(b) Multi-Pollutant vs. $PM_{2.5}$ $R^2$ (Higher is Better)")
axes[1].grid(axis="y", alpha=0.6)
axes[1].legend(frameon=True, fontsize=8.5)
fig.tight_layout()
fig.savefig(FIG_DIR / "Fig1_Aggregate_Regression_5Stations.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- FIG 2: Per-Station RMSE Heatmap ---
fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=300)
mat = piv_rmse.values
im = ax.imshow(mat, cmap="YlGnBu_r", aspect="auto")
ax.set_xticks(np.arange(len(MODEL_ORDER)))
ax.set_xticklabels(short_labels, rotation=20, ha="right")
ax.set_yticks(np.arange(len(STATIONS)))
ax.set_yticklabels(STATIONS)
ax.set_title("Per-Station Test RMSE Comparison Across Jakarta SPKU Network (DKI1–DKI5)")
for i in range(len(STATIONS)):
    row_min = np.min(mat[i])
    for j in range(len(MODEL_ORDER)):
        val = mat[i, j]
        is_best = np.isclose(val, row_min, atol=1e-4)
        txt_color = "white" if val < np.median(mat) else "black"
        ax.text(j, i, f"{val:.2f}" + ("*" if is_best else ""),
                ha="center", va="center", color=txt_color,
                fontweight="bold" if is_best else "normal", fontsize=9)
cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.03)
cbar.set_label("Test RMSE (ISPU Units)")
fig.tight_layout()
fig.savefig(FIG_DIR / "Fig2_Station_RMSE_Heatmap.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- FIG 3: PSO-STD vs PSO-SBAC CV Fitness Stability Across 5 Stations (50 Runs) ---
fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=300)
pos_std, pos_sbac = [], []
data_std, data_sbac = [], []
for idx, st in enumerate(STATIONS):
    data_std.append(df_runs[(df_runs["Stasiun"] == st) & (df_runs["Variant"] == "PSO-STD")]["CV_Fitness"].values)
    data_sbac.append(df_runs[(df_runs["Stasiun"] == st) & (df_runs["Variant"] == "PSO-SBAC")]["CV_Fitness"].values)
    pos_std.append(idx * 2.5 - 0.35)
    pos_sbac.append(idx * 2.5 + 0.35)

bp1 = ax.boxplot(data_std, positions=pos_std, widths=0.55, patch_artist=True,
                 boxprops=dict(facecolor="#90CAF9", color="#1E88E5"),
                 medianprops=dict(color="#0D47A1", linewidth=1.6))
bp2 = ax.boxplot(data_sbac, positions=pos_sbac, widths=0.55, patch_artist=True,
                 boxprops=dict(facecolor="#FFCC80", color="#EF6C00"),
                 medianprops=dict(color="#BF360C", linewidth=1.6))
ax.set_xticks([idx * 2.5 for idx in range(len(STATIONS))])
ax.set_xticklabels(STATIONS)
ax.set_ylabel("4-Fold Expanding-Window CV RMSE (Normalized)")
ax.set_title(f"Optimization Stability: PSO-STD vs. PSO-SBAC (10 Runs/Station; Pooled Wilcoxon p = {p_cv_50:.4f})")
ax.grid(axis="y", alpha=0.6)
ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["MT-SVR + PSO-STD", "MT-SVR + PSO-SBAC"], loc="upper right", frameon=True)
fig.tight_layout()
fig.savefig(FIG_DIR / "Fig3_PSO_CV_Stability_50Runs.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- FIG 4: ISPU Classification Standard (100) vs Calibrated Threshold ---
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)
metrics_cls = ["Accuracy (%)", "Macro_F1 (%)", "Recall_TidakSehat (%)", "F1_TidakSehat (%)"]
metric_labels = ["Accuracy", "Macro F1", "Recall\n(Unhealthy)", "F1-Score\n(Unhealthy)"]

vals_std = [c_std[mc].mean() for mc in metrics_cls]
vals_cal = [c_cal[mc].mean() for mc in metrics_cls]
x_c = np.arange(len(metrics_cls))
w_c = 0.36

b1 = axes[0].bar(x_c - w_c/2, vals_std, width=w_c, label="Standard Threshold (100)", color="#78909C", edgecolor="#222222", linewidth=0.7)
b2 = axes[0].bar(x_c + w_c/2, vals_cal, width=w_c, label="OOF-Calibrated Threshold", color="#D84315", edgecolor="#222222", linewidth=0.7)
axes[0].set_xticks(x_c)
axes[0].set_xticklabels(metric_labels)
axes[0].set_ylabel("Score (%)")
axes[0].set_ylim(0, 105)
axes[0].set_title("(a) 5-Station Average ISPU Classification Metrics")
axes[0].grid(axis="y", alpha=0.6)
axes[0].legend(frameon=True, fontsize=8.5)
for bars in (b1, b2):
    for b in bars:
        axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8)

x_s = np.arange(len(STATIONS))
b3 = axes[1].bar(x_s - w_c/2, c_std["Recall_TidakSehat (%)"].values, width=w_c, label="Standard (100)", color="#78909C", edgecolor="#222222", linewidth=0.7)
b4 = axes[1].bar(x_s + w_c/2, c_cal["Recall_TidakSehat (%)"].values, width=w_c, label="OOF-Calibrated", color="#D84315", edgecolor="#222222", linewidth=0.7)
axes[1].set_xticks(x_s)
axes[1].set_xticklabels([f"{st}\n(th={c_cal.loc[st, 'Threshold_Mode'].split('(')[1].rstrip(')')})" for st in STATIONS])
axes[1].set_ylabel("Unhealthy Class Recall (%)")
axes[1].set_ylim(0, 105)
axes[1].set_title("(b) Per-Station Unhealthy Event Detection (Recall)")
axes[1].grid(axis="y", alpha=0.6)
axes[1].legend(frameon=True, fontsize=8.5)
for bars in (b3, b4):
    for b in bars:
        axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8)

fig.tight_layout()
fig.savefig(FIG_DIR / "Fig4_ISPU_Threshold_Calibration.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"\n[SELESAI] Ringkasan tabel tersimpan di: {RES_DIR / 'resti_tables_summary.txt'}")
print(f"[SELESAI] 4 grafik publikasi 300 DPI tersimpan di: {FIG_DIR}")