from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)

# =========================================================================
# 1. SETUP PATH & MUAT SELURUH HASIL EKSPERIMEN
# =========================================================================
BASE_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RESULTS_DIR = BASE_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

df_base_metrics = pd.read_csv(RESULTS_DIR / "03_baseline_ablation_metrics.csv")
df_pso_metrics = pd.read_csv(RESULTS_DIR / "04b_pso_3d_best_test_metrics.csv")
df_preds = pd.read_csv(RESULTS_DIR / "04b_all_models_test_predictions.csv")
df_conv = pd.read_csv(RESULTS_DIR / "04b_pso_3d_convergence_curves.csv")
df_multirun = pd.read_csv(RESULTS_DIR / "04b_pso_3d_multirun_stability.csv")

df_preds["target_date"] = pd.to_datetime(df_preds["target_date"])
POLL_COLS = ["pm10", "pm25", "so2", "co", "o3", "no2"]

# =========================================================================
# 2. TABEL INDUK KOMPARASI SELURUH MODEL (REGRESI)
# =========================================================================
df_all_reg = pd.concat([df_base_metrics, df_pso_metrics], ignore_index=True)
df_all_reg.to_csv(RESULTS_DIR / "05_master_regression_comparison.csv", index=False)

avg_table = df_all_reg[df_all_reg["Parameter"] == "RATA-RATA"].drop(columns=["Parameter"])
print("=== TABEL INDUK RATA-RATA KINERJA REGRESI SELURUH MODEL (TEST SET) ===")
print(avg_table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# =========================================================================
# 3. KONVERSI KATEGORI ISPU SESUAI PERMEN LHK NO. P.14 TAHUN 2020
# =========================================================================
CAT_ORDER = ["BAIK", "SEDANG", "TIDAK SEHAT"]

def ispu_to_category(val: float) -> str:
    if val <= 50.0:
        return "BAIK"
    elif val <= 100.0:
        return "SEDANG"
    elif val <= 200.0:
        return "TIDAK SEHAT"
    elif val <= 300.0:
        return "SANGAT TIDAK SEHAT"
    else:
        return "BERBAHAYA"

# Hitung nilai maksimum harian (ISPU kritis) untuk aktual & setiap model
model_tags = [
    ("Aktual", "true"),
    ("Persistence (Naive)", "persist"),
    ("MT-SVR Default", "svr_default"),
    ("MT-SVR Grid Search", "svr_gridsearch"),
    ("MT-SVR + PSO-STD", "mtsvr_pso_std"),
    ("MT-SVR + PSO-SBAC", "mtsvr_pso_sbac"),
]

for label, tag in model_tags:
    cols = [f"{p}_{tag}" for p in POLL_COLS]
    df_preds[f"ispu_max_{tag}"] = df_preds[cols].max(axis=1)
    df_preds[f"cat_{tag}"] = df_preds[f"ispu_max_{tag}"].apply(ispu_to_category)

y_cat_true = df_preds["cat_true"].values
print("\n=== DISTRIBUSI KATEGORI ISPU AKTUAL PADA DATA UJI (139 HARI) ===")
print(pd.Series(y_cat_true).value_counts())

cat_rows = []
for label, tag in model_tags[1:]:
    y_cat_pred = df_preds[f"cat_{tag}"].values
    acc = accuracy_score(y_cat_true, y_cat_pred) * 100.0
    macro_f1 = f1_score(y_cat_true, y_cat_pred, labels=CAT_ORDER, average="macro", zero_division=0) * 100.0
    weighted_f1 = f1_score(y_cat_true, y_cat_pred, labels=CAT_ORDER, average="weighted", zero_division=0) * 100.0
    prec, rec, f1_cls, _ = precision_recall_fscore_support(
        y_cat_true, y_cat_pred, labels=CAT_ORDER, zero_division=0
    )
    cat_rows.append({
        "Model": label,
        "Accuracy (%)": acc,
        "Macro F1 (%)": macro_f1,
        "Weighted F1 (%)": weighted_f1,
        "Precision TIDAK SEHAT (%)": prec[2] * 100.0,
        "Recall TIDAK SEHAT (%)": rec[2] * 100.0,
        "F1 TIDAK SEHAT (%)": f1_cls[2] * 100.0,
    })

df_cat_summary = pd.DataFrame(cat_rows)
df_cat_summary.to_csv(RESULTS_DIR / "05_ispu_classification_metrics.csv", index=False)
df_preds.to_csv(RESULTS_DIR / "05_final_predictions_with_ispu_category.csv", index=False)

print("\n=== EVALUASI KLASIFIKASI KATEGORI ISPU (PERMEN LHK NO. P.14/2020) ===")
print(df_cat_summary.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

cm_sbac = confusion_matrix(y_cat_true, df_preds["cat_mtsvr_pso_sbac"].values, labels=CAT_ORDER)
print("\n=== CONFUSION MATRIX: MT-SVR + PSO-SBAC ===")
print(pd.DataFrame(cm_sbac, index=[f"Aktual_{c}" for c in CAT_ORDER], columns=[f"Pred_{c}" for c in CAT_ORDER]))

# =========================================================================
# 4. GENERATE GRAFIK PUBLIKASI / SKRIPSI (300 DPI)
# =========================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
})

# --- Plot A: Kurva Konvergensi PSO-STD vs PSO-SBAC (Mean ± Std 10 Runs) ---
fig, ax = plt.subplots(figsize=(8.5, 4.8))
iters = df_conv["Iterasi"]
ax.plot(iters, df_conv["PSO_STD_Mean"], label="PSO Standar (Mean)", color="#64748B", linestyle="--", linewidth=2.0)
ax.fill_between(
    iters,
    df_conv["PSO_STD_Mean"] - df_conv["PSO_STD_Std"],
    df_conv["PSO_STD_Mean"] + df_conv["PSO_STD_Std"],
    color="#94A3B8", alpha=0.22
)
ax.plot(iters, df_conv["PSO_SBAC_Mean"], label="PSO-SBAC (Mean ± Std)", color="#0284C7", linewidth=2.3)
ax.fill_between(
    iters,
    df_conv["PSO_SBAC_Mean"] - df_conv["PSO_SBAC_Std"],
    df_conv["PSO_SBAC_Mean"] + df_conv["PSO_SBAC_Std"],
    color="#38BDF8", alpha=0.25
)
ax.set_title("Perbandingan Kurva Konvergensi PSO Standar vs PSO-SBAC (10 Independent Runs)", fontsize=11.5, fontweight="bold", pad=10)
ax.set_xlabel("Iterasi", fontsize=10.5)
ax.set_ylabel("CV Fitness (Rata-Rata RMSE Ternormalisasi)", fontsize=10.5)
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(frameon=True, fontsize=9.5)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig_convergence_pso_sbac.png", dpi=300)
plt.close()

# --- Plot B: Deret Waktu Prediksi vs Aktual (PM2.5 & ISPU Maksimum) ---
fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)

# Panel 1: PM2.5
axes[0].plot(df_preds["target_date"], df_preds["pm25_true"], label="Observasi Aktual", color="#0F172A", linewidth=1.6)
axes[0].plot(df_preds["target_date"], df_preds["pm25_svr_gridsearch"], label="MT-SVR Grid Search", color="#94A3B8", linestyle="--", linewidth=1.2)
axes[0].plot(df_preds["target_date"], df_preds["pm25_mtsvr_pso_sbac"], label="MT-SVR + PSO-SBAC", color="#0284C7", linewidth=1.6)
axes[0].axhline(100, color="#DC2626", linestyle=":", linewidth=1.2, label="Ambang Tidak Sehat (ISPU > 100)")
axes[0].set_ylabel("ISPU PM2.5", fontsize=10.5)
axes[0].set_title("Perbandingan Prediksi Harian Parameter Kritis PM2.5 dan ISPU Maksimum (Data Uji)", fontsize=11.5, fontweight="bold", pad=10)
axes[0].grid(True, linestyle=":", alpha=0.5)
axes[0].legend(loc="upper right", fontsize=8.8, ncol=2)

# Panel 2: ISPU Maksimum Harian
axes[1].plot(df_preds["target_date"], df_preds["ispu_max_true"], label="ISPU Maksimum Aktual", color="#0F172A", linewidth=1.6)
axes[1].plot(df_preds["target_date"], df_preds["ispu_max_mtsvr_pso_sbac"], label="ISPU Maksimum Prediksi (MT-SVR + PSO-SBAC)", color="#0D9488", linewidth=1.6)
axes[1].axhline(100, color="#DC2626", linestyle=":", linewidth=1.2, label="Ambang Tidak Sehat (ISPU > 100)")
axes[1].axhline(50, color="#16A34A", linestyle=":", linewidth=1.1, label="Ambang Baik (ISPU ≤ 50)")
axes[1].set_ylabel("Nilai ISPU Maksimum", fontsize=10.5)
axes[1].set_xlabel("Tanggal Prediksi (2025)", fontsize=10.5)
axes[1].grid(True, linestyle=":", alpha=0.5)
axes[1].legend(loc="upper right", fontsize=8.8, ncol=2)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig_timeseries_actual_vs_pred.png", dpi=300)
plt.close()

# --- Plot C: Confusion Matrix Kategori ISPU (MT-SVR + PSO-SBAC) ---
fig, ax = plt.subplots(figsize=(6.2, 5.0))
sns.heatmap(
    cm_sbac, annot=True, fmt="d", cmap="Blues", cbar=True,
    xticklabels=CAT_ORDER, yticklabels=CAT_ORDER,
    linewidths=1.0, linecolor="white",
    annot_kws={"size": 12, "weight": "bold"}, ax=ax
)
ax.set_title("Confusion Matrix Kategori ISPU (MT-SVR + PSO-SBAC)\nStandar Permen LHK No. P.14 Tahun 2020", fontsize=11, fontweight="bold", pad=10)
ax.set_xlabel("Kategori Prediksi", fontsize=10.5)
ax.set_ylabel("Kategori Aktual", fontsize=10.5)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "fig_confusion_matrix_ispu.png", dpi=300)
plt.close()

print(f"\nSeluruh tabel akhir & grafik resolusi tinggi tersimpan di: {RESULTS_DIR}")