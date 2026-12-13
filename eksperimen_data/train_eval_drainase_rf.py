import json
import warnings
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, ParameterGrid

warnings.filterwarnings("ignore")

# ==============================================================================
# KONFIGURASI GLOBAL
# ==============================================================================
INPUT_CSV = "dataset_simulasi_drainase_malang.csv"
SEED = 42

FITUR_COLS = [
    "rain_adc",
    "xkc1",
    "xkc2",
    "xkc3",
    "level",
    "laju_naik_level",
    "durasi_hujan_detik",
    "akumulasi_hujan",
]
TARGET_COL = "label"
KELAS_URUTAN = ["Aman", "Waspada", "Bahaya"]

# File Output
OUT_PLOT_SKENARIO = "audit_skenario_sample.png"
OUT_PLOT_CM = "evaluasi_confusion_matrix.png"
OUT_PLOT_FI = "evaluasi_feature_importance.png"
OUT_MODEL = "model_rf.joblib"
OUT_FEATURES = "features.json"
OUT_METRICS = "metrics.json"


# ==============================================================================
# FUNGSI UTILITAS UMUM
# ==============================================================================
def mask_tanpa_tanda(df: pd.DataFrame) -> pd.Series:
    """Kondisi fisik tanpa tanda hujan maupun kenaikan air sama sekali."""
    return (df["rain_adc"] >= 4000) & (df["level"] == 0) & (df["akumulasi_hujan"] == 0)


def tuning_random_forest(df_train: pd.DataFrame, df_val: pd.DataFrame):
    """Tuning ringan Random Forest menggunakan GroupKFold pada train + validasi pada val."""
    X_train, y_train = df_train[FITUR_COLS], df_train[TARGET_COL]
    X_val, y_val = df_val[FITUR_COLS], df_val[TARGET_COL]
    groups_train = df_train["scenario_id"]

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [8, 12, None],
        "min_samples_leaf": [2, 5],
        "max_features": ["sqrt", 0.7],
    }

    gkf = GroupKFold(n_splits=5)
    best_score = -1.0
    best_params = None

    for params in ParameterGrid(param_grid):
        cv_scores = []
        for tr_idx, va_idx in gkf.split(X_train, y_train, groups=groups_train):
            clf = RandomForestClassifier(
                **params, class_weight="balanced", random_state=SEED, n_jobs=-1
            )
            clf.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            preds_cv = clf.predict(X_train.iloc[va_idx])
            cv_scores.append(f1_score(y_train.iloc[va_idx], preds_cv, average="macro", zero_division=0))

        clf_val = RandomForestClassifier(
            **params, class_weight="balanced", random_state=SEED, n_jobs=-1
        )
        clf_val.fit(X_train, y_train)
        val_f1 = f1_score(y_val, clf_val.predict(X_val), average="macro", zero_division=0)

        combined_score = 0.6 * np.mean(cv_scores) + 0.4 * val_f1
        if combined_score > best_score:
            best_score = combined_score
            best_params = params

    # Latih model final pada gabungan train + val
    df_train_val = pd.concat([df_train, df_val], ignore_index=True)
    model_rf = RandomForestClassifier(
        **best_params, class_weight="balanced", random_state=SEED, n_jobs=-1
    )
    model_rf.fit(df_train_val[FITUR_COLS], df_train_val[TARGET_COL])
    return model_rf, best_params, round(float(best_score), 4)


def prediksi_baseline_aturan(df_subset: pd.DataFrame, rules: dict) -> np.ndarray:
    """
    Aturan Baseline berbasis level dan rain_adc dengan ambang dari hasil Grid Search:
    - Bahaya  : level >= min_lvl_bahaya ATAU (level == 2 & rain_adc <= adc_lvl2_bahaya)
                ATAU (level == 1 & rain_adc <= adc_lvl1_bahaya)
    - Waspada : level == 2 ATAU (level == 1 & rain_adc <= adc_lvl1_waspada)
                ATAU (level == 0 & rain_adc <= adc_lvl0_waspada)
    - Aman    : Selain kondisi di atas
    """
    lvl = df_subset["level"].values
    adc = df_subset["rain_adc"].values

    cond_bahaya = (
        (lvl >= rules["min_lvl_bahaya"])
        | ((lvl == 2) & (adc <= rules["adc_lvl2_bahaya"]))
        | ((lvl == 1) & (adc <= rules["adc_lvl1_bahaya"]))
    )
    cond_waspada = (
        (lvl == 2)
        | ((lvl == 1) & (adc <= rules["adc_lvl1_waspada"]))
        | ((lvl == 0) & (adc <= rules["adc_lvl0_waspada"]))
    )

    preds = np.where(cond_bahaya, "Bahaya", np.where(cond_waspada, "Waspada", "Aman"))
    return preds


def tuning_baseline_grid_search(df_train: pd.DataFrame):
    """Mencari ambang aturan baseline terbaik pada data train untuk memaksimalkan Macro F1."""
    y_true = df_train[TARGET_COL].values
    best_f1 = -1.0
    best_rules = None

    grid_rules = {
        "min_lvl_bahaya": [3],
        "adc_lvl2_bahaya": [1200, 1800, 2600, 3500, 4095],
        "adc_lvl1_bahaya": [-1, 600, 950, 1300],
        "adc_lvl1_waspada": [1500, 2400, 3200, 4095],
        "adc_lvl0_waspada": [-1, 700, 1100, 1600],
    }

    for rules in ParameterGrid(grid_rules):
        # Jaga konsistensi ambang agar batas Bahaya selalu lebih basah (ADC lebih kecil) daripada Waspada
        if rules["adc_lvl1_bahaya"] > rules["adc_lvl1_waspada"]:
            continue
        preds = prediksi_baseline_aturan(df_train, rules)
        score = f1_score(y_true, preds, average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_rules = rules

    return best_rules, round(float(best_f1), 4)


def format_aturan_baseline(rules: dict) -> str:
    teks = [
        f"1. JIKA level >= {rules['min_lvl_bahaya']} "
        f"ATAU (level == 2 DAN rain_adc <= {rules['adc_lvl2_bahaya']})"
        + (f" ATAU (level == 1 DAN rain_adc <= {rules['adc_lvl1_bahaya']})" if rules["adc_lvl1_bahaya"] >= 0 else "")
        + " -> BAHAYA",
        f"2. JIKA TIDAK, JIKA level == 2 "
        f"ATAU (level == 1 DAN rain_adc <= {rules['adc_lvl1_waspada']})"
        + (f" ATAU (level == 0 DAN rain_adc <= {rules['adc_lvl0_waspada']})" if rules["adc_lvl0_waspada"] >= 0 else "")
        + " -> WASPADA",
        "3. SELAIN ITU -> AMAN",
    ]
    return "\n".join(teks)


def hitung_metrik_lengkap(y_true, y_pred) -> dict:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=KELAS_URUTAN, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=KELAS_URUTAN)

    per_kelas = {}
    for idx, k in enumerate(KELAS_URUTAN):
        per_kelas[k] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }
    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "recall_aman": round(float(rec[0]), 4),
        "recall_waspada": round(float(rec[1]), 4),
        "recall_bahaya": round(float(rec[2]), 4),
        "per_kelas": per_kelas,
        "confusion_matrix": cm.tolist(),
    }


def hitung_lead_time_detail(df_test: pd.DataFrame, pred_rf: np.ndarray, pred_base: np.ndarray) -> dict:
    """Menghitung lead time per skenario test dan rata-ratanya sampai level aktual mencapai 3."""
    df_eval = df_test.copy()
    df_eval["pred_rf"] = pred_rf
    df_eval["pred_base"] = pred_base

    per_skenario = []
    lt_rf_list = []
    lt_base_list = []

    for scn_id, grp in df_eval.groupby("scenario_id"):
        grp = grp.sort_values("t_detik")
        baris_lvl3 = grp[grp["level"] >= 3]
        if len(baris_lvl3) == 0:
            continue

        t_luap = int(baris_lvl3["t_detik"].iloc[0])

        warn_rf = grp[(grp["pred_rf"].isin(["Waspada", "Bahaya"])) & (grp["t_detik"] <= t_luap)]
        lt_rf = float(t_luap - warn_rf["t_detik"].iloc[0]) if len(warn_rf) > 0 else None
        if lt_rf is not None:
            lt_rf_list.append(lt_rf)

        warn_base = grp[(grp["pred_base"].isin(["Waspada", "Bahaya"])) & (grp["t_detik"] <= t_luap)]
        lt_base = float(t_luap - warn_base["t_detik"].iloc[0]) if len(warn_base) > 0 else None
        if lt_base is not None:
            lt_base_list.append(lt_base)

        per_skenario.append(
            {
                "scenario_id": scn_id,
                "bulan": str(grp["bulan"].iloc[0]),
                "t_level_3_detik": t_luap,
                "lead_time_rf_detik": lt_rf,
                "lead_time_baseline_detik": lt_base,
                "selisih_rf_vs_base_detik": (lt_rf - lt_base) if (lt_rf is not None and lt_base is not None) else None,
            }
        )

    return {
        "jumlah_skenario_test_level3": len(per_skenario),
        "rf_skenario_terdeteksi": len(lt_rf_list),
        "rf_rata_lead_time_detik": round(float(np.mean(lt_rf_list)), 2) if lt_rf_list else None,
        "baseline_skenario_terdeteksi": len(lt_base_list),
        "baseline_rata_lead_time_detik": round(float(np.mean(lt_base_list)), 2) if lt_base_list else None,
        "detail_per_skenario": per_skenario,
    }


# ==============================================================================
# TAHAP A: AUDIT & PENGECEKAN KUALITAS DATASET
# ==============================================================================
def tahap_a_cek_dataset(df: pd.DataFrame):
    print("=" * 75)
    print("TAHAP A: AUDIT KUALITAS DATASET")
    print("=" * 75)

    # A.1 Ringkasan jumlah baris, skenario, dan distribusi kelas
    total_baris = len(df)
    total_skenario = df["scenario_id"].nunique()
    print(f"[1] Total Baris     : {total_baris:,}")
    print(f"    Total Skenario  : {total_skenario}")

    print("\n    --- Ringkasan per Split ---")
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        print(f"    - {sp:<5} : {len(sub):>5,} baris | {sub['scenario_id'].nunique():>2} skenario")

    print("\n    --- Distribusi Kelas Total ---")
    dist_total = df[TARGET_COL].value_counts().reindex(KELAS_URUTAN, fill_value=0)
    for k, v in dist_total.items():
        print(f"    - {k:<8}: {v:>5,} ({v / total_baris * 100:5.2f}%)")

    print("\n    --- Distribusi Kelas per Split ---")
    ct_split = pd.crosstab(df["split"], df[TARGET_COL]).reindex(
        index=["train", "val", "test"], columns=KELAS_URUTAN, fill_value=0
    )
    print(ct_split.to_string())

    # A.2 Cek kebocoran scenario_id antar split
    print("\n[2] Cek Kebocoran Skenario Antar-Split...")
    split_per_scn = df.groupby("scenario_id")["split"].nunique()
    bocor = split_per_scn[split_per_scn > 1]
    if len(bocor) > 0:
        raise ValueError(
            f"FATAL: Ditemukan {len(bocor)} scenario_id yang muncul di lebih dari satu split: {list(bocor.index)}"
        )
    print("    -> AMAN: Tidak ada scenario_id yang bocor lintas split.")

    # A.3 Cek missing value, tipe data, dan rentang nilai
    print("\n[3] Cek Missing Value, Tipe Data, dan Rentang Nilai...")
    null_counts = df.isnull().sum()
    if null_counts.sum() == 0:
        print("    -> Missing value: 0 (bersih).")
    else:
        print(f"    -> PERINGATAN Missing value ditemukan:\n{null_counts[null_counts > 0]}")

    print("    -> Tipe Data Kolom Utama:")
    for col in FITUR_COLS + [TARGET_COL, "split"]:
        print(f"       * {col:<20}: {df[col].dtype}")

    out_of_range = {
        "rain_adc (<0 atau >4095)": ((df["rain_adc"] < 0) | (df["rain_adc"] > 4095)).sum(),
        "xkc1/2/3 (bukan 0/1)": (
            (~df["xkc1"].isin([0, 1])) | (~df["xkc2"].isin([0, 1])) | (~df["xkc3"].isin([0, 1]))
        ).sum(),
        "level (<0 atau >3)": ((df["level"] < 0) | (df["level"] > 3)).sum(),
        "akumulasi_hujan (<0)": (df["akumulasi_hujan"] < 0).sum(),
    }
    for desc, cnt in out_of_range.items():
        print(f"    -> Cek Rentang {desc:<26}: {cnt} pelanggaran")

    # A.4 Cek label mencurigakan ("Bahaya" tanpa tanda hujan maupun kenaikan air)
    print("\n[4] Cek Label Mencurigakan (Bahaya saat Kering & Level 0)...")
    df_bahaya = df[df[TARGET_COL] == "Bahaya"]
    df_curiga = df_bahaya[mask_tanpa_tanda(df_bahaya)]
    pct_curiga = (len(df_curiga) / max(len(df_bahaya), 1)) * 100

    print(
        f"    -> Baris Bahaya tanpa tanda hujan/air: {len(df_curiga)} dari {len(df_bahaya)} baris Bahaya ({pct_curiga:.2f}%)"
    )
    if len(df_curiga) > 0:
        contoh_scn = df_curiga["scenario_id"].unique()[:4]
        print(f"    -> Contoh scenario_id terdampak: {list(contoh_scn)}")
        print("    -> Contoh 5 baris pertama kasus ini:")
        print(
            df_curiga[["scenario_id", "t_detik", "rain_adc", "level", "akumulasi_hujan", "label"]]
            .head(5)
            .to_string(index=False)
        )

    # A.5 Cek konsistensi logika fisik & fitur turunan
    print("\n[5] Cek Konsistensi Logika Fitur...")
    inkonsisten_level = (df["level"] != (df["xkc1"] + df["xkc2"] + df["xkc3"])).sum()
    neg_durasi = (df["durasi_hujan_detik"] < 0).sum()
    neg_laju = (df["laju_naik_level"] < 0).sum()
    print(f"    -> level != (xkc1 + xkc2 + xkc3) : {inkonsisten_level} baris")
    print(f"    -> durasi_hujan_detik < 0        : {neg_durasi} baris")
    print(f"    -> laju_naik_level < 0 (air surut): {neg_laju} baris (wajar jika air surut, pastikan bukan error)")

    # A.6 Plot beberapa contoh skenario dan simpan ke PNG
    print(f"\n[6] Membuat visualisasi profil skenario -> {OUT_PLOT_SKENARIO}")
    kandidat_bahaya = df[df[TARGET_COL] == "Bahaya"]["scenario_id"].unique()
    kandidat_waspada = df[df[TARGET_COL] == "Waspada"]["scenario_id"].unique()
    kandidat_aman = df[df[TARGET_COL] == "Aman"]["scenario_id"].unique()

    sampel_scn = []
    if len(kandidat_bahaya) > 0:
        sampel_scn.append(kandidat_bahaya[0])
    if len(kandidat_waspada) > 0:
        w_only = [s for s in kandidat_waspada if s not in sampel_scn]
        if w_only:
            sampel_scn.append(w_only[0])
    if len(kandidat_aman) > 0:
        a_only = [s for s in kandidat_aman if s not in sampel_scn]
        if a_only:
            sampel_scn.append(a_only[0])

    fig, axes = plt.subplots(len(sampel_scn), 1, figsize=(11, 3.5 * len(sampel_scn)), sharex=False)
    if len(sampel_scn) == 1:
        axes = [axes]

    warna_label = {"Aman": "#d4edda", "Waspada": "#fff3cd", "Bahaya": "#f8d7da"}

    for ax, scn_id in zip(axes, sampel_scn):
        sub = df[df["scenario_id"] == scn_id].sort_values("t_detik").reset_index(drop=True)
        ax2 = ax.twinx()

        for i in range(len(sub)):
            t0 = sub.loc[i, "t_detik"]
            lbl = sub.loc[i, TARGET_COL]
            ax.axvspan(t0, t0 + 5, color=warna_label.get(lbl, "#ffffff"), alpha=0.65, lw=0)

        p1 = ax.plot(sub["t_detik"], sub["rain_adc"], color="#1f77b4", lw=1.8, label="rain_adc (kiri)")
        p2 = ax2.step(
            sub["t_detik"], sub["level"], where="post", color="#d62728", lw=2.2, label="level air (kanan)"
        )

        ax.set_ylim(-100, 4300)
        ax2.set_ylim(-0.2, 3.4)
        ax2.set_yticks([0, 1, 2, 3])
        ax.set_ylabel("rain_adc (0-4095)", color="#1f77b4")
        ax2.set_ylabel("Level XKC (0-3)", color="#d62728")
        ax.set_title(f"Skenario {scn_id} ({sub['bulan'].iloc[0]} | split: {sub['split'].iloc[0]})")
        ax.grid(True, linestyle="--", alpha=0.4)

        lines = p1 + p2
        labels_leg = [l.get_label() for l in lines]
        ax.legend(lines, labels_leg, loc="upper right")

    axes[-1].set_xlabel("Waktu Simulasi (detik)")
    plt.tight_layout()
    plt.savefig(OUT_PLOT_SKENARIO, dpi=150)
    plt.close(fig)


# ==============================================================================
# TAHAP B: PELATIHAN MODEL, BASELINE TUNED & EVALUASI LENGKAP
# ==============================================================================
def tahap_b_latih_dan_evaluasi(df: pd.DataFrame):
    print("\n" + "=" * 75)
    print("TAHAP B: PELATIHAN RANDOM FOREST, BASELINE TUNED & EVALUASI REVISI")
    print("=" * 75)

    df_train = df[df["split"] == "train"].copy()
    df_val = df[df["split"] == "val"].copy()
    df_test = df[df["split"] == "test"].copy()

    X_test, y_test = df_test[FITUR_COLS], df_test[TARGET_COL]

    # --------------------------------------------------------------------------
    # B.1 & B.3 Tuning Random Forest (Varian A: Semua Baris)
    # --------------------------------------------------------------------------
    print("[1] Tuning Random Forest & Baseline (Varian A: Semua Baris)...")
    model_rf_all, best_params_all, best_val_score_all = tuning_random_forest(df_train, df_val)
    print(f"    -> RF Best Params (Semua Baris) : {best_params_all}")
    print(f"    -> RF Skor Gabungan Val         : {best_val_score_all:.4f}")

    # REVISI 3: Tuning Baseline If-Else pada data train (maksimalkan Macro F1)
    best_rules_all, base_train_f1 = tuning_baseline_grid_search(df_train)
    print(f"    -> Baseline Grid Search Train Macro F1 : {base_train_f1:.4f}")
    print("    -> Aturan Akhir Baseline (Varian A):")
    for line in format_aturan_baseline(best_rules_all).split("\n"):
        print(f"       {line}")

    # Prediksi pada Test (Varian A)
    y_pred_rf_all = model_rf_all.predict(X_test)
    y_pred_base_all = prediksi_baseline_aturan(df_test, best_rules_all)

    metrik_rf_all = hitung_metrik_lengkap(y_test, y_pred_rf_all)
    metrik_base_all = hitung_metrik_lengkap(y_test, y_pred_base_all)

    print("\n    --- Classification Report: Random Forest (Varian A - Semua Baris) ---")
    print(classification_report(y_test, y_pred_rf_all, labels=KELAS_URUTAN, digits=4))

    print("    --- Classification Report: Baseline Tuned (Varian A - Semua Baris) ---")
    print(classification_report(y_test, y_pred_base_all, labels=KELAS_URUTAN, digits=4))

    # --------------------------------------------------------------------------
    # REVISI 1: Analisis Kesalahan Lanjutan pada Kelas Bahaya
    # --------------------------------------------------------------------------
    print("[2] Analisis Kesalahan Lanjutan Kelas BAHAYA pada Test (Varian A)...")
    mask_aktual_bahaya = y_test == "Bahaya"
    total_aktual_bahaya = int(mask_aktual_bahaya.sum())

    pred_pada_bahaya = pd.Series(y_pred_rf_all[mask_aktual_bahaya]).value_counts()
    salah_jadi_waspada = int(pred_pada_bahaya.get("Waspada", 0))
    salah_jadi_aman = int(pred_pada_bahaya.get("Aman", 0))
    total_salah_bahaya = salah_jadi_waspada + salah_jadi_aman

    # Cek berapa dari kasus (Aktual=Bahaya, Prediksi=Aman) yang memenuhi kondisi "tanpa tanda"
    df_fn_kritis = df_test[mask_aktual_bahaya & (y_pred_rf_all == "Aman")]
    fn_tanpa_tanda = int(mask_tanpa_tanda(df_fn_kritis).sum())
    pct_fn_tanpa_tanda = (fn_tanpa_tanda / max(salah_jadi_aman, 1)) * 100

    print(f"    -> Total baris aktual Bahaya di test          : {total_aktual_bahaya}")
    print(f"    -> Total salah diprediksi                     : {total_salah_bahaya} baris")
    print(f"       * Salah diprediksi jadi 'Waspada'          : {salah_jadi_waspada} baris")
    print(f"       * Salah diprediksi jadi 'Aman' (FN Kritis) : {salah_jadi_aman} baris")
    print(
        f"       * Dari {salah_jadi_aman} FN Kritis tsb, kondisi 'Tanpa Tanda' : "
        f"{fn_tanpa_tanda} baris ({pct_fn_tanpa_tanda:.2f}%)"
    )

    # --------------------------------------------------------------------------
    # REVISI 2: Evaluasi Varian B (Hanya Baris "Ada Tanda") vs Varian A
    # --------------------------------------------------------------------------
    print("\n[3] Evaluasi Dua Varian pada Split Test (Semua Baris vs Hanya Ada Tanda)...")
    df_train_sign = df_train[~mask_tanpa_tanda(df_train)].copy()
    df_val_sign = df_val[~mask_tanpa_tanda(df_val)].copy()
    df_test_sign = df_test[~mask_tanpa_tanda(df_test)].copy()

    print(
        f"    -> Ukuran Varian B (Ada Tanda): train={len(df_train_sign):,}, "
        f"val={len(df_val_sign):,}, test={len(df_test_sign):,}"
    )

    model_rf_sign, best_params_sign, _ = tuning_random_forest(df_train_sign, df_val_sign)
    best_rules_sign, _ = tuning_baseline_grid_search(df_train_sign)

    y_test_sign = df_test_sign[TARGET_COL]
    y_pred_rf_sign = model_rf_sign.predict(df_test_sign[FITUR_COLS])
    y_pred_base_sign = prediksi_baseline_aturan(df_test_sign, best_rules_sign)

    metrik_rf_sign = hitung_metrik_lengkap(y_test_sign, y_pred_rf_sign)
    metrik_base_sign = hitung_metrik_lengkap(y_test_sign, y_pred_base_sign)

    print("\n    --- Perbandingan Metrik Test: Varian A (Semua Baris) vs Varian B (Ada Tanda) ---")
    df_comp_varian = pd.DataFrame(
        {
            "RF (A: Semua)": [
                metrik_rf_all["accuracy"],
                metrik_rf_all["macro_f1"],
                metrik_rf_all["recall_aman"],
                metrik_rf_all["recall_waspada"],
                metrik_rf_all["recall_bahaya"],
            ],
            "Base (A: Semua)": [
                metrik_base_all["accuracy"],
                metrik_base_all["macro_f1"],
                metrik_base_all["recall_aman"],
                metrik_base_all["recall_waspada"],
                metrik_base_all["recall_bahaya"],
            ],
            "RF (B: Ada Tanda)": [
                metrik_rf_sign["accuracy"],
                metrik_rf_sign["macro_f1"],
                metrik_rf_sign["recall_aman"],
                metrik_rf_sign["recall_waspada"],
                metrik_rf_sign["recall_bahaya"],
            ],
            "Base (B: Ada Tanda)": [
                metrik_base_sign["accuracy"],
                metrik_base_sign["macro_f1"],
                metrik_base_sign["recall_aman"],
                metrik_base_sign["recall_waspada"],
                metrik_base_sign["recall_bahaya"],
            ],
        },
        index=["Accuracy", "Macro F1", "Recall Aman", "Recall Waspada", "Recall Bahaya"],
    )
    print(df_comp_varian.to_string())

    print("\n    --- Confusion Matrix Varian A (Semua Baris) ---")
    print("    [Random Forest - Varian A]")
    print(pd.DataFrame(metrik_rf_all["confusion_matrix"], index=KELAS_URUTAN, columns=KELAS_URUTAN).to_string())
    print("    [Baseline Tuned - Varian A]")
    print(pd.DataFrame(metrik_base_all["confusion_matrix"], index=KELAS_URUTAN, columns=KELAS_URUTAN).to_string())

    print("\n    --- Confusion Matrix Varian B (Hanya Ada Tanda) ---")
    print("    [Random Forest - Varian B]")
    print(pd.DataFrame(metrik_rf_sign["confusion_matrix"], index=KELAS_URUTAN, columns=KELAS_URUTAN).to_string())
    print("    [Baseline Tuned - Varian B]")
    print(pd.DataFrame(metrik_base_sign["confusion_matrix"], index=KELAS_URUTAN, columns=KELAS_URUTAN).to_string())

    # Simpan Gambar Confusion Matrix (2x2 Grid untuk Varian A & B)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    ConfusionMatrixDisplay(np.array(metrik_rf_all["confusion_matrix"]), display_labels=KELAS_URUTAN).plot(
        ax=axes[0, 0], cmap="Blues", colorbar=False
    )
    axes[0, 0].set_title("RF - Varian A (Semua Baris)")

    ConfusionMatrixDisplay(np.array(metrik_base_all["confusion_matrix"]), display_labels=KELAS_URUTAN).plot(
        ax=axes[0, 1], cmap="Oranges", colorbar=False
    )
    axes[0, 1].set_title("Baseline Tuned - Varian A (Semua Baris)")

    ConfusionMatrixDisplay(np.array(metrik_rf_sign["confusion_matrix"]), display_labels=KELAS_URUTAN).plot(
        ax=axes[1, 0], cmap="Greens", colorbar=False
    )
    axes[1, 0].set_title("RF - Varian B (Hanya Ada Tanda)")

    ConfusionMatrixDisplay(np.array(metrik_base_sign["confusion_matrix"]), display_labels=KELAS_URUTAN).plot(
        ax=axes[1, 1], cmap="Purples", colorbar=False
    )
    axes[1, 1].set_title("Baseline Tuned - Varian B (Hanya Ada Tanda)")

    plt.tight_layout()
    plt.savefig(OUT_PLOT_CM, dpi=150)
    plt.close(fig)

    # --------------------------------------------------------------------------
    # B.6 Feature Importance
    # --------------------------------------------------------------------------
    print("\n[4] Analisis Feature Importance (Random Forest Varian A)...")
    fi_df = pd.DataFrame(
        {"fitur": FITUR_COLS, "importance": model_rf_all.feature_importances_}
    ).sort_values("importance", ascending=False)
    print(fi_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fi_sorted = fi_df.sort_values("importance", ascending=True)
    ax.barh(fi_sorted["fitur"], fi_sorted["importance"], color="#2b5c8f")
    ax.set_xlabel("Gini Importance")
    ax.set_title("Feature Importance - Random Forest Peringatan Dini Drainase")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUT_PLOT_FI, dpi=150)
    plt.close(fig)

    # --------------------------------------------------------------------------
    # REVISI 4: Cross-Validation 5-Fold Per Skenario (Seluruh Data)
    # --------------------------------------------------------------------------
    print("\n[5] Cross-Validation 5-Fold Per Skenario (GroupKFold pada Seluruh Data)...")
    gkf_all = GroupKFold(n_splits=5)
    X_all, y_all = df[FITUR_COLS], df[TARGET_COL]
    groups_all = df["scenario_id"]

    cv_rf_acc, cv_rf_f1, cv_rf_rec_b = [], [], []
    cv_base_acc, cv_base_f1, cv_base_rec_b = [], [], []

    for tr_idx, te_idx in gkf_all.split(X_all, y_all, groups=groups_all):
        df_fold_tr = df.iloc[tr_idx]
        df_fold_te = df.iloc[te_idx]

        # Latih RF dengan parameter terbaik
        clf_cv = RandomForestClassifier(
            **best_params_all, class_weight="balanced", random_state=SEED, n_jobs=-1
        )
        clf_cv.fit(df_fold_tr[FITUR_COLS], df_fold_tr[TARGET_COL])
        pred_rf_fold = clf_cv.predict(df_fold_te[FITUR_COLS])

        # Latih ambang Baseline pada fold train agar bebas kebocoran data
        rules_fold, _ = tuning_baseline_grid_search(df_fold_tr)
        pred_base_fold = prediksi_baseline_aturan(df_fold_te, rules_fold)

        m_rf = hitung_metrik_lengkap(df_fold_te[TARGET_COL], pred_rf_fold)
        m_bs = hitung_metrik_lengkap(df_fold_te[TARGET_COL], pred_base_fold)

        cv_rf_acc.append(m_rf["accuracy"])
        cv_rf_f1.append(m_rf["macro_f1"])
        cv_rf_rec_b.append(m_rf["recall_bahaya"])

        cv_base_acc.append(m_bs["accuracy"])
        cv_base_f1.append(m_bs["macro_f1"])
        cv_base_rec_b.append(m_bs["recall_bahaya"])

    cv_summary = {
        "rf": {
            "accuracy_mean": round(float(np.mean(cv_rf_acc)), 4),
            "accuracy_std": round(float(np.std(cv_rf_acc)), 4),
            "macro_f1_mean": round(float(np.mean(cv_rf_f1)), 4),
            "macro_f1_std": round(float(np.std(cv_rf_f1)), 4),
            "recall_bahaya_mean": round(float(np.mean(cv_rf_rec_b)), 4),
            "recall_bahaya_std": round(float(np.std(cv_rf_rec_b)), 4),
        },
        "baseline": {
            "accuracy_mean": round(float(np.mean(cv_base_acc)), 4),
            "accuracy_std": round(float(np.std(cv_base_acc)), 4),
            "macro_f1_mean": round(float(np.mean(cv_base_f1)), 4),
            "macro_f1_std": round(float(np.std(cv_base_f1)), 4),
            "recall_bahaya_mean": round(float(np.mean(cv_base_rec_b)), 4),
            "recall_bahaya_std": round(float(np.std(cv_base_rec_b)), 4),
        },
    }

    print(
        f"    -> RF (5-Fold CV)       | Acc: {cv_summary['rf']['accuracy_mean']:.4f} ± {cv_summary['rf']['accuracy_std']:.4f} | "
        f"Macro F1: {cv_summary['rf']['macro_f1_mean']:.4f} ± {cv_summary['rf']['macro_f1_std']:.4f} | "
        f"Recall Bahaya: {cv_summary['rf']['recall_bahaya_mean']:.4f} ± {cv_summary['rf']['recall_bahaya_std']:.4f}"
    )
    print(
        f"    -> Baseline (5-Fold CV) | Acc: {cv_summary['baseline']['accuracy_mean']:.4f} ± {cv_summary['baseline']['accuracy_std']:.4f} | "
        f"Macro F1: {cv_summary['baseline']['macro_f1_mean']:.4f} ± {cv_summary['baseline']['macro_f1_std']:.4f} | "
        f"Recall Bahaya: {cv_summary['baseline']['recall_bahaya_mean']:.4f} ± {cv_summary['baseline']['recall_bahaya_std']:.4f}"
    )

    # --------------------------------------------------------------------------
    # REVISI 5: Lead Time Per Skenario Test & Rata-Rata
    # --------------------------------------------------------------------------
    print("\n[6] Analisis Lead Time Per Skenario Test (Sampai Level Mencapai 3)...")
    lt_stats = hitung_lead_time_detail(df_test, y_pred_rf_all, y_pred_base_all)
    print(
        f"    -> Jumlah skenario test mencapai level 3 : {lt_stats['jumlah_skenario_test_level3']} skenario "
        f"(RF terdeteksi: {lt_stats['rf_skenario_terdeteksi']}, Baseline terdeteksi: {lt_stats['baseline_skenario_terdeteksi']})"
    )
    if lt_stats["detail_per_skenario"]:
        df_lt = pd.DataFrame(lt_stats["detail_per_skenario"])
        print(df_lt.to_string(index=False))
    print(
        f"    -> Rata-rata Lead Time RF       : {lt_stats['rf_rata_lead_time_detik']} detik\n"
        f"    -> Rata-rata Lead Time Baseline : {lt_stats['baseline_rata_lead_time_detik']} detik"
    )

    # --------------------------------------------------------------------------
    # REVISI 6: Simpan Artefak Model, Fitur, Metrics & Cetak Ringkasan Satu Layar
    # --------------------------------------------------------------------------
    joblib.dump(model_rf_all, OUT_MODEL)
    with open(OUT_FEATURES, "w", encoding="utf-8") as f:
        json.dump({"features": FITUR_COLS, "classes": KELAS_URUTAN}, f, indent=2)

    all_metrics = {
        "best_params_rf_all": best_params_all,
        "best_params_rf_ada_tanda": best_params_sign,
        "best_rules_baseline_all": best_rules_all,
        "best_rules_baseline_ada_tanda": best_rules_sign,
        "evaluasi_test_varian_a_semua_baris": {
            "random_forest": metrik_rf_all,
            "baseline_tuned": metrik_base_all,
        },
        "evaluasi_test_varian_b_ada_tanda": {
            "random_forest": metrik_rf_sign,
            "baseline_tuned": metrik_base_sign,
        },
        "error_analysis_bahaya_test": {
            "total_aktual_bahaya": total_aktual_bahaya,
            "total_salah": total_salah_bahaya,
            "salah_jadi_waspada": salah_jadi_waspada,
            "salah_jadi_aman_fn_kritis": salah_jadi_aman,
            "fn_kritis_tanpa_tanda": fn_tanpa_tanda,
            "persen_fn_kritis_tanpa_tanda": round(pct_fn_tanpa_tanda, 2),
        },
        "cross_validation_5fold_group": cv_summary,
        "lead_time_test": lt_stats,
    }
    with open(OUT_METRICS, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    print("\n" + "=" * 75)
    print("RINGKASAN AKHIR EVALUASI (SATU LAYAR)")
    print("=" * 75)
    ringkasan_satu_layar = pd.DataFrame(
        [
            {
                "Evaluasi / Skenario": "Test - Varian A (Semua Baris)",
                "Model": "Random Forest",
                "Accuracy": f"{metrik_rf_all['accuracy']:.4f}",
                "Macro F1": f"{metrik_rf_all['macro_f1']:.4f}",
                "Recall Bahaya": f"{metrik_rf_all['recall_bahaya']:.4f}",
                "Lead Time": f"{lt_stats['rf_rata_lead_time_detik']} dtk",
            },
            {
                "Evaluasi / Skenario": "Test - Varian A (Semua Baris)",
                "Model": "Baseline Tuned",
                "Accuracy": f"{metrik_base_all['accuracy']:.4f}",
                "Macro F1": f"{metrik_base_all['macro_f1']:.4f}",
                "Recall Bahaya": f"{metrik_base_all['recall_bahaya']:.4f}",
                "Lead Time": f"{lt_stats['baseline_rata_lead_time_detik']} dtk",
            },
            {
                "Evaluasi / Skenario": "Test - Varian B (Ada Tanda)",
                "Model": "Random Forest",
                "Accuracy": f"{metrik_rf_sign['accuracy']:.4f}",
                "Macro F1": f"{metrik_rf_sign['macro_f1']:.4f}",
                "Recall Bahaya": f"{metrik_rf_sign['recall_bahaya']:.4f}",
                "Lead Time": "-",
            },
            {
                "Evaluasi / Skenario": "Test - Varian B (Ada Tanda)",
                "Model": "Baseline Tuned",
                "Accuracy": f"{metrik_base_sign['accuracy']:.4f}",
                "Macro F1": f"{metrik_base_sign['macro_f1']:.4f}",
                "Recall Bahaya": f"{metrik_base_sign['recall_bahaya']:.4f}",
                "Lead Time": "-",
            },
            {
                "Evaluasi / Skenario": "5-Fold GroupCV (60 Skenario)",
                "Model": "Random Forest",
                "Accuracy": f"{cv_summary['rf']['accuracy_mean']:.4f} ± {cv_summary['rf']['accuracy_std']:.4f}",
                "Macro F1": f"{cv_summary['rf']['macro_f1_mean']:.4f} ± {cv_summary['rf']['macro_f1_std']:.4f}",
                "Recall Bahaya": f"{cv_summary['rf']['recall_bahaya_mean']:.4f} ± {cv_summary['rf']['recall_bahaya_std']:.4f}",
                "Lead Time": "-",
            },
            {
                "Evaluasi / Skenario": "5-Fold GroupCV (60 Skenario)",
                "Model": "Baseline Tuned",
                "Accuracy": f"{cv_summary['baseline']['accuracy_mean']:.4f} ± {cv_summary['baseline']['accuracy_std']:.4f}",
                "Macro F1": f"{cv_summary['baseline']['macro_f1_mean']:.4f} ± {cv_summary['baseline']['macro_f1_std']:.4f}",
                "Recall Bahaya": f"{cv_summary['baseline']['recall_bahaya_mean']:.4f} ± {cv_summary['baseline']['recall_bahaya_std']:.4f}",
                "Lead Time": "-",
            },
        ]
    )
    print(ringkasan_satu_layar.to_string(index=False))
    print("-" * 75)
    print(f"Artefak tersimpan: {OUT_MODEL}, {OUT_FEATURES}, {OUT_METRICS}")
    print(f"Grafik tersimpan : {OUT_PLOT_SKENARIO}, {OUT_PLOT_CM}, {OUT_PLOT_FI}")


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
if __name__ == "__main__":
    df_dataset = pd.read_csv(INPUT_CSV)
    tahap_a_cek_dataset(df_dataset)
    tahap_b_latih_dan_evaluasi(df_dataset)