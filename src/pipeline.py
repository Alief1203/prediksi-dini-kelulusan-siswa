"""Alur end-to-end yang reproducible untuk proyek prediksi kelulusan siswa.

Mengintegrasikan:
- pemuatan & audit data (menghapus G1 dan G2 untuk mencegah target leakage),
- preprocessing di dalam ColumnTransformer + Pipeline,
- perbandingan baseline dan kandidat model pada 5-fold StratifiedKFold CV,
- seleksi model final berdasarkan bukti CV,
- evaluasi satu kali pada hold-out test serta analisis galat.
"""

from __future__ import annotations

import platform
import random
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "student-mat.csv"


def set_global_seed(seed: int = SEED) -> None:
    """Tetapkan seed acak global demi reproduksibilitas."""
    random.seed(seed)
    np.random.seed(seed)


def get_environment_info(seed: int = SEED) -> dict:
    """Catat versi Python, pustaka utama, dan seed."""
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": sns.__version__,
        "seed": seed,
    }


def load_and_prepare_data(data_path: Path | str = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Muat student-mat.csv, hapus fitur leaky G1/G2, dan bentuk target biner pass_fail."""
    df = pd.read_csv(data_path, sep=";")
    audit = {
        "n_rows_raw": int(df.shape[0]),
        "n_cols_raw": int(df.shape[1]),
        "missing_total": int(df.isnull().sum().sum()),
        "duplicates_raw": int(df.duplicated().sum()),
    }

    df = df.drop(columns=["G1", "G2"])
    df["pass_fail"] = (df["G3"] >= 10).astype(int)
    df = df.drop(columns=["G3"])

    X = df.drop(columns=["pass_fail"])
    y = df["pass_fail"]

    audit["n_features"] = int(X.shape[1])
    audit["n_pass"] = int((y == 1).sum())
    audit["n_fail"] = int((y == 0).sum())
    audit["pass_rate"] = round(float(y.mean()), 4)
    return X, y, audit


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = SEED):
    """Bagi data secara berstrata menjadi train (80%) dan hold-out test (20%)."""
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Bangun ColumnTransformer bebas leakage untuk fitur numerik dan kategorikal."""
    num_features = X.select_dtypes(include=["number"]).columns.tolist()
    cat_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", num_pipe, num_features),
        ("cat", cat_pipe, cat_features),
    ])


def build_candidate_pipelines(preprocessor: ColumnTransformer, seed: int = SEED) -> dict[str, Pipeline]:
    """Siapkan baseline dan kandidat model di dalam Pipeline identik."""
    estimators = {
        "DummyClassifier (Baseline)": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "DecisionTree (max_depth=5)": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "RandomForest (Tuned P12)": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=10,
            min_samples_leaf=1,
            max_features="sqrt",
            random_state=seed,
        ),
        "RandomForest (Regularized + Balanced)": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            max_features="sqrt",
            random_state=seed,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=seed,
        ),
        "MLPClassifier (32,) ES=True": MLPClassifier(
            hidden_layer_sizes=(32,),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=seed,
        ),
    }
    return {
        name: Pipeline([("preprocessor", preprocessor), ("model", est)])
        for name, est in estimators.items()
    }


def evaluate_candidates_cv(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int = SEED,
) -> pd.DataFrame:
    """Evaluasi semua kandidat pada 5-fold StratifiedKFold CV yang sama."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scoring = {
        "f1_macro": "f1_macro",
        "accuracy": "accuracy",
        "recall_fail": make_scorer(recall_score, pos_label=0),
        "f1_fail": make_scorer(f1_score, pos_label=0),
        "roc_auc": "roc_auc",
    }

    rows = []
    for name, pipe in pipelines.items():
        t0 = time.time()
        res = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=scoring, return_train_score=True
        )
        elapsed = time.time() - t0
        train_f1 = float(res["train_f1_macro"].mean())
        val_f1 = float(res["test_f1_macro"].mean())
        rows.append({
            "Model": name,
            "CV_Train_F1_Macro": round(train_f1, 4),
            "CV_Val_F1_Macro": round(val_f1, 4),
            "CV_Val_F1_Std": round(float(res["test_f1_macro"].std()), 4),
            "Gap_Train_CV": round(train_f1 - val_f1, 4),
            "CV_Accuracy": round(float(res["test_accuracy"].mean()), 4),
            "CV_Recall_Fail": round(float(res["test_recall_fail"].mean()), 4),
            "CV_F1_Fail": round(float(res["test_f1_fail"].mean()), 4),
            "CV_ROC_AUC": round(float(res["test_roc_auc"].mean()), 4),
            "Waktu_CV_Detik": round(elapsed, 3),
        })

    return pd.DataFrame(rows).sort_values("CV_Val_F1_Macro", ascending=False).reset_index(drop=True)


def evaluate_final_once(
    selected_name: str,
    selected_pipe: Pipeline,
    baseline_pipe: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict]:
    """Kunci pipeline final dari CV dan evaluasi satu kali pada hold-out test."""
    baseline_pipe.fit(X_train, y_train)
    selected_pipe.fit(X_train, y_train)

    results = []
    preds = {}
    for name, pipe in [("DummyClassifier (Baseline)", baseline_pipe), (selected_name, selected_pipe)]:
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        preds[name] = y_pred
        results.append({
            "Model": name,
            "Test_F1_Macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "Test_Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Test_Recall_Fail": round(float(recall_score(y_test, y_pred, pos_label=0)), 4),
            "Test_Precision_Fail": round(float(precision_score(y_test, y_pred, pos_label=0, zero_division=0)), 4),
            "Test_F1_Fail": round(float(f1_score(y_test, y_pred, pos_label=0)), 4),
            "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        })

    report_txt = classification_report(
        y_test, preds[selected_name], target_names=["Fail (0)", "Pass (1)"], zero_division=0
    )
    details = {
        "selected_name": selected_name,
        "y_pred_selected": preds[selected_name],
        "y_pred_baseline": preds["DummyClassifier (Baseline)"],
        "classification_report": report_txt,
        "cm_selected": confusion_matrix(y_test, preds[selected_name]),
    }
    return pd.DataFrame(results), details


def build_error_analysis(
    selected_pipe: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Lakukan analisis galat pada prediksi out-of-fold CV X_train."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    y_pred_oof = cross_val_predict(selected_pipe, X_train, y_train, cv=cv)
    cm_oof = confusion_matrix(y_train, y_pred_oof)
    tn, fp, fn, tp = cm_oof.ravel()

    err_df = X_train.copy()
    err_df["y_true"] = y_train.values
    err_df["y_pred"] = y_pred_oof
    err_df["outcome"] = np.select(
        [
            (err_df["y_true"] == 0) & (err_df["y_pred"] == 0),
            (err_df["y_true"] == 0) & (err_df["y_pred"] == 1),
            (err_df["y_true"] == 1) & (err_df["y_pred"] == 0),
            (err_df["y_true"] == 1) & (err_df["y_pred"] == 1),
        ],
        ["TN (Fail benar)", "FP (Fail->Pass)", "FN (Pass->Fail)", "TP (Pass benar)"],
        default="Other",
    )

    segmen_stats = (
        err_df.groupby("outcome")[["absences", "failures", "studytime", "age"]]
        .agg(["count", "mean"])
        .round(2)
    )

    # Segmen spesifik: siswa dengan failures == 0 namun tetap gagal (FP tinggi)
    fail_no_hist = err_df[(err_df["y_true"] == 0) & (err_df["failures"] == 0)]
    fp_no_hist = int((fail_no_hist["y_pred"] == 1).sum())

    # Segmen spesifik: siswa dengan absences >= 10
    high_abs = err_df[err_df["absences"] >= 10]
    high_abs_err = int((high_abs["y_true"] != high_abs["y_pred"]).sum())

    analisis_tbl = pd.DataFrame([
        {
            "contoh_atau_segmen": f"FP pada siswa Fail tanpa riwayat gagal (failures=0): {fp_no_hist}/{len(fail_no_hist)}",
            "bukti": f"Dari {len(fail_no_hist)} siswa Fail dengan failures=0 di OOF CV, {fp_no_hist} ({fp_no_hist/max(len(fail_no_hist),1):.1%}) diprediksi Pass.",
            "kemungkinan_penyebab": "Tanpa G1/G2, model sangat mengandalkan riwayat failures lampau; siswa yang baru pertama kali gagal sulit dibedakan dari siswa Pass.",
            "kategori_masalah": "Data & representasi — kehilangan sinyal nilai interim awal semester.",
            "usulan_uji": "Tambahkan fitur kuis/tugas awal semester non-leaky atau survei motivasi belajar.",
        },
        {
            "contoh_atau_segmen": f"Kesalahan pada segmen absensi tinggi (absences >= 10): {high_abs_err}/{len(high_abs)}",
            "bukti": f"Pada {len(high_abs)} siswa dengan absences >= 10, terjadi {high_abs_err} kesalahan prediksi ({high_abs_err/max(len(high_abs),1):.1%}); rata-rata absences pada FP={err_df[err_df['outcome']=='FP (Fail->Pass)']['absences'].mean():.2f}.",
            "kemungkinan_penyebab": "Sebagian siswa absensi tinggi tetap lulus (Pass) karena dukungan belajar di luar sekolah (paid/famsup), menciptakan tumpang tindih batas keputusan.",
            "kategori_masalah": "Model & batas keputusan — interaksi non-linear absensi dengan dukungan belajar belum terpisah sempurna.",
            "usulan_uji": "Uji fitur interaksi absences * studytime serta kalibrasi threshold berbasis rasio biaya FP:FN.",
        },
        {
            "contoh_atau_segmen": f"Trade-off False Negative (Pass->Fail): {fn} dari {fn+tp} siswa Pass",
            "bukti": f"Confusion Matrix OOF CV mencatat FN={fn} ({fn/(fn+tp):.1%} dari kelas Pass) dan FP={fp} ({fp/(tn+fp):.1%} dari kelas Fail).",
            "kemungkinan_penyebab": "Pembobotan kelas seimbang (balanced_subsample) menggeser batas agar lebih sensitif mendeteksi Fail, sehingga siswa borderline lulus (G3=10-11) ikut tertandai berisiko.",
            "kategori_masalah": "Threshold & biaya asimetris — sensitivitas kelas Fail menaikkan false alarm pada siswa borderline Pass.",
            "usulan_uji": "Terapkan cost-sensitive threshold tuning (rasio biaya konselor sekolah) pada probabilitas out-of-fold.",
        },
    ])
    return analisis_tbl, segmen_stats, cm_oof


def save_figures(
    cv_df: pd.DataFrame,
    cm_test: np.ndarray,
    selected_name: str,
    fig_dir: Path,
) -> list[Path]:
    """Buat dan simpan grafik siap artikel UAS ke outputs/figures/."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    # Gambar 1: Perbandingan CV F1-macro (dan Gap Overfitting) seluruh model
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    plot_df = cv_df.sort_values("CV_Val_F1_Macro", ascending=True)
    colors = ["#2ecc71" if m == selected_name else ("#95a5a6" if "Dummy" in m else "#3498db") for m in plot_df["Model"]]

    bars = axes[0].barh(plot_df["Model"], plot_df["CV_Val_F1_Macro"], xerr=plot_df["CV_Val_F1_Std"], color=colors, edgecolor="black", alpha=0.88, capsize=3)
    for bar, val, std in zip(bars, plot_df["CV_Val_F1_Macro"], plot_df["CV_Val_F1_Std"]):
        axes[0].text(val + std + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
    axes[0].set_xlim(0.3, 0.80)
    axes[0].set_xlabel("Mean F1-macro (5-fold Stratified CV)")
    axes[0].set_title("Perbandingan Kinerja CV Antar-Model\n(Partisi: X_train 316 sampel, 5-fold CV)")
    axes[0].grid(axis="x", alpha=0.3)

    # Panel kanan: Recall kelas Fail vs Gap Train-CV
    x = np.arange(len(plot_df))
    w = 0.36
    axes[1].barh(x - w / 2, plot_df["CV_Recall_Fail"], height=w, label="CV Recall Kelas Fail", color="#e67e22", alpha=0.88)
    axes[1].barh(x + w / 2, plot_df["Gap_Train_CV"], height=w, label="Gap Overfitting (Train - CV)", color="#e74c3c", alpha=0.82)
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(["" for _ in x])
    axes[1].set_xlabel("Skor / Selisih")
    axes[1].set_title("Sensitivitas Kelas Fail vs Indikasi Overfitting\n(Partisi: X_train 316 sampel, 5-fold CV)")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    p1 = fig_dir / "fig1_perbandingan_model_cv.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # Gambar 2: Confusion Matrix Hold-Out Test Final
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm_test, display_labels=["Fail (0)", "Pass (1)"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix Evaluasi Test Final\n{selected_name} (n_test = 79)", fontweight="bold")
    plt.tight_layout()
    p2 = fig_dir / "fig2_confusion_matrix_test_final.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    return saved


def run_end_to_end(project_root: Path = PROJECT_ROOT) -> dict:
    """Jalankan seluruh pipeline end-to-end dan simpan tabel serta grafik keluaran."""
    set_global_seed(SEED)
    env_info = get_environment_info(SEED)
    X, y, audit = load_and_prepare_data(project_root / "data" / "raw" / "student-mat.csv")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, seed=SEED)

    preprocessor = build_preprocessor(X_train)
    pipelines = build_candidate_pipelines(preprocessor, seed=SEED)
    cv_df = evaluate_candidates_cv(pipelines, X_train, y_train, seed=SEED)

    # Pilih model terbaik dari CV (bukan dari test!)
    selected_name = str(cv_df.iloc[0]["Model"])
    selected_pipe = pipelines[selected_name]
    baseline_pipe = pipelines["DummyClassifier (Baseline)"]

    test_df, test_details = evaluate_final_once(
        selected_name, selected_pipe, baseline_pipe, X_train, y_train, X_test, y_test
    )
    error_df, segmen_stats, cm_oof = build_error_analysis(selected_pipe, X_train, y_train, seed=SEED)

    tables_dir = project_root / "outputs" / "tables"
    figures_dir = project_root / "outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(tables_dir / "tabel1_perbandingan_cv.csv", index=False)
    test_df.to_csv(tables_dir / "tabel2_evaluasi_test_final.csv", index=False)
    error_df.to_csv(tables_dir / "tabel3_analisis_kesalahan.csv", index=False)
    saved_figs = save_figures(cv_df, test_details["cm_selected"], selected_name, figures_dir)

    return {
        "env_info": env_info,
        "audit": audit,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "cv_df": cv_df,
        "selected_name": selected_name,
        "selected_pipe": selected_pipe,
        "test_df": test_df,
        "test_details": test_details,
        "error_df": error_df,
        "segmen_stats": segmen_stats,
        "cm_oof": cm_oof,
        "saved_figs": saved_figs,
    }


if __name__ == "__main__":
    res = run_end_to_end()
    print("=== Lingkup Lingkungan & Seed ===")
    print(res["env_info"])
    print("\n=== Audit Data ===")
    print(res["audit"])
    print("\n=== Tabel 1: Perbandingan Model (5-fold Stratified CV, X_train=316) ===")
    print(res["cv_df"].to_string(index=False))
    print(f"\n>>> Model Terpilih dari CV: {res['selected_name']}")
    print("\n=== Tabel 2: Evaluasi Final Hold-Out Test (1x, n_test=79) ===")
    print(res["test_df"].to_string(index=False))
    print("\n=== Classification Report (Test Final) ===")
    print(res["test_details"]["classification_report"])
    print("=== Tabel 3: Analisis Kesalahan (OOF CV) ===")
    print(res["error_df"][["contoh_atau_segmen", "kategori_masalah"]].to_string(index=False))
