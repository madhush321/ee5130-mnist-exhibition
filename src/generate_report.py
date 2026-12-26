"""Generate a strictly data-grounded Markdown report summary from saved CSV/JSON files."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT, RESULTS_DIR


def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        vals = []
        for v in row:
            if isinstance(v, float):
                vals.append("N/A" if pd.isna(v) else f"{v:.4f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def generate_results_summary() -> Path:
    lines = [
        "# EE5130 MNIST Mini Project — Verified Experimental Results Summary",
        "",
        "Every number below is read directly from the generated CSV/JSON artifacts in `results/`.",
        "",
    ]

    env_path = RESULTS_DIR / "environment.json"
    if env_path.exists():
        env = json.loads(env_path.read_text(encoding="utf-8"))
        lines += [
            "## 1. Environment & Reproducibility Protocol",
            "",
            f"- **Random seed**: `{env['seed']}`",
            f"- **Platform**: `{env['platform']}`",
            f"- **CPU**: `{env['processor']}` ({env['cpu_physical_cores']} physical / {env['cpu_logical_cores']} logical cores)",
            f"- **RAM**: `{env['ram_total_gb']} GB`",
            f"- **Python**: `{env['python_version']}`",
            f"- **TF GPUs**: `{env.get('tf_gpus', [])}`",
            f"- **Splits**: official 60,000 train -> `{env['splits']['train_split']}` train / `{env['splits']['val_split']}` val (stratified), `{env['splits']['official_test']}` official test (held out strictly for final evaluation).",
            "",
        ]

    pca_path = RESULTS_DIR / "pca_summary.json"
    if pca_path.exists():
        ps = json.loads(pca_path.read_text(encoding="utf-8"))
        lines += [
            "## 2. Feature Extraction Summary (Fitted on Train Only)",
            "",
            f"- **PCA cumulative explained variance**: `{ps['pca_cumulative_explained_variance']}`",
            f"- **HOG config**: `{ps['hog_config']}`",
            "",
        ]

    ae_path = RESULTS_DIR / "autoencoder_summary.json"
    if ae_path.exists():
        ae = json.loads(ae_path.read_text(encoding="utf-8"))
        lines += [
            f"- **Autoencoder**: `{ae['architecture']}`, labels used: `{ae['labels_used']}`, epochs run: `{ae['epochs_run']}`, train MSE: `{ae['train_mse']:.6f}`, val MSE: `{ae['val_mse']:.6f}`, test MSE: `{ae['test_mse']:.6f}`, train time: `{ae['train_time_sec']}s`",
            "",
        ]

    clf_test_path = RESULTS_DIR / "classification_test_results.csv"
    if clf_test_path.exists():
        df_c = pd.read_csv(clf_test_path)
        cols = [
            "model",
            "feature",
            "n_train_fit",
            "val_accuracy",
            "test_accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "f1_weighted",
            "roc_auc_ovr_macro",
            "train_time_sec",
            "infer_ms_per_1000",
            "model_size_kb",
        ]
        lines += [
            "## 3. Part A — Classification Final Test Results (Official 10,000 Test Set)",
            "",
            _md_table(df_c[cols]),
            "",
        ]

    feat_path = RESULTS_DIR / "classification_feature_comparison.csv"
    if feat_path.exists():
        df_f = pd.read_csv(feat_path)
        piv = df_f.pivot(index="model", columns="feature", values="val_accuracy").reset_index()
        lines += [
            "### 3.1 Feature Representation Comparison (Shared 15,000 Train -> 10,000 Val)",
            "",
            _md_table(piv),
            "",
        ]

    conf_path = RESULTS_DIR / "classification_confused_pairs.csv"
    if conf_path.exists():
        df_cf = pd.read_csv(conf_path)
        top_cf = df_cf[df_cf["rank"] <= 3][["model", "rank", "true_digit", "pred_digit", "count", "pct_of_true_digit"]]
        lines += [
            "### 3.2 Top-3 Most-Confused Digit Pairs per Final Classifier",
            "",
            _md_table(top_cf),
            "",
        ]

    clu_path = RESULTS_DIR / "clustering_main_comparison.csv"
    if clu_path.exists():
        df_clu = pd.read_csv(clu_path)
        cols = [
            "algorithm",
            "feature",
            "params",
            "n_clusters_found",
            "n_noise",
            "noise_pct",
            "silhouette",
            "davies_bouldin",
            "calinski_harabasz",
            "wcss",
            "ari",
            "nmi",
            "homogeneity",
            "completeness",
            "v_measure",
            "fit_time_sec",
        ]
        lines += [
            "## 4. Part B — Unsupervised Clustering Results (Shared n=5,000, NO Labels in Fit)",
            "",
            "> **Important Note:** Internal metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz, WCSS) depend on the scale and geometry of the feature space. They are **NOT directly comparable across different feature spaces** (`raw`, `norm`, `pca_50`, `ae_32`); compare them only across algorithms inside the **same** feature space.",
            "",
            _md_table(df_clu[cols]),
            "",
        ]

    full_clu_path = RESULTS_DIR / "clustering_full50k_scalability.csv"
    if full_clu_path.exists():
        df_fc = pd.read_csv(full_clu_path)
        lines += [
            "### 4.1 Full 50,000-Sample Clustering Scalability Check",
            "",
            _md_table(df_fc),
            "",
        ]

    out_path = PROJECT_ROOT / "RESULTS_SUMMARY.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
