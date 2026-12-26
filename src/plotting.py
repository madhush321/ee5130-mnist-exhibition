"""Publication-quality matplotlib visualisations for EE5130 MNIST Mini Project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (
    CLF_FIGURES_DIR,
    CLU_FIGURES_DIR,
    DATA_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
)
from .data_utils import MNISTData
from .features import FeatureStore

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dataset_and_features(data: MNISTData, features: FeatureStore) -> None:
    """Plot MNIST sample grid, class distribution, PCA cumulative variance, and AE reconstructions."""
    # 1. Sample images grid (5 examples per digit 0..9 from training split)
    fig, axes = plt.subplots(10, 8, figsize=(8.5, 10.5))
    for d in range(10):
        idxs = np.where(data.y_train == d)[0][:8]
        for j, idx in enumerate(idxs):
            ax = axes[d, j]
            ax.imshow(data.X_train_raw[idx].reshape(28, 28), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"Digit {d}", rotation=0, labelpad=26, va="center", fontsize=9)
    fig.suptitle("MNIST Training Set Sample Images (50,000 Train Split)", y=1.005, fontsize=12)
    _save_fig(fig, FIGURES_DIR / "mnist_sample_grid.png")

    # 2. Class distribution across Train / Val / Test
    digits = np.arange(10)
    tr_cnt = np.array([(data.y_train == d).sum() for d in digits])
    va_cnt = np.array([(data.y_val == d).sum() for d in digits])
    te_cnt = np.array([(data.y_test == d).sum() for d in digits])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.27
    ax.bar(digits - w, tr_cnt, width=w, label="Train (50,000)")
    ax.bar(digits, va_cnt, width=w, label="Validation (10,000)")
    ax.bar(digits + w, te_cnt, width=w, label="Test (10,000)")
    ax.set_xticks(digits)
    ax.set_xlabel("Digit Class")
    ax.set_ylabel("Number of Images")
    ax.set_title("Official MNIST Partition & Stratified Validation Class Counts")
    ax.legend()
    _save_fig(fig, FIGURES_DIR / "mnist_class_distribution.png")

    # 3. PCA cumulative explained variance curve
    cum_evr = np.cumsum(features.pca_full_evr)
    ks = np.arange(1, len(cum_evr) + 1)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(ks, cum_evr * 100.0, linewidth=2.0, color="#1f77b4")
    for k in [30, 50, 100, 150]:
        if k <= len(cum_evr):
            val = cum_evr[k - 1] * 100.0
            ax.scatter([k], [val], color="#d62728", zorder=5)
            ax.annotate(f"k={k}\n{val:.1f}%", (k, val), textcoords="offset points", xytext=(6, -18), fontsize=8)
    ax.axhline(90, color="gray", linestyle="--", linewidth=1, label="90% variance")
    ax.axhline(95, color="black", linestyle=":", linewidth=1, label="95% variance")
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("PCA Cumulative Explained Variance (Fitted on 50,000 Train Images Only)")
    ax.legend(loc="lower right")
    _save_fig(fig, FIGURES_DIR / "pca_explained_variance.png")

    # 4. Autoencoder reconstructions & training loss curve
    ae_hist_path = RESULTS_DIR / "autoencoder_history.csv"
    ae_cache_path = DATA_DIR / "ae_latent_d32.npz"
    if ae_hist_path.exists() and ae_cache_path.exists():
        hist = pd.read_csv(ae_hist_path)
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ax.plot(hist["epoch"], hist["loss"], label="Train MSE", linewidth=2)
        ax.plot(hist["epoch"], hist["val_loss"], label="Val MSE (early stopping)", linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Reconstruction MSE")
        ax.set_title("Unsupervised Autoencoder (d=32) Reconstruction Loss Curve")
        ax.legend()
        _save_fig(fig, FIGURES_DIR / "autoencoder_loss_curve.png")

        d = np.load(ae_cache_path)
        orig = d["val_orig_sample"]
        recon = d["val_recon_sample"]
        n_show = min(10, len(orig))
        fig, axes = plt.subplots(2, n_show, figsize=(11, 2.6))
        for j in range(n_show):
            axes[0, j].imshow(orig[j].reshape(28, 28), cmap="gray")
            axes[0, j].set_xticks([])
            axes[0, j].set_yticks([])
            axes[1, j].imshow(recon[j].reshape(28, 28), cmap="gray")
            axes[1, j].set_xticks([])
            axes[1, j].set_yticks([])
        axes[0, 0].set_ylabel("Original", fontsize=9)
        axes[1, 0].set_ylabel("Recon", fontsize=9)
        fig.suptitle("Autoencoder Validation Reconstructions (Latent Dim = 32, No Labels)", y=1.02)
        _save_fig(fig, FIGURES_DIR / "autoencoder_reconstructions.png")


def plot_classification_results(data: MNISTData) -> None:
    """Generate all classification figures strictly from saved CSV/JSON/NPZ outputs."""
    feat_path = RESULTS_DIR / "classification_feature_comparison.csv"
    if feat_path.exists():
        df_f = pd.read_csv(feat_path)
        order_f = ["raw", "norm", "pca_30", "pca_50", "pca_100", "pca_150", "hog"]
        piv = df_f.pivot(index="model", columns="feature", values="val_accuracy")
        cols = [c for c in order_f if c in piv.columns]
        piv = piv[cols]
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        mat = piv.values.astype(float)
        im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=np.nanmin(mat), vmax=np.nanmax(mat))
        ax.set_xticks(np.arange(len(cols)))
        ax.set_xticklabels(cols)
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels(piv.index)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if np.isfinite(val):
                    color = "white" if val > (np.nanmin(mat) + 0.65 * (np.nanmax(mat) - np.nanmin(mat))) else "black"
                    ax.text(j, i, f"{val*100:.1f}%", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=ax, label="Validation Accuracy")
        ax.set_title("Classification Validation Accuracy by Feature Representation\n(Shared 15,000 Train Subset -> 10,000 Val Split)")
        _save_fig(fig, CLF_FIGURES_DIR / "feature_comparison_heatmap.png")

    test_path = RESULTS_DIR / "classification_test_results.csv"
    if not test_path.exists():
        return
    df_t = pd.read_csv(test_path).sort_values("test_accuracy", ascending=True)

    # 1. Final test accuracy & F1-macro horizontal bar chart
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    y_pos = np.arange(len(df_t))
    labels = [f"{r.model} ({r.feature})" for r in df_t.itertuples()]
    ax.barh(y_pos + 0.18, df_t["test_accuracy"] * 100, height=0.35, label="Test Accuracy (%)", color="#1f77b4")
    ax.barh(y_pos - 0.18, df_t["f1_macro"] * 100, height=0.35, label="F1 Macro (%)", color="#ff7f0e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    for i, r in enumerate(df_t.itertuples()):
        ax.text(r.test_accuracy * 100 + 0.2, i + 0.18, f"{r.test_accuracy*100:.2f}%", va="center", fontsize=7.5)
    ax.set_xlim(min(50.0, float(df_t["test_accuracy"].min() * 100) - 5), 102.5)
    ax.set_xlabel("Score (%)")
    ax.set_title("Final Official Test Set Performance (10,000 Held-Out Images)")
    ax.legend(loc="lower right")
    _save_fig(fig, CLF_FIGURES_DIR / "test_accuracy_f1_comparison.png")

    # 2. Accuracy vs Training Time & Accuracy vs Model Size
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    for r in df_t.itertuples():
        axes[0].scatter(max(r.train_time_sec, 0.05), r.test_accuracy * 100, s=75)
        axes[0].annotate(r.model, (max(r.train_time_sec, 0.05), r.test_accuracy * 100), fontsize=7.3, xytext=(4, 2), textcoords="offset points")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Training Time (s, log scale)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_title("Accuracy vs Training Time")

    for r in df_t.itertuples():
        kb = max(r.model_size_kb, 1.0)
        axes[1].scatter(kb, r.test_accuracy * 100, s=75)
        axes[1].annotate(r.model, (kb, r.test_accuracy * 100), fontsize=7.3, xytext=(4, 2), textcoords="offset points")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Saved Model Size (KB, log scale)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_title("Accuracy vs Model Size")
    fig.suptitle("Classification Trade-offs on Official MNIST Test Set", y=1.02)
    _save_fig(fig, CLF_FIGURES_DIR / "accuracy_vs_cost_tradeoffs.png")

    # 3. Inference time bar chart
    df_inf = df_t.sort_values("infer_ms_per_1000", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh([f"{r.model}" for r in df_inf.itertuples()], df_inf["infer_ms_per_1000"], color="#2ca02c")
    ax.set_xlabel("Inference Time (ms per 1,000 test images)")
    ax.set_title("Test Inference Latency Across Final Classifiers")
    ax.set_xscale("log")
    _save_fig(fig, CLF_FIGURES_DIR / "inference_time_comparison.png")

    # 4. Confusion matrix grid for ALL final models
    cm_dir = RESULTS_DIR / "confusion_matrices"
    models_desc = df_t.sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    n_m = len(models_desc)
    ncols = 4
    nrows = int(np.ceil(n_m / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 3.6 * nrows))
    axes_flat = np.array(axes).ravel()
    for i, r in enumerate(models_desc.itertuples()):
        ax = axes_flat[i]
        cm_file = cm_dir / f"cm_{r.model_key}.csv"
        if cm_file.exists():
            cm = pd.read_csv(cm_file, index_col=0).values
            # Normalize per row for readability while showing raw counts on diagonal/off-diagonal
            cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
            for ti in range(10):
                for pi in range(10):
                    if cm[ti, pi] > 0:
                        txt_color = "white" if cm_pct[ti, pi] > 0.5 else "black"
                        ax.text(pi, ti, str(cm[ti, pi]), ha="center", va="center", color=txt_color, fontsize=6.0)
            ax.set_xticks(range(10))
            ax.set_yticks(range(10))
            ax.set_title(f"{r.model}\nacc={r.test_accuracy*100:.2f}%", fontsize=9)
            ax.set_xlabel("Pred", fontsize=8)
            ax.set_ylabel("True", fontsize=8)
            ax.grid(False)
    for j in range(n_m, len(axes_flat)):
        axes_flat[j].axis("off")
    fig.suptitle("Confusion Matrices on Official Test Set (10,000 Images)", y=1.01, fontsize=13)
    _save_fig(fig, CLF_FIGURES_DIR / "confusion_matrices_grid.png")

    # Individual high-res confusion matrix for top-3 models
    for r in models_desc.head(3).itertuples():
        cm_file = cm_dir / f"cm_{r.model_key}.csv"
        if cm_file.exists():
            cm = pd.read_csv(cm_file, index_col=0).values
            cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            fig, ax = plt.subplots(figsize=(6.5, 5.5))
            im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
            for ti in range(10):
                for pi in range(10):
                    txt_color = "white" if cm_pct[ti, pi] > 0.5 else "black"
                    ax.text(pi, ti, str(cm[ti, pi]), ha="center", va="center", color=txt_color, fontsize=8)
            ax.set_xticks(range(10))
            ax.set_yticks(range(10))
            ax.set_xlabel("Predicted Digit")
            ax.set_ylabel("True Digit")
            ax.set_title(f"{r.model} ({r.feature}) Confusion Matrix\nTest Acc = {r.test_accuracy*100:.2f}%")
            ax.grid(False)
            fig.colorbar(im, ax=ax, label="Row-Normalized Recall")
            _save_fig(fig, CLF_FIGURES_DIR / f"cm_{r.model_key}.png")

    # 5. Per-digit F1 heatmap across all models
    pd_path = RESULTS_DIR / "classification_per_digit_metrics.csv"
    if pd_path.exists():
        df_pd = pd.read_csv(pd_path)
        piv_pd = df_pd.pivot(index="model", columns="digit", values="f1")
        # Order rows by overall test accuracy desc
        model_order = [m for m in models_desc["model"].tolist() if m in piv_pd.index]
        piv_pd = piv_pd.loc[model_order]
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        vals = piv_pd.values
        im = ax.imshow(vals, cmap="RdYlGn", aspect="auto", vmin=max(0.5, float(vals.min())), vmax=1.0)
        ax.set_xticks(range(10))
        ax.set_xticklabels([f"Digit {d}" for d in range(10)])
        ax.set_yticks(range(len(piv_pd.index)))
        ax.set_yticklabels(piv_pd.index)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                ax.text(j, i, f"{vals[i,j]*100:.1f}%", ha="center", va="center", fontsize=7.5)
        fig.colorbar(im, ax=ax, label="Per-Digit F1 Score")
        ax.set_title("Per-Digit F1 Score Across Final Classifiers (Test Set)")
        ax.grid(False)
        _save_fig(fig, CLF_FIGURES_DIR / "per_digit_f1_heatmap.png")

    # 6. Macro One-vs-Rest ROC curves
    roc_path = RESULTS_DIR / "classification_roc_curves.json"
    if roc_path.exists():
        with open(roc_path, "r", encoding="utf-8") as f:
            roc_data = json.load(f)
        fig, ax = plt.subplots(figsize=(8.0, 6.2))
        for r in models_desc.itertuples():
            if r.model_key in roc_data:
                rd = roc_data[r.model_key]
                ax.plot(rd["fpr_grid"], rd["mean_tpr"], linewidth=1.8, label=f"{r.model} (AUC={rd['macro_auc']:.4f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (0.5000)")
        ax.set_xlim(-0.005, 0.25)
        ax.set_ylim(0.75, 1.005)
        ax.set_xlabel("False Positive Rate (zoomed: 0 to 0.25)")
        ax.set_ylabel("Macro-Average True Positive Rate (0.75 to 1.0)")
        ax.set_title("One-vs-Rest Macro-Average ROC Curves (Official Test Set)")
        ax.legend(loc="lower right", fontsize=8)
        _save_fig(fig, CLF_FIGURES_DIR / "roc_curves_macro_ovr.png")

    # 7. Learning curves (classical sample-size curves + MLP/CNN epoch curves)
    lc_path = RESULTS_DIR / "classification_learning_curves.csv"
    if lc_path.exists():
        df_lc = pd.read_csv(lc_path)
        if len(df_lc) > 0:
            fig, ax = plt.subplots(figsize=(9, 5.2))
            for mname, grp in df_lc.groupby("model"):
                grp = grp.sort_values("train_size")
                ax.plot(grp["train_size"], grp["val_accuracy"] * 100, marker="o", linewidth=1.8, label=mname)
            ax.set_xlabel("Training Set Size (samples)")
            ax.set_ylabel("Validation Accuracy (%)")
            ax.set_title("Classical Model Learning Curves (Validation Accuracy vs Training Size)")
            ax.legend(loc="lower right", fontsize=8)
            _save_fig(fig, CLF_FIGURES_DIR / "classical_learning_curves.png")

    for nn_key, nn_title in [("mlp", "MLP (Keras)"), ("cnn", "CNN (Keras)")]:
        hp = RESULTS_DIR / f"{nn_key}_learning_curve.csv"
        if hp.exists():
            h = pd.read_csv(hp)
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
            axes[0].plot(h["epoch"], h["loss"], marker="o", label="Train Loss")
            axes[0].plot(h["epoch"], h["val_loss"], marker="o", label="Val Loss")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Cross-Entropy Loss")
            axes[0].set_title(f"{nn_title} Loss Curve")
            axes[0].legend()
            axes[1].plot(h["epoch"], h["accuracy"] * 100, marker="o", label="Train Acc")
            axes[1].plot(h["epoch"], h["val_accuracy"] * 100, marker="o", label="Val Acc")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("Accuracy (%)")
            axes[1].set_title(f"{nn_title} Accuracy Curve")
            axes[1].legend()
            fig.suptitle(f"{nn_title} Training Dynamics (Best Validation Configuration)", y=1.02)
            _save_fig(fig, CLF_FIGURES_DIR / f"{nn_key}_learning_curve.png")

    # 8. Most-confused digit pairs with example misclassified test images (for top-3 models)
    err_path = DATA_DIR / "classification_error_examples.npz"
    if err_path.exists():
        ed = np.load(err_path)
        for r in models_desc.head(3).itertuples():
            key = r.model_key
            if f"{key}_idx" not in ed.files:
                continue
            idxs = ed[f"{key}_idx"]
            preds = ed[f"{key}_pred"]
            trues = ed[f"{key}_true"]
            n_show = min(20, len(idxs))
            if n_show == 0:
                continue
            fig, axes = plt.subplots(4, 5, figsize=(9.5, 7.6))
            for i in range(20):
                ax = axes.ravel()[i]
                if i < n_show:
                    ti = idxs[i]
                    ax.imshow(data.X_test_raw[ti].reshape(28, 28), cmap="gray")
                    ax.set_title(f"T:{trues[i]} P:{preds[i]}", fontsize=8.5, color="#b22222")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                if i >= n_show:
                    ax.axis("off")
            fig.suptitle(f"{r.model} ({r.feature}) — Sample Misclassified Test Images (Total Errors: {len(idxs)} / 10,000)", y=1.01)
            _save_fig(fig, CLF_FIGURES_DIR / f"error_examples_{key}.png")


def plot_clustering_results(data: MNISTData) -> None:
    """Generate all clustering comparison, sweep, distribution, representative, and 2D projection plots."""
    main_path = RESULTS_DIR / "clustering_main_comparison.csv"
    if not main_path.exists():
        return
    df_m = pd.read_csv(main_path)

    # 1. External metrics (ARI & NMI) across 6 algorithms x 4 features (comparable across spaces!)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    algos = df_m["algorithm"].unique().tolist()
    feats = [f for f in ["raw", "norm", "pca_50", "ae_32"] if f in df_m["feature"].unique()]
    x = np.arange(len(algos))
    w = 0.2
    for j, f in enumerate(feats):
        sub_f = df_m[df_m["feature"] == f].set_index("algorithm")
        aris = [sub_f.loc[a, "ari"] if a in sub_f.index else np.nan for a in algos]
        nmis = [sub_f.loc[a, "nmi"] if a in sub_f.index else np.nan for a in algos]
        axes[0].bar(x + (j - 1.5) * w, aris, width=w, label=f)
        axes[1].bar(x + (j - 1.5) * w, nmis, width=w, label=f)
    for ax, title in [(axes[0], "Adjusted Rand Index (ARI, Post-Hoc)"), (axes[1], "Normalized Mutual Info (NMI, Post-Hoc)")]:
        ax.set_xticks(x)
        ax.set_xticklabels(algos, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.legend(title="Feature")
    fig.suptitle("Clustering External Alignment Across Algorithms & Feature Spaces (Shared n=5,000, No Labels in Fit)", y=1.02)
    _save_fig(fig, CLU_FIGURES_DIR / "external_metrics_comparison.png")

    # 2. Internal metrics WITHIN each feature space (separate panels to prevent improper cross-space comparison!)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    for ax, feat in zip(axes.ravel(), feats):
        sub_f = df_m[df_m["feature"] == feat]
        vals = sub_f["silhouette"].fillna(0.0).values
        colors = ["#1f77b4" if not np.isnan(v) else "#cccccc" for v in sub_f["silhouette"].values]
        ax.bar(sub_f["algorithm"], vals, color=colors)
        ax.set_title(f"Silhouette Score INSIDE '{feat}' space ONLY")
        ax.set_ylabel("Silhouette Score")
        ax.tick_params(axis="x", rotation=22, labelsize=8)
        for idx, (a, v) in enumerate(zip(sub_f["algorithm"], sub_f["silhouette"])):
            txt = f"{v:.3f}" if pd.notna(v) else "N/A"
            ax.text(idx, (v if pd.notna(v) else 0) + 0.008, txt, ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("Internal Metric (Silhouette) — Separate Panels Because Scores Across Different Feature Spaces Are NOT Directly Comparable", y=1.01, fontsize=10.5)
    _save_fig(fig, CLU_FIGURES_DIR / "internal_silhouette_per_space.png")

    # 3. k-sweep curves on pca_50 and ae_32
    sw_path = RESULTS_DIR / "clustering_k_sweep.csv"
    if sw_path.exists():
        df_sw = pd.read_csv(sw_path)
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
        for col, feat in enumerate(["pca_50", "ae_32"]):
            sf = df_sw[df_sw["feature"] == feat]
            for algo, grp in sf.groupby("algorithm"):
                grp = grp.sort_values("k")
                axes[0, col].plot(grp["k"], grp["ari"], marker="o", label=algo)
                axes[1, col].plot(grp["k"], grp["silhouette"], marker="o", label=algo)
            axes[0, col].set_title(f"ARI vs Cluster Count k ({feat})")
            axes[0, col].set_ylabel("ARI (Post-Hoc)")
            axes[0, col].axvline(10, color="gray", linestyle="--", linewidth=1)
            axes[1, col].set_title(f"Silhouette vs Cluster Count k ({feat})")
            axes[1, col].set_ylabel("Silhouette (Internal)")
            axes[1, col].set_xlabel("Number of Clusters (k)")
            axes[1, col].axvline(10, color="gray", linestyle="--", linewidth=1)
            axes[0, col].legend(fontsize=7.5)
        fig.suptitle("Effect of Number of Clusters (k) on Unsupervised Clustering Quality (n=5,000)", y=1.01)
        _save_fig(fig, CLU_FIGURES_DIR / "cluster_count_k_sweep.png")

        # WCSS elbow curve for k-Means and Mini-Batch k-Means
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
        for ax, feat in zip(axes, ["pca_50", "ae_32"]):
            sf = df_sw[(df_sw["feature"] == feat) & (df_sw["algorithm"].isin(["k-Means", "Mini-Batch k-Means"]))]
            for algo, grp in sf.groupby("algorithm"):
                grp = grp.sort_values("k")
                ax.plot(grp["k"], grp["wcss"], marker="o", label=algo)
            ax.set_xlabel("Number of Clusters (k)")
            ax.set_ylabel("WCSS (Inertia)")
            ax.set_title(f"Elbow Curve (WCSS) in '{feat}'")
            ax.axvline(10, color="gray", linestyle="--", linewidth=1)
            ax.legend()
        _save_fig(fig, CLU_FIGURES_DIR / "wcss_elbow_curves.png")

    # 4. GMM BIC/AIC curves
    bic_path = RESULTS_DIR / "clustering_gmm_bic_aic.csv"
    if bic_path.exists():
        df_b = pd.read_csv(bic_path)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
        for ax, feat in zip(axes, ["pca_50", "ae_32"]):
            sb = df_b[df_b["feature"] == feat].sort_values("k")
            ax.plot(sb["k"], sb["bic"], marker="o", label="BIC")
            ax.plot(sb["k"], sb["aic"], marker="s", label="AIC")
            ax.set_xlabel("Number of Components (k)")
            ax.set_ylabel("Information Criterion (lower = better)")
            ax.set_title(f"GMM (diag) BIC & AIC in '{feat}'")
            ax.legend()
        _save_fig(fig, CLU_FIGURES_DIR / "gmm_bic_aic.png")

    # 5. DBSCAN k-distance curves & eps sweep
    vb_path = DATA_DIR / "clustering_visual_bundle.npz"
    if not vb_path.exists():
        return
    vb = np.load(vb_path)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, feat in zip(axes.ravel(), feats):
        kkey = f"kdist_{feat}"
        if kkey in vb.files:
            kd = vb[kkey]
            ax.plot(np.arange(len(kd)), kd, linewidth=1.6)
            ax.set_title(f"DBSCAN 10-NN Distance Curve ({feat})")
            ax.set_xlabel("Points sorted by 10-NN distance")
            ax.set_ylabel("Euclidean Distance")
    fig.suptitle("Unsupervised k-Distance Plots for DBSCAN Parameter Exploration", y=1.01)
    _save_fig(fig, CLU_FIGURES_DIR / "dbscan_k_distance_curves.png")

    # 6. 2D PCA / t-SNE / UMAP projections (colored by true digits AND by cluster IDs)
    y_sub = vb["y_sub"]
    for space, prefix in [("PCA-50", "pca50"), ("Autoencoder-32", "ae32")]:
        emb_p = vb[f"{prefix}_pca2"]
        emb_t = vb[f"{prefix}_tsne2"]
        emb_u = vb[f"{prefix}_umap2"]
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
        for ax, emb, mname in [(axes[0], emb_p, "PCA (2D)"), (axes[1], emb_t, "t-SNE (2D)"), (axes[2], emb_u, "UMAP (2D)")]:
            sc = ax.scatter(emb[:, 0], emb[:, 1], c=y_sub, cmap="tab10", s=5, alpha=0.72)
            ax.set_title(f"{mname} of {space} — True Digits")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        cbar = fig.colorbar(sc, ax=axes, ticks=range(10), shrink=0.85, pad=0.02)
        cbar.set_label("True Digit Label (for post-hoc visual inspection)")
        fig.suptitle(f"2D Projections of {space} Representation (n=5,000; 2D distorts high-dim distances)", y=1.02)
        _save_fig(fig, CLU_FIGURES_DIR / f"projections_true_digits_{prefix}.png")

    # Clustering labels overlaid on UMAP, t-SNE, PCA for AE-32 (all 6 algorithms)
    algo_keys = [
        ("kmeans__ae_32", "k-Means (AE-32)"),
        ("minibatch_kmeans__ae_32", "Mini-Batch k-Means (AE-32)"),
        ("gmm__ae_32", "GMM diag (AE-32)"),
        ("agglomerative__ae_32", "Agglomerative Ward (AE-32)"),
        ("spectral__ae_32", "Spectral nn=15 (AE-32)"),
        ("dbscan__ae_32", "DBSCAN (AE-32, black=noise)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.5))
    emb_u = vb["ae32_umap2"]
    for ax, (k, title) in zip(axes.ravel(), algo_keys):
        lbl_key = f"lbl_{k}"
        if lbl_key not in vb.files:
            ax.axis("off")
            continue
        lbls = vb[lbl_key]
        noise = lbls == -1
        if noise.any():
            ax.scatter(emb_u[noise, 0], emb_u[noise, 1], c="#111111", s=4, alpha=0.35, label="Noise (-1)")
        ax.scatter(emb_u[~noise, 0], emb_u[~noise, 1], c=lbls[~noise] % 20, cmap="tab20", s=5, alpha=0.75)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("All 6 Clustering Methods Overlaid on UMAP of Autoencoder-32 Features (n=5,000)", y=1.01, fontsize=12)
    _save_fig(fig, CLU_FIGURES_DIR / "all_methods_umap_ae32.png")

    # Same 6 methods on t-SNE of AE-32
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.5))
    emb_t = vb["ae32_tsne2"]
    for ax, (k, title) in zip(axes.ravel(), algo_keys):
        lbl_key = f"lbl_{k}"
        if lbl_key not in vb.files:
            ax.axis("off")
            continue
        lbls = vb[lbl_key]
        noise = lbls == -1
        if noise.any():
            ax.scatter(emb_t[noise, 0], emb_t[noise, 1], c="#111111", s=4, alpha=0.35)
        ax.scatter(emb_t[~noise, 0], emb_t[~noise, 1], c=lbls[~noise] % 20, cmap="tab20", s=5, alpha=0.75)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("All 6 Clustering Methods Overlaid on t-SNE of Autoencoder-32 Features (n=5,000)", y=1.01, fontsize=12)
    _save_fig(fig, CLU_FIGURES_DIR / "all_methods_tsne_ae32.png")

    # Also plot PCA-2D overlay for k-Means, GMM, Agglomerative, Spectral, DBSCAN on PCA-50
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 9.5))
    emb_p = vb["pca50_pca2"]
    pca_keys = [
        ("kmeans__pca_50", "k-Means (PCA-50)"),
        ("minibatch_kmeans__pca_50", "Mini-Batch k-Means (PCA-50)"),
        ("gmm__pca_50", "GMM diag (PCA-50)"),
        ("agglomerative__pca_50", "Agglomerative Ward (PCA-50)"),
        ("spectral__pca_50", "Spectral nn=15 (PCA-50)"),
        ("dbscan__pca_50", "DBSCAN (PCA-50, black=noise)"),
    ]
    for ax, (k, title) in zip(axes.ravel(), pca_keys):
        lbl_key = f"lbl_{k}"
        if lbl_key not in vb.files:
            ax.axis("off")
            continue
        lbls = vb[lbl_key]
        noise = lbls == -1
        if noise.any():
            ax.scatter(emb_p[noise, 0], emb_p[noise, 1], c="#111111", s=4, alpha=0.35)
        ax.scatter(emb_p[~noise, 0], emb_p[~noise, 1], c=lbls[~noise] % 20, cmap="tab20", s=5, alpha=0.75)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("All 6 Clustering Methods Overlaid on 2D PCA Projection of PCA-50 Features (n=5,000)", y=1.01, fontsize=12)
    _save_fig(fig, CLU_FIGURES_DIR / "all_methods_pca2d_pca50.png")

    # 7. Cluster-size bar charts & digit-distribution heatmaps on AE-32
    dist_path = RESULTS_DIR / "clustering_digit_distributions.csv"
    if dist_path.exists():
        df_d = pd.read_csv(dist_path)
        fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.0))
        for ax, (run_key, title) in zip(axes.ravel(), algo_keys):
            sd = df_d[df_d["run_key"] == run_key].sort_values("cluster_id")
            if len(sd) == 0:
                ax.axis("off")
                continue
            labels_str = [f"Noise" if c == -1 else f"C{c}" for c in sd["cluster_id"]]
            colors = ["#444444" if c == -1 else "#1f77b4" for c in sd["cluster_id"]]
            ax.bar(labels_str, sd["size"], color=colors)
            ax.set_title(f"{title} — Cluster Sizes", fontsize=9.5)
            ax.set_ylabel("Count")
            ax.tick_params(axis="x", rotation=35, labelsize=7.5)
        fig.suptitle("Cluster Sizes Across All 6 Methods (AE-32 Features, n=5,000)", y=1.01)
        _save_fig(fig, CLU_FIGURES_DIR / "cluster_sizes_ae32.png")

        # Digit distribution heatmaps for k-Means, GMM, Agglomerative, Spectral (AE-32)
        hm_keys = [
            ("kmeans__ae_32", "k-Means (AE-32)"),
            ("gmm__ae_32", "GMM diag (AE-32)"),
            ("agglomerative__ae_32", "Agglomerative (AE-32)"),
            ("spectral__ae_32", "Spectral (AE-32)"),
        ]
        digit_cols = [f"digit_{d}" for d in range(10)]
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.5))
        for ax, (run_key, title) in zip(axes.ravel(), hm_keys):
            sd = df_d[df_d["run_key"] == run_key].sort_values("cluster_id")
            if len(sd) == 0:
                ax.axis("off")
                continue
            mat = sd[digit_cols].values.astype(float)
            row_pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
            im = ax.imshow(row_pct, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
            ax.set_xticks(range(10))
            ax.set_xticklabels([str(d) for d in range(10)])
            ax.set_yticks(range(len(sd)))
            ax.set_yticklabels([f"C{c} (n={s})" for c, s in zip(sd["cluster_id"], sd["size"])], fontsize=8)
            for i in range(mat.shape[0]):
                for j in range(10):
                    if mat[i, j] > 0:
                        col_txt = "white" if row_pct[i, j] > 0.55 else "black"
                        ax.text(j, i, str(int(mat[i, j])), ha="center", va="center", fontsize=6.5, color=col_txt)
            ax.set_title(f"{title} — True Digit Counts per Cluster")
            ax.set_xlabel("True Digit")
            ax.grid(False)
        fig.suptitle("True Digit Label Distribution Inside Discovered Clusters (Post-Hoc Analysis)", y=1.01)
        _save_fig(fig, CLU_FIGURES_DIR / "digit_distribution_heatmaps_ae32.png")

    # 8. Representative images (closest to centroid) for k-Means and Spectral on AE-32 & PCA-50
    rep_path = RESULTS_DIR / "clustering_representative_indices.json"
    if rep_path.exists():
        with open(rep_path, "r", encoding="utf-8") as f:
            reps = json.load(f)
        sub_idx_train = vb["sub_idx_in_train"]
        for run_key, title in [
            ("kmeans__ae_32", "k-Means (AE-32) — Representative Images per Cluster"),
            ("kmeans__pca_50", "k-Means (PCA-50) — Representative Images per Cluster"),
            ("spectral__ae_32", "Spectral (AE-32) — Representative Images per Cluster"),
        ]:
            if run_key not in reps:
                continue
            rdict = reps[run_key]
            cids = sorted([int(c) for c in rdict.keys()])[:12]
            n_cols = 6
            fig, axes = plt.subplots(len(cids), n_cols, figsize=(7.6, 1.15 * len(cids)))
            if len(cids) == 1:
                axes = np.array([axes])
            for row_i, cid in enumerate(cids):
                local_idxs = rdict[str(cid)][:n_cols]
                for col_j in range(n_cols):
                    ax = axes[row_i, col_j]
                    if col_j < len(local_idxs):
                        li = local_idxs[col_j]
                        orig_i = sub_idx_train[li]
                        ax.imshow(data.X_train_raw[orig_i].reshape(28, 28), cmap="gray")
                        ax.set_title(f"y={y_sub[li]}", fontsize=7.5)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    ax.grid(False)
                    if col_j == 0:
                        ax.set_ylabel(f"C{cid}", rotation=0, labelpad=18, va="center", fontsize=8.5)
            fig.suptitle(title, y=1.01)
            _save_fig(fig, CLU_FIGURES_DIR / f"representative_images_{run_key}.png")
