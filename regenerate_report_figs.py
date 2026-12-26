"""Regenerate Figures 6, 9, 12, and 16 with improved label spacing (uses saved CSV/NPZ only)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
FIG = ROOT / "figures"


def main() -> None:
    # 1. Figure 12: internal_silhouette_per_space.png
    df_m = pd.read_csv(RES / "clustering_main_comparison.csv")
    feats = ["raw", "norm", "pca_50", "ae_32"]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.4))
    for ax, feat in zip(axes.ravel(), feats):
        sub_f = df_m[df_m["feature"] == feat]
        vals = sub_f["silhouette"].fillna(0.0).values
        ax.bar(range(len(sub_f)), vals, color=["#1f77b4" if pd.notna(v) else "#cccccc" for v in sub_f["silhouette"]])
        ax.set_xticks(range(len(sub_f)))
        ax.set_xticklabels(sub_f["algorithm"], rotation=24, ha="right", fontsize=8.2)
        ax.set_title(f"Silhouette Score INSIDE '{feat}' space ONLY", pad=10, fontsize=10.5)
        ax.set_ylabel("Silhouette Score")
        ymax = max(0.11, float(np.nanmax(vals)) * 1.24)
        ax.set_ylim(0, ymax)
        for idx, v in enumerate(sub_f["silhouette"]):
            txt = f"{v:.3f}" if pd.notna(v) else "N/A"
            ax.text(idx, (v if pd.notna(v) else 0) + ymax * 0.025, txt, ha="center", va="bottom", fontsize=7.8)
    fig.subplots_adjust(hspace=0.60, wspace=0.22, top=0.90)
    fig.suptitle(
        "Internal Metric (Silhouette) — Separate Panels (Scores Across Different Feature Spaces Are NOT Directly Comparable)",
        y=0.965,
        fontsize=10.8,
    )
    fig.savefig(FIG / "clustering" / "internal_silhouette_per_space.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 2. Figure 6: confusion_matrices_grid.png
    df_t = pd.read_csv(RES / "classification_test_results.csv").sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 12.6))
    axes_flat = axes.ravel()
    for i, r in enumerate(df_t.itertuples()):
        ax = axes_flat[i]
        cm = pd.read_csv(RES / "confusion_matrices" / f"cm_{r.model_key}.csv", index_col=0).values
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)
        for ti in range(10):
            for pi in range(10):
                if cm[ti, pi] > 0:
                    ax.text(
                        pi, ti, str(cm[ti, pi]), ha="center", va="center",
                        color="white" if cm_pct[ti, pi] > 0.5 else "black", fontsize=5.8,
                    )
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.tick_params(labelsize=6.8)
        ax.set_title(f"{r.model}\nacc={r.test_accuracy*100:.2f}%", fontsize=9.0, pad=5)
        ax.set_xlabel("Pred", fontsize=7.8)
        ax.set_ylabel("True", fontsize=7.8)
        ax.grid(False)
    for j in range(len(df_t), len(axes_flat)):
        axes_flat[j].axis("off")
    fig.subplots_adjust(hspace=0.48, wspace=0.28, top=0.92)
    fig.suptitle("Confusion Matrices on Official Test Set (10,000 Images)", y=0.965, fontsize=13)
    fig.savefig(FIG / "classification" / "confusion_matrices_grid.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. Figure 9: accuracy_vs_cost_tradeoffs.png
    off_time = {
        "CNN (Keras)": (-50, 7),
        "SVM (RBF)": (6, 4),
        "MLP (Keras)": (-58, 7),
        "Gradient Boosting (HGB)": (7, -3),
        "SVM (Linear)": (-60, 6),
        "Logistic Regression": (-45, -13),
        "k-NN": (6, -3),
        "Random Forest": (6, -11),
        "LDA": (6, -3),
        "Naive Bayes": (6, -3),
        "Decision Tree": (6, -3),
    }
    off_size = {
        "CNN (Keras)": (-52, 7),
        "SVM (RBF)": (6, -4),
        "MLP (Keras)": (-60, 6),
        "Gradient Boosting (HGB)": (-104, -12),
        "SVM (Linear)": (6, 6),
        "Logistic Regression": (6, -11),
        "k-NN": (-26, 8),
        "Random Forest": (-64, -12),
        "LDA": (6, -3),
        "Naive Bayes": (6, -3),
        "Decision Tree": (6, -3),
    }
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    for r in df_t.itertuples():
        tx, ty = off_time.get(r.model, (5, 2))
        axes[0].scatter(max(r.train_time_sec, 0.015), r.test_accuracy * 100, s=75, zorder=4)
        axes[0].annotate(r.model, (max(r.train_time_sec, 0.015), r.test_accuracy * 100), fontsize=7.4, xytext=(tx, ty), textcoords="offset points")
        sx, sy = off_size.get(r.model, (5, 2))
        axes[1].scatter(max(r.model_size_kb, 1.0), r.test_accuracy * 100, s=75, zorder=4)
        axes[1].annotate(r.model, (max(r.model_size_kb, 1.0), r.test_accuracy * 100), fontsize=7.4, xytext=(sx, sy), textcoords="offset points")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Training Time (s, log scale)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_title("Accuracy vs Training Time")
    axes[0].set_xlim(0.008, 2200)
    axes[0].set_ylim(85.5, 101.0)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Saved Model Size (KB, log scale)")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_title("Accuracy vs Model Size")
    axes[1].set_xlim(5, 160000)
    axes[1].set_ylim(85.5, 101.0)
    fig.suptitle("Classification Trade-offs on Official MNIST Test Set", y=1.01, fontsize=12)
    fig.savefig(FIG / "classification" / "accuracy_vs_cost_tradeoffs.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. Figure 16: representative_images_spectral__ae_32.png
    reps = json.loads((RES / "clustering_representative_indices.json").read_text(encoding="utf-8"))["spectral__ae_32"]
    vb = np.load(ROOT / "data" / "clustering_visual_bundle.npz")
    sp = np.load(ROOT / "data" / "mnist_splits_seed42.npz")
    sub_idx_train = vb["sub_idx_in_train"]
    y_sub = vb["y_sub"]
    X_tr = sp["X_train_raw"]
    cids = sorted([int(c) for c in reps.keys()])
    fig, axes = plt.subplots(len(cids), 6, figsize=(7.6, 13.0))
    for ri, cid in enumerate(cids):
        idxs = reps[str(cid)][:6]
        for cj in range(6):
            ax = axes[ri, cj]
            li = idxs[cj]
            ax.imshow(X_tr[sub_idx_train[li]].reshape(28, 28), cmap="gray")
            ax.set_title(f"y={y_sub[li]}", fontsize=7.5, pad=2.5)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if cj == 0:
                ax.set_ylabel(f"C{cid}", rotation=0, labelpad=18, va="center", fontsize=8.5, fontweight="bold")
    fig.subplots_adjust(hspace=0.48, wspace=0.10, top=0.945)
    fig.suptitle("Spectral (AE-32, nn=15) — Representative Images per Cluster", y=0.975, fontsize=11)
    fig.savefig(FIG / "clustering" / "representative_images_spectral__ae_32.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Regenerated Figures 6, 9, 12, and 16 cleanly!")


if __name__ == "__main__":
    main()
