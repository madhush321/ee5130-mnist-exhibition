"""Live inference across all 11 saved classifiers and cluster assignment helpers."""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.special import softmax

from src.features import extract_hog_batch

from .loaders import (
    load_all_classifiers,
    load_clu_sub_features,
    load_clustering_model,
    load_clustering_visual_bundle,
    load_csv,
    load_mnist_splits_cache,
    load_model_metadata_list,
    load_preprocessors,
)


def extract_features_for_single(img_28x28_norm: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute every saved feature representation for a single (28, 28) [0, 1] image."""
    norm = img_28x28_norm.astype(np.float32).reshape(1, 784)
    raw = (norm * 255.0).astype(np.float32)
    hog = extract_hog_batch(norm).astype(np.float32)
    img2d = norm.reshape(1, 28, 28, 1).astype(np.float32)

    preps = load_preprocessors()
    pca_50 = preps["pca_200"].transform(norm)[:, :50].astype(np.float32)
    ae_32 = preps["encoder_32"].predict(norm, verbose=0).astype(np.float32)

    return {
        "raw": raw,
        "norm": norm,
        "pca_50": pca_50,
        "hog": hog,
        "ae_32": ae_32,
        "img2d": img2d,
    }


def predict_all_classifiers(img_28x28_norm: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Run all 11 saved classifiers on one processed MNIST image.
    Returns (summary_df, probs_by_model_key).
    """
    meta = load_model_metadata_list()
    models = load_all_classifiers()
    feats = extract_features_for_single(img_28x28_norm)

    rows = []
    probs_map: Dict[str, np.ndarray] = {}

    for r in meta.itertuples():
        key = r.model_key
        model = models[key]
        x = feats[r.feature]
        is_keras = r.model_file.endswith(".keras")

        t0 = time.perf_counter()
        if is_keras:
            probs = model.predict(x, verbose=0).astype(np.float64)[0]
            pred = int(np.argmax(probs))
            conf = float(probs[pred])
            conf_source = "Softmax probability"
        elif hasattr(model, "predict_proba"):
            probs = model.predict_proba(x).astype(np.float64)[0]
            pred = int(np.argmax(probs))
            conf = float(probs[pred])
            conf_source = "predict_proba"
        elif hasattr(model, "decision_function"):
            dec = model.decision_function(x).astype(np.float64)[0]
            probs = softmax(dec)
            pred = int(model.predict(x)[0])
            conf = float(probs[pred])
            conf_source = "softmax(decision_fn)*"
        else:
            pred = int(model.predict(x)[0])
            probs = np.zeros(10, dtype=np.float64)
            probs[pred] = 1.0
            conf = float("nan")
            conf_source = "N/A"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        probs_map[key] = probs
        rows.append(
            {
                "model_key": key,
                "Model": r.model,
                "Feature": r.feature,
                "Prediction": pred,
                "Confidence (%)": round(conf * 100.0, 2) if np.isfinite(conf) else None,
                "Confidence type": conf_source,
                "Inference (ms)": round(elapsed_ms, 2),
                "Test acc (%)": round(float(r.test_accuracy) * 100.0, 2),
            }
        )

    return pd.DataFrame(rows), probs_map


# Mapping from UI algorithm name -> (saved file template, run_key prefix, supports exact predict)
CLUSTERING_ASSIGN_OPTIONS: Dict[str, Dict[str, Any]] = {
    "k-Means": {
        "file_tpl": "kmeans_{feat}_k10.joblib",
        "key_prefix": "kmeans",
        "exact": True,
        "feats": ["ae_32", "pca_50", "norm", "raw"],
        "method_note": "Exact centroid assignment via saved KMeans.predict().",
    },
    "Mini-Batch k-Means": {
        "file_tpl": "minibatch_kmeans_{feat}_k10.joblib",
        "key_prefix": "minibatch_kmeans",
        "exact": True,
        "feats": ["ae_32", "pca_50", "norm", "raw"],
        "method_note": "Exact centroid assignment via saved MiniBatchKMeans.predict().",
    },
    "GMM (diag)": {
        "file_tpl": "gmm_diag_{feat}_k10.joblib",
        "key_prefix": "gmm",
        "exact": True,
        "feats": ["ae_32", "pca_50", "norm", "raw"],
        "method_note": "Exact posterior assignment via saved GaussianMixture.predict() (diagonal covariance).",
    },
    "GMM (full)": {
        "file_tpl": "gmm_full_{feat}_k10.joblib",
        "key_prefix": "gmm_full",
        "exact": True,
        "feats": ["ae_32", "pca_50"],
        "method_note": "Exact posterior assignment via saved GaussianMixture.predict() (full covariance).",
    },
    "Agglomerative (Ward)": {
        "file_tpl": "agglomerative_ward_{feat}_k10.joblib",
        "key_prefix": "agglomerative",
        "exact": False,
        "feats": ["ae_32", "pca_50", "norm", "raw"],
        "method_note": "Approximation: Agglomerative clustering cannot natively predict unseen points. Assigned to the nearest cluster centroid computed from the 5,000-sample training subset.",
    },
    "Spectral (nn=15)": {
        "file_tpl": "spectral_{feat}_k10.joblib",
        "key_prefix": "spectral",
        "exact": False,
        "feats": ["ae_32", "pca_50", "norm", "raw"],
        "method_note": "Approximation: Spectral clustering is transductive and cannot natively predict unseen points. Assigned to the nearest cluster centroid computed from the 5,000-sample training subset.",
    },
    "DBSCAN": {
        "file_tpl": "dbscan_{feat}.joblib",
        "key_prefix": "dbscan",
        "exact": False,
        "feats": ["ae_32", "pca_50", "norm", "raw"],
        "method_note": "Approximation: DBSCAN cannot natively predict unseen points. Assigned to the nearest non-noise cluster centroid computed from the 5,000-sample training subset (noise points -1 excluded from centroids).",
    },
}


def get_subset_feature_matrix(feat_name: str) -> np.ndarray:
    """Return the exact 5,000-sample feature matrix used during clustering."""
    if feat_name == "raw":
        splits = load_mnist_splits_cache()
        return splits["X_train_raw"][splits["clu_main_sub_idx"]]
    cf = load_clu_sub_features()
    return cf[f"train_{feat_name}_sub"]


def assign_cluster(
    img_28x28_norm: np.ndarray,
    algo_name: str,
    feat_name: str,
) -> Dict[str, Any]:
    """Assign a single processed MNIST image to a cluster (exact or labeled nearest-centroid approx)."""
    cfg = CLUSTERING_ASSIGN_OPTIONS[algo_name]
    run_key = f"{cfg['key_prefix']}__{feat_name}"
    feats = extract_features_for_single(img_28x28_norm)
    x = feats[feat_name]

    vb = load_clustering_visual_bundle()
    sub_labels = vb[f"lbl_{run_key}"]
    X_sub = get_subset_feature_matrix(feat_name)

    t0 = time.perf_counter()
    if cfg["exact"]:
        model = load_clustering_model(cfg["file_tpl"].format(feat=feat_name))
        cluster_id = int(model.predict(x)[0])
        is_approx = False
        # Compute centroid distances purely for interpretability
        if hasattr(model, "cluster_centers_"):
            centers = model.cluster_centers_
            cids = np.arange(len(centers))
        else:
            centers = model.means_
            cids = np.arange(len(centers))
        dists = np.linalg.norm(centers - x, axis=1)
        probs = model.predict_proba(x)[0] if hasattr(model, "predict_proba") else None
    else:
        cids = np.array([int(c) for c in sorted(np.unique(sub_labels)) if c != -1])
        centers = np.vstack([X_sub[sub_labels == c].mean(axis=0) for c in cids])
        dists = np.linalg.norm(centers - x, axis=1)
        best_pos = int(np.argmin(dists))
        cluster_id = int(cids[best_pos])
        is_approx = True
        probs = None
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Cluster stats from saved CSV
    dist_df = load_csv("results/clustering_digit_distributions.csv")
    row_match = dist_df[(dist_df["run_key"] == run_key) & (dist_df["cluster_id"] == cluster_id)]
    if len(row_match) > 0:
        r0 = row_match.iloc[0]
        cluster_size = int(r0["size"])
        majority_digit = int(r0["majority_digit"])
        purity = float(r0["purity"])
        digit_counts = {str(d): int(r0[f"digit_{d}"]) for d in range(10)}
    else:
        mask = sub_labels == cluster_id
        y_sub = vb["y_sub"]
        cluster_size = int(mask.sum())
        digit_counts = {str(d): int((y_sub[mask] == d).sum()) for d in range(10)}
        majority_digit = int(np.argmax(list(digit_counts.values())))
        purity = float(max(digit_counts.values()) / max(cluster_size, 1))

    # Closest representative images inside the assigned cluster
    splits = load_mnist_splits_cache()
    sub_idx = splits["clu_main_sub_idx"]
    y_sub = vb["y_sub"]
    mask_idx = np.where(sub_labels == cluster_id)[0]
    centroid = X_sub[mask_idx].mean(axis=0, keepdims=True)
    rep_order = np.argsort(np.linalg.norm(X_sub[mask_idx] - centroid, axis=1))[:6]
    rep_images = [
        (splits["X_train_raw"][sub_idx[mask_idx[i]]].reshape(28, 28), int(y_sub[mask_idx[i]]))
        for i in rep_order
    ]

    return {
        "run_key": run_key,
        "cluster_id": cluster_id,
        "is_approximation": is_approx,
        "method_note": cfg["method_note"],
        "cluster_size": cluster_size,
        "majority_digit": majority_digit,
        "purity": purity,
        "digit_counts": digit_counts,
        "distance_table": pd.DataFrame(
            {"Cluster": [f"C{int(c)}" for c in cids], "Euclidean distance": np.round(dists, 4)}
        ).sort_values("Euclidean distance"),
        "posterior_probs": probs,
        "rep_images": rep_images,
        "elapsed_ms": round(elapsed_ms, 2),
    }
