"""Feature extraction & preprocessing pipelines (all fitted strictly on training data)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import joblib
import numpy as np
from sklearn.decomposition import PCA

from .config import (
    DATA_DIR,
    HOG_BLOCK_SIZE,
    HOG_CELL_SIZE,
    HOG_ORIENTATIONS,
    PCA_COMPONENTS_LIST,
    PREP_MODELS_DIR,
    RESULTS_DIR,
    SEED,
    save_json,
)
from .data_utils import MNISTData


def extract_hog_batch(
    X_norm: np.ndarray,
    cell_size: int = HOG_CELL_SIZE,
    block_size: int = HOG_BLOCK_SIZE,
    n_bins: int = HOG_ORIENTATIONS,
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Vectorized pure-NumPy Histogram of Oriented Gradients (unsigned 0..180 deg)
    with L2-Hys block normalization (Dalal & Triggs style).
    Input:  (N, 784) float32 in [0, 1]
    Output: (N, n_blocks_y * n_blocks_x * block_size^2 * n_bins) float32
    For 28x28, cell_size=7, block_size=2, n_bins=9 -> 3x3x4x9 = 324 features.
    """
    imgs = X_norm.reshape(-1, 28, 28).astype(np.float32)
    N, H, W = imgs.shape
    assert H % cell_size == 0 and W % cell_size == 0, "Image dims must be divisible by cell_size"

    # Central finite differences (zero-padded boundaries)
    gx = np.zeros_like(imgs)
    gy = np.zeros_like(imgs)
    gx[:, :, 1:-1] = imgs[:, :, 2:] - imgs[:, :, :-2]
    gx[:, :, 0] = imgs[:, :, 1] - imgs[:, :, 0]
    gx[:, :, -1] = imgs[:, :, -1] - imgs[:, :, -2]
    gy[:, 1:-1, :] = imgs[:, 2:, :] - imgs[:, :-2, :]
    gy[:, 0, :] = imgs[:, 1, :] - imgs[:, 0, :]
    gy[:, -1, :] = imgs[:, -1, :] - imgs[:, -2, :]

    mag = np.sqrt(gx * gx + gy * gy)
    # Unsigned orientation in [0, pi)
    angle = np.arctan2(gy, gx) % np.pi

    n_cells_y = H // cell_size
    n_cells_x = W // cell_size

    # Linear soft-binning into adjacent orientation bins
    bin_width = np.pi / n_bins
    bin_pos = angle / bin_width - 0.5
    bin0 = np.floor(bin_pos).astype(np.int32) % n_bins
    bin1 = (bin0 + 1) % n_bins
    weight1 = (bin_pos - np.floor(bin_pos)).astype(np.float32)
    weight0 = 1.0 - weight1

    # Reshape into cells: (N, n_cells_y, n_cells_x, cell_size * cell_size)
    mag_c = mag.reshape(N, n_cells_y, cell_size, n_cells_x, cell_size).transpose(0, 1, 3, 2, 4).reshape(
        N, n_cells_y, n_cells_x, -1
    )
    b0_c = bin0.reshape(N, n_cells_y, cell_size, n_cells_x, cell_size).transpose(0, 1, 3, 2, 4).reshape(
        N, n_cells_y, n_cells_x, -1
    )
    b1_c = bin1.reshape(N, n_cells_y, cell_size, n_cells_x, cell_size).transpose(0, 1, 3, 2, 4).reshape(
        N, n_cells_y, n_cells_x, -1
    )
    w0_c = weight0.reshape(N, n_cells_y, cell_size, n_cells_x, cell_size).transpose(0, 1, 3, 2, 4).reshape(
        N, n_cells_y, n_cells_x, -1
    )
    w1_c = weight1.reshape(N, n_cells_y, cell_size, n_cells_x, cell_size).transpose(0, 1, 3, 2, 4).reshape(
        N, n_cells_y, n_cells_x, -1
    )

    cell_hists = np.zeros((N, n_cells_y, n_cells_x, n_bins), dtype=np.float32)
    for b in range(n_bins):
        cell_hists[:, :, :, b] = (
            np.sum(np.where(b0_c == b, mag_c * w0_c, 0.0), axis=-1)
            + np.sum(np.where(b1_c == b, mag_c * w1_c, 0.0), axis=-1)
        )

    # Block normalization (L2-Hys)
    n_blocks_y = n_cells_y - block_size + 1
    n_blocks_x = n_cells_x - block_size + 1
    blocks = []
    for by in range(n_blocks_y):
        for bx in range(n_blocks_x):
            blk = cell_hists[:, by : by + block_size, bx : bx + block_size, :].reshape(N, -1)
            norm = np.sqrt(np.sum(blk * blk, axis=1, keepdims=True) + eps * eps)
            blk = blk / norm
            blk = np.clip(blk, 0.0, 0.2)
            norm2 = np.sqrt(np.sum(blk * blk, axis=1, keepdims=True) + eps * eps)
            blk = blk / norm2
            blocks.append(blk)

    return np.concatenate(blocks, axis=1).astype(np.float32)


@dataclass
class FeatureStore:
    """All precomputed features for train/val/test."""
    train: Dict[str, np.ndarray]
    val: Dict[str, np.ndarray]
    test: Dict[str, np.ndarray]
    pca_explained_variance: Dict[str, float]
    pca_full_evr: np.ndarray  # cumulative explained variance for plotting (up to max components)


def build_features(data: MNISTData, force_rebuild: bool = False) -> FeatureStore:
    """
    Build all feature sets, fitting PCA strictly on X_train_norm (50,000 samples).
    Saved feature keys:
      - 'raw'      : (N, 784) float32 in [0, 255]
      - 'norm'     : (N, 784) float32 in [0, 1]
      - 'pca_30'   : (N, 30)  float32
      - 'pca_50'   : (N, 50)  float32
      - 'pca_100'  : (N, 100) float32
      - 'pca_150'  : (N, 150) float32
      - 'hog'      : (N, 324) float32
      - 'img2d'    : (N, 28, 28, 1) float32 in [0, 1]
    """
    cache_path = DATA_DIR / "features_cache.npz"
    pca_meta_path = RESULTS_DIR / "pca_summary.json"
    if cache_path.exists() and pca_meta_path.exists() and not force_rebuild:
        d = np.load(cache_path)
        keys = ["norm", "hog"] + [f"pca_{k}" for k in PCA_COMPONENTS_LIST]
        train = {"raw": data.X_train_raw, "img2d": (d["train_norm"]).reshape(-1, 28, 28, 1)}
        val = {"raw": data.X_val_raw, "img2d": (d["val_norm"]).reshape(-1, 28, 28, 1)}
        test = {"raw": data.X_test_raw, "img2d": (d["test_norm"]).reshape(-1, 28, 28, 1)}
        for k in keys:
            train[k] = d[f"train_{k}"]
            val[k] = d[f"val_{k}"]
            test[k] = d[f"test_{k}"]
        pca_evr = {f"pca_{k}": float(d[f"evr_{k}"]) for k in PCA_COMPONENTS_LIST}
        return FeatureStore(
            train=train,
            val=val,
            test=test,
            pca_explained_variance=pca_evr,
            pca_full_evr=d["pca_full_evr"],
        )

    X_train_norm = (data.X_train_raw / 255.0).astype(np.float32)
    X_val_norm = (data.X_val_raw / 255.0).astype(np.float32)
    X_test_norm = (data.X_test_raw / 255.0).astype(np.float32)

    # Fit a single PCA (max components = 200) strictly on training data for efficiency & nested prefix property
    max_k = max(max(PCA_COMPONENTS_LIST), 200)
    pca_max = PCA(n_components=max_k, svd_solver="randomized", random_state=SEED)
    X_train_pca_max = pca_max.fit_transform(X_train_norm).astype(np.float32)
    X_val_pca_max = pca_max.transform(X_val_norm).astype(np.float32)
    X_test_pca_max = pca_max.transform(X_test_norm).astype(np.float32)
    evr_full = pca_max.explained_variance_ratio_.astype(np.float32)
    joblib.dump(pca_max, PREP_MODELS_DIR / f"pca_{max_k}.joblib")

    # Also save exact individual PCA objects for reproducibility of downstream clustering/inference
    train_dict: Dict[str, np.ndarray] = {
        "raw": data.X_train_raw,
        "norm": X_train_norm,
        "img2d": X_train_norm.reshape(-1, 28, 28, 1),
    }
    val_dict: Dict[str, np.ndarray] = {
        "raw": data.X_val_raw,
        "norm": X_val_norm,
        "img2d": X_val_norm.reshape(-1, 28, 28, 1),
    }
    test_dict: Dict[str, np.ndarray] = {
        "raw": data.X_test_raw,
        "norm": X_test_norm,
        "img2d": X_test_norm.reshape(-1, 28, 28, 1),
    }

    save_payload: Dict[str, np.ndarray] = {
        "train_norm": X_train_norm,
        "val_norm": X_val_norm,
        "test_norm": X_test_norm,
        "pca_full_evr": evr_full,
    }
    pca_evr_summary: Dict[str, float] = {}
    for k in PCA_COMPONENTS_LIST:
        train_dict[f"pca_{k}"] = X_train_pca_max[:, :k].copy()
        val_dict[f"pca_{k}"] = X_val_pca_max[:, :k].copy()
        test_dict[f"pca_{k}"] = X_test_pca_max[:, :k].copy()
        save_payload[f"train_pca_{k}"] = train_dict[f"pca_{k}"]
        save_payload[f"val_pca_{k}"] = val_dict[f"pca_{k}"]
        save_payload[f"test_pca_{k}"] = test_dict[f"pca_{k}"]
        cum_evr = float(np.sum(evr_full[:k]))
        save_payload[f"evr_{k}"] = np.float32(cum_evr)
        pca_evr_summary[f"pca_{k}"] = cum_evr

    # Extract HOG features (deterministic stateless image descriptor)
    X_train_hog = extract_hog_batch(X_train_norm)
    X_val_hog = extract_hog_batch(X_val_norm)
    X_test_hog = extract_hog_batch(X_test_norm)
    train_dict["hog"] = X_train_hog
    val_dict["hog"] = X_val_hog
    test_dict["hog"] = X_test_hog
    save_payload["train_hog"] = X_train_hog
    save_payload["val_hog"] = X_val_hog
    save_payload["test_hog"] = X_test_hog

    np.savez_compressed(cache_path, **save_payload)

    # Also compute full 784 cumulative EVR milestones if possible
    save_json(
        {
            "fitted_on": "X_train_norm (50,000 samples only; centered by PCA, no variance scaling to avoid amplifying border noise)",
            "svd_solver": "randomized",
            "random_state": SEED,
            "pca_cumulative_explained_variance": pca_evr_summary,
            "pca_200_cumulative_explained_variance": float(np.sum(evr_full)),
            "hog_config": {
                "cell_size": HOG_CELL_SIZE,
                "block_size": HOG_BLOCK_SIZE,
                "orientations": HOG_ORIENTATIONS,
                "unsigned_0_180": True,
                "block_norm": "L2-Hys (clip=0.2)",
                "feature_dim": int(X_train_hog.shape[1]),
            },
        },
        pca_meta_path,
    )

    return FeatureStore(
        train=train_dict,
        val=val_dict,
        test=test_dict,
        pca_explained_variance=pca_evr_summary,
        pca_full_evr=evr_full,
    )
