"""MNIST loading with strict official 60,000/10,000 split and stratified validation split."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedShuffleSplit

from .config import (
    CLF_FEAT_COMP_SUBSET_SIZE,
    CLF_TUNE_SUBSET_SIZE,
    CLU_MAIN_SUBSET_SIZE,
    DATA_DIR,
    RESULTS_DIR,
    SEED,
    TEST_SIZE,
    TOTAL_OFFICIAL_TRAIN,
    TRAIN_SIZE,
    VAL_SIZE,
    save_json,
)


@dataclass
class MNISTData:
    X_train_raw: np.ndarray   # (50000, 784) float32 in [0, 255]
    y_train: np.ndarray       # (50000,) int64
    X_val_raw: np.ndarray     # (10000, 784) float32 in [0, 255]
    y_val: np.ndarray         # (10000,) int64
    X_test_raw: np.ndarray    # (10000, 784) float32 in [0, 255]
    y_test: np.ndarray        # (10000,) int64
    train_idx_in_official: np.ndarray
    val_idx_in_official: np.ndarray
    clf_feat_sub_idx: np.ndarray   # indices into X_train_raw
    clf_tune_sub_idx: np.ndarray   # indices into X_train_raw
    clu_main_sub_idx: np.ndarray   # indices into X_train_raw


def _make_stratified_subset(y: np.ndarray, size: int, seed: int) -> np.ndarray:
    if size >= len(y):
        return np.arange(len(y), dtype=np.int64)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=size, random_state=seed)
    idx, _ = next(sss.split(np.zeros(len(y)), y))
    return np.sort(idx).astype(np.int64)


def load_mnist_splits(force_rebuild: bool = False) -> MNISTData:
    """
    Load official MNIST (mnist_784 from OpenML cache):
      - First 60,000 samples = official training set
      - Last 10,000 samples  = official test set (HELD OUT strictly for final eval)
    Split official 60,000 training set via stratified shuffle split (seed=42):
      - 50,000 train
      - 10,000 validation
    All preprocessing is subsequently fitted on the 50,000 train split only.
    """
    cache_path = DATA_DIR / "mnist_splits_seed42.npz"
    if cache_path.exists() and not force_rebuild:
        d = np.load(cache_path)
        return MNISTData(
            X_train_raw=d["X_train_raw"],
            y_train=d["y_train"],
            X_val_raw=d["X_val_raw"],
            y_val=d["y_val"],
            X_test_raw=d["X_test_raw"],
            y_test=d["y_test"],
            train_idx_in_official=d["train_idx_in_official"],
            val_idx_in_official=d["val_idx_in_official"],
            clf_feat_sub_idx=d["clf_feat_sub_idx"],
            clf_tune_sub_idx=d["clf_tune_sub_idx"],
            clu_main_sub_idx=d["clu_main_sub_idx"],
        )

    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X_all = mnist.data.astype(np.float32)
    y_all = mnist.target.astype(np.int64)

    assert X_all.shape == (TOTAL_OFFICIAL_TRAIN + TEST_SIZE, 784), f"Unexpected shape: {X_all.shape}"
    X_official_train = X_all[:TOTAL_OFFICIAL_TRAIN]
    y_official_train = y_all[:TOTAL_OFFICIAL_TRAIN]
    X_test_raw = X_all[TOTAL_OFFICIAL_TRAIN:]
    y_test = y_all[TOTAL_OFFICIAL_TRAIN:]

    # Stratified split of official 60,000 train -> 50,000 train / 10,000 val
    sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=SEED)
    train_idx, val_idx = next(sss.split(X_official_train, y_official_train))
    train_idx = np.sort(train_idx).astype(np.int64)
    val_idx = np.sort(val_idx).astype(np.int64)

    X_train_raw = X_official_train[train_idx]
    y_train = y_official_train[train_idx]
    X_val_raw = X_official_train[val_idx]
    y_val = y_official_train[val_idx]

    assert len(X_train_raw) == TRAIN_SIZE
    assert len(X_val_raw) == VAL_SIZE
    assert len(X_test_raw) == TEST_SIZE

    # Fixed documented stratified subsets inside the 50k train split
    clf_feat_sub_idx = _make_stratified_subset(y_train, CLF_FEAT_COMP_SUBSET_SIZE, SEED)
    clf_tune_sub_idx = _make_stratified_subset(y_train, CLF_TUNE_SUBSET_SIZE, SEED)
    clu_main_sub_idx = _make_stratified_subset(y_train, CLU_MAIN_SUBSET_SIZE, SEED)

    np.savez_compressed(
        cache_path,
        X_train_raw=X_train_raw,
        y_train=y_train,
        X_val_raw=X_val_raw,
        y_val=y_val,
        X_test_raw=X_test_raw,
        y_test=y_test,
        train_idx_in_official=train_idx,
        val_idx_in_official=val_idx,
        clf_feat_sub_idx=clf_feat_sub_idx,
        clf_tune_sub_idx=clf_tune_sub_idx,
        clu_main_sub_idx=clu_main_sub_idx,
    )

    summary: Dict[str, object] = {
        "source": "OpenML mnist_784 v1 (first 60,000 official train, last 10,000 official test)",
        "seed": SEED,
        "pixel_min": float(X_all.min()),
        "pixel_max": float(X_all.max()),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "train_class_counts": {str(i): int((y_train == i).sum()) for i in range(10)},
        "val_class_counts": {str(i): int((y_val == i).sum()) for i in range(10)},
        "test_class_counts": {str(i): int((y_test == i).sum()) for i in range(10)},
        "subsets": {
            "clf_feat_sub_size": int(len(clf_feat_sub_idx)),
            "clf_feat_sub_counts": {str(i): int((y_train[clf_feat_sub_idx] == i).sum()) for i in range(10)},
            "clf_tune_sub_size": int(len(clf_tune_sub_idx)),
            "clf_tune_sub_counts": {str(i): int((y_train[clf_tune_sub_idx] == i).sum()) for i in range(10)},
            "clu_main_sub_size": int(len(clu_main_sub_idx)),
            "clu_main_sub_counts": {str(i): int((y_train[clu_main_sub_idx] == i).sum()) for i in range(10)},
        },
        "no_leakage_protocol": (
            "All scalers, PCA transformers, and the unsupervised autoencoder are fitted "
            "exclusively on the 50,000-sample training split. The 10,000-sample validation split "
            "is used only for hyperparameter tuning and early stopping. The 10,000-sample official "
            "test split is reserved strictly for final model evaluation."
        ),
    }
    save_json(summary, RESULTS_DIR / "dataset_summary.json")

    return MNISTData(
        X_train_raw=X_train_raw,
        y_train=y_train,
        X_val_raw=X_val_raw,
        y_val=y_val,
        X_test_raw=X_test_raw,
        y_test=y_test,
        train_idx_in_official=train_idx,
        val_idx_in_official=val_idx,
        clf_feat_sub_idx=clf_feat_sub_idx,
        clf_tune_sub_idx=clf_tune_sub_idx,
        clu_main_sub_idx=clu_main_sub_idx,
    )
