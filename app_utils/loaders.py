"""Cached loaders for saved models, datasets, features, and experiment results ONLY."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CLF_MODELS_DIR = MODELS_DIR / "classification"
CLU_MODELS_DIR = MODELS_DIR / "clustering"
PREP_MODELS_DIR = MODELS_DIR / "preprocessors"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

TEAM_MEMBERS = [
    ("R.M.M.G.R.M. Rajasingha", "E/22/309"),
    ("S.I. Nicholos", "E/22/256"),
    ("W.L.K. Sathsara", "E/22/361"),
    ("I.K.N.G. Kumara", "E/22/202"),
    ("B.M.G.I.M.B. Wijerathna", "E/22/435"),
    ("M.V.T. Pabasara", "E/22/264"),
]


@st.cache_data(show_spinner=False)
def load_json(rel_path: str) -> Dict[str, Any]:
    path = PROJECT_ROOT / rel_path
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv(rel_path: str) -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / rel_path)


@st.cache_data(show_spinner=False)
def load_confusion_matrix(model_key: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "confusion_matrices" / f"cm_{model_key}.csv", index_col=0)


@st.cache_data(show_spinner=False)
def load_mnist_splits_cache() -> Dict[str, np.ndarray]:
    d = np.load(DATA_DIR / "mnist_splits_seed42.npz")
    return {
        "X_train_raw": d["X_train_raw"],
        "y_train": d["y_train"],
        "X_val_raw": d["X_val_raw"],
        "y_val": d["y_val"],
        "X_test_raw": d["X_test_raw"],
        "y_test": d["y_test"],
        "clu_main_sub_idx": d["clu_main_sub_idx"],
        "clf_feat_sub_idx": d["clf_feat_sub_idx"],
        "clf_tune_sub_idx": d["clf_tune_sub_idx"],
    }


@st.cache_data(show_spinner=False)
def load_features_cache() -> Dict[str, np.ndarray]:
    d = np.load(DATA_DIR / "features_cache.npz")
    return {k: d[k] for k in d.files}


@st.cache_data(show_spinner=False)
def load_ae_cache() -> Dict[str, np.ndarray]:
    d = np.load(DATA_DIR / "ae_latent_d32.npz")
    return {k: d[k] for k in d.files}


@st.cache_data(show_spinner=False)
def load_clu_sub_features() -> Dict[str, np.ndarray]:
    """Load the compact 2.69 MB 5,000-sample feature slice (used for fast clustering & cloud deploy)."""
    compact_path = DATA_DIR / "clu_sub_features.npz"
    if compact_path.exists():
        d = np.load(compact_path)
        return {k: d[k] for k in d.files}
    splits = load_mnist_splits_cache()
    sub = splits["clu_main_sub_idx"]
    fc = load_features_cache()
    ae = load_ae_cache()
    return {
        "train_norm_sub": fc["train_norm"][sub].astype(np.float32),
        "train_pca_50_sub": fc["train_pca_50"][sub].astype(np.float32),
        "train_ae_32_sub": ae["train_latent"][sub].astype(np.float32),
    }


@st.cache_data(show_spinner=False)
def load_error_examples() -> Dict[str, np.ndarray]:
    d = np.load(DATA_DIR / "classification_error_examples.npz")
    return {k: d[k] for k in d.files}


@st.cache_data(show_spinner=False)
def load_clustering_visual_bundle() -> Dict[str, np.ndarray]:
    d = np.load(DATA_DIR / "clustering_visual_bundle.npz")
    return {k: d[k] for k in d.files}


def _load_keras_portable(model_key: str, mpath: Path):
    """
    Rebuild exact saved Keras architectures in code and load pure-NumPy weights (*_weights.npz).
    This avoids cross-version .keras config.json schema errors (e.g. keras-nightly 3.16 vs stable 3.x).
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models

    wpath = mpath.with_name(mpath.stem + "_weights.npz")
    if wpath.exists():
        if model_key == "cnn_keras":
            model = models.Sequential([
                layers.Input(shape=(28, 28, 1)),
                layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
                layers.MaxPooling2D((2, 2)),
                layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
                layers.MaxPooling2D((2, 2)),
                layers.Flatten(),
                layers.Dense(128, activation="relu"),
                layers.Dropout(0.3),
                layers.Dense(10, activation="softmax"),
            ], name="mnist_cnn")
        elif model_key == "mlp_keras":
            model = models.Sequential([
                layers.Input(shape=(324,)),
                layers.Dense(256, activation="relu"),
                layers.Dropout(0.25),
                layers.Dense(128, activation="relu"),
                layers.Dropout(0.25),
                layers.Dense(10, activation="softmax"),
            ], name="mnist_mlp")
        elif model_key == "encoder_32":
            model = models.Sequential([
                layers.Input(shape=(784,)),
                layers.Dense(256, activation="relu"),
                layers.Dense(128, activation="relu"),
                layers.Dense(32, activation="linear"),
            ], name="mnist_encoder")
        else:
            return tf.keras.models.load_model(mpath, compile=False)

        wd = np.load(wpath)
        weights = [wd[f"w{i}"] for i in range(len(wd.files))]
        model.set_weights(weights)
        return model

    return tf.keras.models.load_model(mpath, compile=False)


@st.cache_resource(show_spinner="Loading trained classification models...")
def load_all_classifiers() -> Dict[str, Any]:
    """Load all 11 saved final classifiers from models/classification/."""
    models_dict: Dict[str, Any] = {}
    df = pd.read_csv(RESULTS_DIR / "classification_test_results.csv")
    for r in df.itertuples():
        key = r.model_key
        rel_posix = str(r.model_file).replace("\\", "/")
        mpath = PROJECT_ROOT.joinpath(*rel_posix.split("/"))
        if mpath.suffix == ".keras":
            models_dict[key] = _load_keras_portable(key, mpath)
        else:
            models_dict[key] = joblib.load(mpath)
    return models_dict


@st.cache_resource(show_spinner="Loading saved preprocessors (PCA & encoder)...")
def load_preprocessors() -> Dict[str, Any]:
    pca_200 = joblib.load(PREP_MODELS_DIR / "pca_200.joblib")
    encoder_32 = _load_keras_portable("encoder_32", PREP_MODELS_DIR / "encoder_d32.keras")
    return {"pca_200": pca_200, "encoder_32": encoder_32}


@st.cache_resource(show_spinner=False)
def load_clustering_model(filename: str) -> Any:
    return joblib.load(CLU_MODELS_DIR / filename)


@st.cache_data(show_spinner=False)
def load_model_metadata_list() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "classification_test_results.csv")
