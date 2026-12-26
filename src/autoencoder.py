"""Unsupervised symmetric autoencoder for MNIST latent feature extraction (NO labels used)."""

from __future__ import annotations

import os
import time
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import (
    AE_LATENT_DIM,
    DATA_DIR,
    PREP_MODELS_DIR,
    RESULTS_DIR,
    SEED,
    save_json,
    set_global_seeds,
)
from .features import FeatureStore


def build_autoencoder(input_dim: int = 784, latent_dim: int = AE_LATENT_DIM):
    """Symmetric dense autoencoder (784 -> 256 -> 128 -> latent -> 128 -> 256 -> 784)."""
    import tensorflow as tf
    from tensorflow.keras import layers, models

    inp = layers.Input(shape=(input_dim,), name="ae_input")
    x = layers.Dense(256, activation="relu", name="enc_dense_1")(inp)
    x = layers.Dense(128, activation="relu", name="enc_dense_2")(x)
    z = layers.Dense(latent_dim, activation="linear", name="latent")(x)

    d = layers.Dense(128, activation="relu", name="dec_dense_1")(z)
    d = layers.Dense(256, activation="relu", name="dec_dense_2")(d)
    out = layers.Dense(input_dim, activation="sigmoid", name="ae_output")(d)

    autoencoder = models.Model(inp, out, name="mnist_autoencoder")
    encoder = models.Model(inp, z, name="mnist_encoder")
    autoencoder.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
    return autoencoder, encoder


def train_or_load_autoencoder(
    features: FeatureStore,
    latent_dim: int = AE_LATENT_DIM,
    epochs: int = 25,
    batch_size: int = 256,
    force_retrain: bool = False,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """
    Train autoencoder purely unsupervised on X_train_norm (NO labels ever passed).
    Validation split X_val_norm is used strictly for early stopping reconstruction loss.
    Returns dict with keys: 'train_latent', 'val_latent', 'test_latent', 'val_recon_sample', 'val_orig_sample'.
    """
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    cache_path = DATA_DIR / f"ae_latent_d{latent_dim}.npz"
    ae_path = PREP_MODELS_DIR / f"autoencoder_d{latent_dim}.keras"
    enc_path = PREP_MODELS_DIR / f"encoder_d{latent_dim}.keras"
    meta_path = RESULTS_DIR / "autoencoder_summary.json"
    hist_path = RESULTS_DIR / "autoencoder_history.csv"

    if cache_path.exists() and meta_path.exists() and ae_path.exists() and not force_retrain:
        d = np.load(cache_path)
        import json
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return {k: d[k] for k in d.files}, meta

    set_global_seeds(SEED)
    import tensorflow as tf

    X_train = features.train["norm"]
    X_val = features.val["norm"]
    X_test = features.test["norm"]

    autoencoder, encoder = build_autoencoder(input_dim=X_train.shape[1], latent_dim=latent_dim)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        )
    ]

    t0 = time.perf_counter()
    history = autoencoder.fit(
        X_train,
        X_train,
        validation_data=(X_val, X_val),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=0,
    )
    train_time = time.perf_counter() - t0

    # Extract latent vectors
    t_enc = time.perf_counter()
    z_train = encoder.predict(X_train, batch_size=512, verbose=0).astype(np.float32)
    z_val = encoder.predict(X_val, batch_size=512, verbose=0).astype(np.float32)
    z_test = encoder.predict(X_test, batch_size=512, verbose=0).astype(np.float32)
    encode_time = time.perf_counter() - t_enc

    # Compute reconstruction MSE on train/val/test
    recon_train = autoencoder.predict(X_train, batch_size=512, verbose=0)
    recon_val = autoencoder.predict(X_val, batch_size=512, verbose=0)
    recon_test = autoencoder.predict(X_test, batch_size=512, verbose=0)
    train_mse = float(np.mean((X_train - recon_train) ** 2))
    val_mse = float(np.mean((X_val - recon_val) ** 2))
    test_mse = float(np.mean((X_test - recon_test) ** 2))

    # Save models
    autoencoder.save(ae_path)
    encoder.save(enc_path)
    ae_size_bytes = int(os.path.getsize(ae_path))
    enc_size_bytes = int(os.path.getsize(enc_path))

    # Save history CSV
    hist_df = pd.DataFrame(history.history)
    hist_df.insert(0, "epoch", np.arange(1, len(hist_df) + 1))
    hist_df.to_csv(hist_path, index=False)

    # Sample reconstructions for plotting
    sample_idx = np.arange(20)
    payload = {
        "train_latent": z_train,
        "val_latent": z_val,
        "test_latent": z_test,
        "val_orig_sample": X_val[sample_idx],
        "val_recon_sample": recon_val[sample_idx].astype(np.float32),
    }
    np.savez_compressed(cache_path, **payload)

    meta: Dict[str, object] = {
        "architecture": f"Dense(784->256->128->{latent_dim}->128->256->784)",
        "activations": "relu (hidden), linear (latent), sigmoid (output)",
        "loss": "mse",
        "optimizer": "Adam(lr=1e-3)",
        "batch_size": batch_size,
        "max_epochs": epochs,
        "epochs_run": int(len(hist_df)),
        "latent_dim": latent_dim,
        "labels_used": False,
        "fitted_on": "X_train_norm (50,000 samples only); val_loss used solely for early stopping",
        "train_time_sec": round(train_time, 3),
        "encode_all_time_sec": round(encode_time, 3),
        "train_mse": train_mse,
        "val_mse": val_mse,
        "test_mse": test_mse,
        "autoencoder_size_kb": round(ae_size_bytes / 1024.0, 2),
        "encoder_size_kb": round(enc_size_bytes / 1024.0, 2),
        "n_params_total": int(autoencoder.count_params()),
        "n_params_encoder": int(encoder.count_params()),
    }
    save_json(meta, meta_path)
    return payload, meta
