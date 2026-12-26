"""Master reproducible runner for the EE5130 MNIST Mini Project."""

from __future__ import annotations

import os
import sys
import time
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from src.autoencoder import train_or_load_autoencoder
from src.classification import run_feature_comparison, run_validation_tuning_and_final_eval
from src.clustering import run_clustering_experiments
from src.config import RESULTS_DIR, SEED, collect_environment_info, save_json, set_global_seeds
from src.data_utils import load_mnist_splits
from src.features import build_features
from src.generate_report import generate_results_summary
from src.plotting import (
    plot_classification_results,
    plot_clustering_results,
    plot_dataset_and_features,
)


def main() -> int:
    t_start = time.perf_counter()
    set_global_seeds(SEED)
    timings = {}

    print("=" * 72)
    print("EE5130 MNIST Mini Project — Reproducible End-to-End Pipeline")
    print("=" * 72)

    # 1. Environment metadata
    env = collect_environment_info()
    save_json(env, RESULTS_DIR / "environment.json")
    print(f"Python {env['python_version']} | CPU: {env['cpu_physical_cores']}C/{env['cpu_logical_cores']}T | RAM: {env['ram_total_gb']} GB | SEED={SEED}")

    # 2. Data loading (official 60k/10k split -> 50k train / 10k val / 10k test)
    t0 = time.perf_counter()
    data = load_mnist_splits()
    timings["data_prep_sec"] = round(time.perf_counter() - t0, 3)
    print(f"Loaded splits: train={data.X_train_raw.shape}, val={data.X_val_raw.shape}, test={data.X_test_raw.shape} ({timings['data_prep_sec']}s)")

    # 3. Feature extraction (raw, norm, PCA 30/50/100/150 fitted on train only, HOG, img2d)
    t0 = time.perf_counter()
    features = build_features(data)
    timings["features_sec"] = round(time.perf_counter() - t0, 3)
    print(f"Built features: PCA EVR={features.pca_explained_variance}, HOG dim={features.train['hog'].shape[1]} ({timings['features_sec']}s)")

    # 4. Unsupervised autoencoder (NO labels used!)
    t0 = time.perf_counter()
    ae_latents, ae_meta = train_or_load_autoencoder(features)
    timings["autoencoder_sec"] = round(time.perf_counter() - t0, 3)
    print(f"Autoencoder ready: latent_dim={ae_meta['latent_dim']}, test_mse={ae_meta['test_mse']:.6f} ({timings['autoencoder_sec']}s)")

    # 5. Part A: Supervised classification
    t0 = time.perf_counter()
    print("\n=== PART A.1: CLASSIFICATION FEATURE COMPARISON (SHARED 15k -> 10k VAL) ===")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_feature_comparison(data, features)
    timings["clf_feature_comparison_sec"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    print("\n=== PART A.2: VALIDATION TUNING & FINAL TEST EVALUATION ===")
    run_validation_tuning_and_final_eval(data, features)
    timings["clf_tuning_and_test_sec"] = round(time.perf_counter() - t0, 3)

    # 6. Part B: Unsupervised clustering (NO labels during fitting!)
    t0 = time.perf_counter()
    run_clustering_experiments(data, features, ae_latents)
    timings["clustering_sec"] = round(time.perf_counter() - t0, 3)

    # 7. Plots
    t0 = time.perf_counter()
    print("\n=== GENERATING ALL FIGURES (PNG) ===")
    plot_dataset_and_features(data, features)
    plot_classification_results(data)
    plot_clustering_results(data)
    timings["plotting_sec"] = round(time.perf_counter() - t0, 3)

    # 8. Verified summary Markdown
    summary_path = generate_results_summary()
    timings["total_sec"] = round(time.perf_counter() - t_start, 3)
    save_json(timings, RESULTS_DIR / "pipeline_timings.json")

    print("\n" + "=" * 72)
    print(f"PIPELINE COMPLETE in {timings['total_sec']:.1f}s")
    print(f"Timings: {timings}")
    print(f"Summary: {summary_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
