# EE5130 MNIST Mini Project — Reproducible Classification & Clustering Study

A clean, end-to-end, reproducible Python project implementing the **EE5130: Artificial Intelligence and Machine Learning** Mini Project specification on the official MNIST handwritten digit dataset. Every metric, table, figure, and saved model is produced by running `run_all.py` with fixed random seeds and strict train/validation/test separation.

---

## 1. Project Structure

```text
ee5130_mnist_project/
├── run_all.py                  # Master end-to-end reproducible runner
├── requirements.txt            # Pinned package versions from the verified run
├── README.md                   # This file
├── RESULTS_SUMMARY.md          # Auto-generated report pulled strictly from results/*.csv|json
├── src/
│   ├── config.py               # Fixed seeds, paths, documented subset sizes, environment logging
│   ├── data_utils.py           # Official 60k/10k split -> 50k train / 10k val / 10k test
│   ├── features.py             # raw, norm, PCA (30/50/100/150), pure-NumPy HOG (324-d), img2d
│   ├── autoencoder.py          # Unsupervised dense autoencoder (d=32, NO labels used)
│   ├── classification.py       # Feature comparison, val tuning, 11 final classifiers, learning curves
│   ├── clustering.py           # 6 clustering algorithms x 4 features, sweeps, ablations, 2D embeddings
│   ├── plotting.py             # Publication-grade matplotlib figures (PNG)
│   └── generate_report.py      # Generates RESULTS_SUMMARY.md directly from saved artifacts
├── data/                       # Cached splits, features, AE latents, error & visualization bundles
├── models/
│   ├── classification/         # All 11 trained final models (.joblib / .keras)
│   ├── clustering/             # All fitted clustering models (.joblib)
│   └── preprocessors/          # pca_200.joblib, autoencoder_d32.keras, encoder_d32.keras
├── results/                    # Every metric, sweep, distribution, ROC curve, and CM (CSV/JSON)
│   └── confusion_matrices/     # Per-model 10x10 confusion matrix CSVs
└── figures/                    # All PNG plots (dataset, classification/, clustering/)
```

---

## 2. How to Reproduce

```bash
cd ee5130_mnist_project
pip install -r requirements.txt
python run_all.py
```

**Verified Execution Environment** (`results/environment.json`):
- OS: `Windows-11-10.0.26300-SP0`
- CPU: `Intel64 Family 6 Model 186 Stepping 3, GenuineIntel` (10 physical / 12 logical cores)
- RAM: `15.63 GB`
- GPU: None (CPU-only TensorFlow `2.22.0rc0`)
- Python: `3.14.5`
- Fixed Random Seed: `42` (Python, NumPy, TensorFlow/Keras, scikit-learn, UMAP)
- Total end-to-end wall-clock runtime: `3333.965 s` (~55.6 min, recorded in `results/pipeline_timings.json`)

> **Note:** On CPU, CNN tuning (3 configs × up to 10 epochs on 50,000 images) and the `raw`-pixel Linear SVM convergence run (`272.80 s`) account for most of the runtime. All other stages complete in a few minutes.

---

## 3. Data Split & Strict Anti-Leakage Protocol

- **Dataset**: Official MNIST (`mnist_784` v1 via OpenML cache; first 60,000 = official train, last 10,000 = official test).
- **Partition**: Stratified shuffle split (`SEED=42`) extracts **10,000 validation images** from the official 60,000 training set:
  - **Train**: `50,000`
  - **Validation**: `10,000`
  - **Official Test**: `10,000` (touched **once** per final model for final evaluation only)
- **Preprocessing**: PCA (`randomized`, fitted on `X_train / 255.0`), the symmetric autoencoder (`Dense 784→256→128→32→128→256→784`), and all scalings are fitted strictly on the **50,000 training split**. Validation images are used only for hyperparameter tuning and early stopping.
- **Documented Subsets** (identical subset indices shared across every compared method):
  - Classification feature comparison matrix: `15,000` stratified training samples → `10,000` validation split (`results/classification_feature_comparison.csv`).
  - Classification classical hyperparameter tuning: `15,000` stratified training samples → `10,000` validation split (`results/classification_tuning_results.csv`). Final models are all refitted on the **full `50,000` training split**.
  - Clustering main comparison (`6 algorithms × 4 features`): `5,000` stratified training samples (`clu_main_sub_idx`), zero labels used during fitting. A separate full-50,000 scalability benchmark is recorded in `results/clustering_full50k_scalability.csv` for `k-Means`, `Mini-Batch k-Means`, and `GMM (diag)`.

---

## 4. Feature Representations

| Feature | Dim | Details |
| --- | ---: | --- |
| `raw` | 784 | Original pixel intensities `[0, 255]` (`float32`) |
| `norm` | 784 | Normalized pixels `X / 255.0` in `[0, 1]` |
| `pca_30` | 30 | Train-fitted PCA (`73.07%` cumulative variance) |
| `pca_50` | 50 | Train-fitted PCA (`82.48%` cumulative variance) |
| `pca_100` | 100 | Train-fitted PCA (`91.47%` cumulative variance) |
| `pca_150` | 150 | Train-fitted PCA (`94.84%` cumulative variance) |
| `hog` | 324 | Pure-NumPy unsigned HOG (`cell=7×7`, `block=2×2`, `9 bins`, L2-Hys clip `0.2`) |
| `ae_32` | 32 | Unsupervised autoencoder bottleneck (`test_mse = 0.006461`, 25 epochs, no labels) |
| `img2d` | 28×28×1 | Normalized 2D grayscale images for the CNN |

---

## 5. Key Verified Results — Part A (Supervised Classification)

Final evaluation on the **official 10,000 held-out test images** (all 11 models trained on full `50,000` train split; full CSV in `results/classification_test_results.csv`):

| Model | Feature | Val Acc | Test Acc | Macro F1 | Weighted F1 | OvR Macro AUC | Train (s) | Infer (ms/1k) | Size (KB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN (Keras) | `img2d` | 0.9901 | **0.9912** | 0.9911 | 0.9912 | 1.0000 | 226.31 | 85.32 | 4,980.0 |
| SVM (RBF) | `hog` | 0.9861 | **0.9867** | 0.9867 | 0.9867 | 0.9990 | 66.43 | 6,783.64 | 5,532.0 |
| MLP (Keras) | `hog` | 0.9821 | **0.9829** | 0.9828 | 0.9829 | 0.9998 | 35.64 | 12.35 | 1,404.9 |
| Gradient Boosting (HGB) | `hog` | 0.9823 | **0.9800** | 0.9799 | 0.9800 | 0.9998 | 55.75 | 49.74 | 1,759.6 |
| SVM (Linear) | `hog` | 0.9735 | **0.9771** | 0.9770 | 0.9771 | 0.9996 | 20.89 | 5.49 | 25.0 |
| Logistic Regression | `hog` | 0.9722 | **0.9759** | 0.9758 | 0.9759 | 0.9996 | 6.23 | 1.46 | **12.5** |
| k-NN | `hog` | 0.9773 | **0.9739** | 0.9738 | 0.9739 | 0.9968 | 0.02 | 476.30 | 31,678.5 |
| Random Forest | `hog` | 0.9718 | **0.9713** | 0.9712 | 0.9713 | 0.9994 | 33.98 | 38.11 | 30,711.9 |
| LDA | `hog` | 0.9567 | **0.9611** | 0.9609 | 0.9612 | 0.9990 | 1.41 | **0.46** | 36.3 |
| Naive Bayes | `hog` | 0.9121 | **0.9154** | 0.9154 | 0.9157 | 0.9934 | 0.14 | 15.35 | 23.5 |
| Decision Tree | `hog` | 0.8700 | **0.8682** | 0.8671 | 0.8682 | 0.9125 | 46.11 | 1.05 | 133.4 |

> **ROC-AUC note:** `predict_proba` is used for all probabilistic models; `softmax(decision_function)` is used for `LinearSVC` and `SVC(kernel='rbf')` (recorded per model in the `roc_score_source` column of `results/classification_test_results.csv`).

### Notable Classification Findings
- **Impact of normalization (`raw` vs `norm`)**: On the shared 15,000-sample comparison, scaling `[0, 255] → [0, 1]` cut Linear SVM training time from **272.80 s → 4.81 s** (~57× faster) and raised val accuracy **0.8657 → 0.8969**; Logistic Regression dropped from **24.44 s → 2.55 s** (`0.8811 → 0.9061`).
- **Dominance of HOG features**: The 324-dim HOG descriptor achieved the highest validation accuracy for **every single model** tested (including beating raw pixels on the Keras MLP: `0.9821` vs `0.9801` with a smaller network). In contrast, PCA *degraded* Decision Tree accuracy (`0.8297` on `norm` → `0.7819` on `pca_150`) because axis-aligned splits lose locality along rotated PCA components.
- **Most-confused digit pairs**: Across classical models, **`4 ↔ 9`** and **`7 ↔ 9`** dominate errors (e.g., Naive Bayes `7→9`: 100 errors; k-NN `4→9`: 36; SVM RBF `9→4`: 12, `4→9`: 10). The CNN makes only **88 total errors out of 10,000** (`3→5`: 6, `8→5`: 6, `6→5`: 5), predominantly on genuinely ambiguous handwriting (see `figures/classification/error_examples_cnn_keras.png`).
- **Deployment trade-offs**: Best accuracy → **CNN (99.12%)**; smallest strong model → **Logistic Regression on HOG (12.5 KB, 97.59%, 1.46 ms/1k)**; fastest inference → **LDA on HOG (0.46 ms/1k, 96.11%)**; slowest inference → **SVM RBF (6,784 ms/1k)** due to kernel evaluation over support vectors.

---

## 6. Key Verified Results — Part B (Unsupervised Clustering, NO Labels in Fit)

> **Critical comparability caveat:** Internal metrics (**Silhouette, Davies-Bouldin, Calinski-Harabasz, WCSS**) depend on the scale and geometry of the input feature space. They are **NOT directly comparable across different feature spaces** (`raw`, `norm`, `pca_50`, `ae_32`). Compare them only across algorithms inside the **same** feature space.

Shared `n = 5,000` stratified subset (`results/clustering_main_comparison.csv`). External metrics (`ARI`, `NMI`, `Homogeneity`, `Completeness`, `V-measure`) are evaluated strictly **after** fitting.

- **Best overall external alignment (main matrix)**: **Spectral (`nn=15`) on `ae_32`** achieved `ARI = 0.5411`, `NMI = 0.6871`, `V-measure = 0.6871`. In the parameter ablation (`results/clustering_param_ablations.csv`), **`Spectral (nn=10, ae_32)`** reached **`ARI = 0.56365` (`0.5636` IEEE-754 half-even), `NMI = 0.7012`**.
- **Internal vs. external metric divergence**: Inside `ae_32`, `k-Means` scored best on Silhouette (`0.0987`), Davies-Bouldin (`2.1361`), and Calinski-Harabasz (`308.05`) yet achieved only `ARI = 0.2837`. Similarly, sweeping PCA dimension from `10 → 100` for `k-Means` *decreased* Silhouette (`0.1714 → 0.0696`) while *increasing* ARI (`0.3321 → 0.3669`) and NMI (`0.4652 → 0.4841`). Euclidean compactness penalizes curved digit manifolds that graph-based Spectral clustering follows naturally.
- **Scale invariance of `raw` vs `norm`**: `k-Means`, `Mini-Batch k-Means`, `Agglomerative (Ward)`, `Spectral`, and `DBSCAN` yielded identical internal and external metrics on `raw` and `norm` (with `WCSS` scaled by `255² = 65,025` and `eps` scaled by `255`). `GMM (diag)` shifted slightly (`ARI 0.2925 → 0.2991`) because `reg_covar` (`1.0` vs `1e-4`) is not scale-equivariant.
- **GMM covariance & Agglomerative linkage ablations**: Using `covariance_type='full'` lifted GMM on `ae_32` from `ARI = 0.2769` (`diag`) to **`0.5110`** (`NMI = 0.6520`). On `pca_50`, `ward` linkage (`ARI = 0.4856`) far outperformed `complete` (`0.1349`) and `average` (`0.0843`).
- **DBSCAN noise points (no forced `k=10`)**: High-dimensional Euclidean density struggled to separate digit clusters cleanly. On `raw`/`norm` (`eps=1773.283` / `6.954`, `min_samples=5`) DBSCAN produced only **2 clusters** with **324 noise points (6.48%)** (`ARI = 0.0020`). On `pca_50` (`eps=5.099`, `min_samples=10`) it produced **2 clusters** with **870 noise points (17.40%)**. On `ae_32` (`eps=10.944`, `min_samples=10`) it found **10 clusters**, **but marked 2,920 / 5,000 points (58.40%) as noise** (`ARI = 0.1515`, `NMI = 0.4335`). All swept configs are in `results/clustering_dbscan_sweep.csv`.
- **WCSS applicability**: Reported only for centroid-based methods (`k-Means`, `Mini-Batch k-Means`) and left `N/A` (`NaN`) for `GMM`, `Agglomerative`, `Spectral`, and `DBSCAN`.
- **Full 50,000 scalability check** (`results/clustering_full50k_scalability.csv`): `k-Means` (`pca_50`: `ARI = 0.3584`, `1.82 s`), `Mini-Batch k-Means` (`pca_50`: `ARI = 0.3375`, `0.91 s`), and `GMM (diag)` (`ae_32`: `ARI = 0.2929`, `NMI = 0.4640`, `3.98 s`) closely matched the 5,000-sample results, confirming the subset is representative.

---

## 7. Saved Artifacts Inventory

- **Tables (`results/`)**: `environment.json`, `dataset_summary.json`, `pca_summary.json`, `autoencoder_summary.json`, `autoencoder_history.csv`, `pipeline_timings.json`, `classification_feature_comparison.csv`, `classification_tuning_results.csv`, `classification_best_configs.json`, `classification_test_results.csv`, `classification_per_digit_metrics.csv`, `classification_confused_pairs.csv`, `classification_learning_curves.csv`, `classification_roc_curves.json`, `mlp_learning_curve.csv`, `cnn_learning_curve.csv`, `confusion_matrices/cm_*.csv`, `clustering_main_comparison.csv`, `clustering_dbscan_sweep.csv`, `clustering_k_sweep.csv`, `clustering_gmm_bic_aic.csv`, `clustering_param_ablations.csv`, `clustering_pca_dim_sweep.csv`, `clustering_full50k_scalability.csv`, `clustering_cluster_sizes.csv`, `clustering_digit_distributions.csv`, `clustering_representative_indices.json`, `clustering_protocol_notes.json`.
- **Figures (`figures/`)**: sample grid, class distribution, PCA explained variance, AE loss & reconstructions, classification feature heatmap, test accuracy/F1 bar chart, accuracy vs time/size trade-offs, inference latency, confusion matrix grid + top-3 high-res CMs, per-digit F1 heatmap, macro OvR ROC curves, classical/MLP/CNN learning curves, top-3 misclassified test image grids, clustering external metrics, per-space internal Silhouette panels, `k`-sweep, WCSS elbow curves, GMM BIC/AIC, DBSCAN k-distance curves, PCA/t-SNE/UMAP projections (true digits + all 6 algorithms), cluster sizes, digit distribution heatmaps, and representative centroid images.
- **Models (`models/`)**: all 11 trained classification models, all fitted clustering models, PCA transformer, and unsupervised autoencoder/encoder.

---

## 8. Limitations & Known Warnings

1. **Single random seed (`42`)**: While reproducible, repeated-seed mean ± std intervals were not run across all models due to CPU budget.
2. **Subset-based comparisons**: The clustering main matrix and classification feature/tuning sweeps use fixed stratified subsets (`5,000` and `15,000` samples respectively). Final classifiers are all trained on the full `50,000` training split.
3. **Convergence warning on unscaled/weakly-regularized Logistic Regression**: `lbfgs` reached `max_iter=250` on `norm` with `C=5.0` (a useful diagnostic showing sensitivity to regularization and scaling).
4. **2D projection distortion**: PCA, t-SNE, and UMAP visualizations distort high-dimensional distances and should be interpreted alongside quantitative metrics, digit distributions, and representative images.
5. **CPU-only Keras execution**: No CUDA GPU is available on native Windows for TensorFlow `>=2.11`.
6. **UMAP determinism warning**: Setting `random_state=42` forces single-threaded UMAP execution (`n_jobs=1`), which is slightly slower but reproducible.
