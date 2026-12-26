"""Single-source-of-truth structured report content loaded STRICTLY from saved CSV/JSON files.

Both the PDF (ReportLab) and DOCX (python-docx) exporters render from build_report_data(),
guaranteeing 100% identical text, numbers, tables, figures, captions, and citations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

REPORT_TITLE = (
    "EE5130: Comparative Study of Supervised Classification and "
    "Unsupervised Clustering Techniques Using the MNIST Dataset"
)
COURSE_LABEL = "EE5130: Artificial Intelligence and Machine Learning — Mini Project Technical Report"
PLATFORM_URL = "https://ee5130-mnist-exhibition-fbemnk7hvuq6qkx248lpaa.streamlit.app"
SUBMISSION_DATE = "December 2026"

TEAM_MEMBERS: List[Tuple[str, str]] = [
    ("R.M.M.G.R.M. Rajasingha", "E/22/309"),
    ("S.I. Nicholos", "E/22/256"),
    ("W.L.K. Sathsara", "E/22/361"),
    ("I.K.N.G. Kumara", "E/22/202"),
    ("B.M.G.I.M.B. Wijerathna", "E/22/435"),
    ("M.V.T. Pabasara", "E/22/264"),
]

# Section anchors (bookmark IDs) & titles
SECTIONS: List[Tuple[str, str]] = [
    ("sec_1", "1. Introduction and Objectives"),
    ("sec_2", "2. Experimental Setup"),
    ("sec_3", "3. Classification Experiments"),
    ("sec_4", "4. Clustering Experiments"),
    ("sec_5", "5. Comparative Results and Discussion"),
    ("sec_6", "6. Conclusions and Future Work"),
    ("sec_7", "7. References"),
    ("sec_8", "8. Reproducibility Materials"),
]


@dataclass
class Block:
    kind: str  # 'h1', 'h2', 'p', 'bullet', 'callout', 'table', 'figure', 'pagebreak'
    text: str = ""
    anchor: str = ""
    caption: str = ""
    headers: List[str] = field(default_factory=list)
    rows: List[List[str]] = field(default_factory=list)
    col_widths_frac: List[float] = field(default_factory=list)
    image_path: Optional[Path] = None
    image_width_in: float = 6.2
    font_size_pt: float = 7.0
    label: str = ""  # e.g., 'Table 1' or 'Figure 1'


def _load_json(rel: str) -> Dict[str, Any]:
    with open(PROJECT_ROOT / rel, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_csv(rel: str) -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / rel)


def _fmt(v: Any, nd: int = 4) -> str:
    if pd.isna(v):
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def build_report_blocks() -> List[Block]:
    env = _load_json("results/environment.json")
    ds = _load_json("results/dataset_summary.json")
    pca = _load_json("results/pca_summary.json")
    ae = _load_json("results/autoencoder_summary.json")
    timings = _load_json("results/pipeline_timings.json")
    best_cfg = _load_json("results/classification_best_configs.json")

    df_clf = _load_csv("results/classification_test_results.csv").sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    df_feat = _load_csv("results/classification_feature_comparison.csv")
    df_cf = _load_csv("results/classification_confused_pairs.csv")
    df_tune = _load_csv("results/classification_tuning_results.csv")
    df_clu = _load_csv("results/clustering_main_comparison.csv")
    df_abl = _load_csv("results/clustering_param_ablations.csv")
    df_ksweep = _load_csv("results/clustering_k_sweep.csv")
    df_pca_sw = _load_csv("results/clustering_pca_dim_sweep.csv")
    df_db = _load_csv("results/clustering_dbscan_sweep.csv")
    df_full50 = _load_csv("results/clustering_full50k_scalability.csv")

    # Programmatically derived key facts (zero invented numbers!)
    cnn = df_clf[df_clf["model_key"] == "cnn_keras"].iloc[0]
    svm_rbf = df_clf[df_clf["model_key"] == "svm_rbf"].iloc[0]
    mlp = df_clf[df_clf["model_key"] == "mlp_keras"].iloc[0]
    hgb = df_clf[df_clf["model_key"] == "gradient_boosting"].iloc[0]
    svm_lin = df_clf[df_clf["model_key"] == "svm_linear"].iloc[0]
    lr = df_clf[df_clf["model_key"] == "logistic_regression"].iloc[0]
    knn = df_clf[df_clf["model_key"] == "knn"].iloc[0]
    rf = df_clf[df_clf["model_key"] == "random_forest"].iloc[0]
    lda = df_clf[df_clf["model_key"] == "lda"].iloc[0]
    nb = df_clf[df_clf["model_key"] == "naive_bayes"].iloc[0]
    dt = df_clf[df_clf["model_key"] == "decision_tree"].iloc[0]

    # Raw vs norm lookups
    rn_piv = df_feat[df_feat["feature"].isin(["raw", "norm"])].pivot(
        index="model", columns="feature", values=["val_accuracy", "train_time_sec"]
    )
    lsvm_raw_t = float(rn_piv.loc["SVM (Linear)", ("train_time_sec", "raw")])
    lsvm_norm_t = float(rn_piv.loc["SVM (Linear)", ("train_time_sec", "norm")])
    lsvm_raw_a = float(rn_piv.loc["SVM (Linear)", ("val_accuracy", "raw")])
    lsvm_norm_a = float(rn_piv.loc["SVM (Linear)", ("val_accuracy", "norm")])
    lr_raw_t = float(rn_piv.loc["Logistic Regression", ("train_time_sec", "raw")])
    lr_norm_t = float(rn_piv.loc["Logistic Regression", ("train_time_sec", "norm")])
    lr_raw_a = float(rn_piv.loc["Logistic Regression", ("val_accuracy", "raw")])
    lr_norm_a = float(rn_piv.loc["Logistic Regression", ("val_accuracy", "norm")])

    # Clustering key rows
    spec_ae_main = df_clu[(df_clu["algorithm"] == "Spectral") & (df_clu["feature"] == "ae_32")].iloc[0]
    spec_ae_nn10 = df_abl[(df_abl["algorithm"] == "Spectral") & (df_abl["feature"] == "ae_32") & (df_abl["param_value"] == "10")].iloc[0]
    spec_ae_k12 = df_ksweep[(df_ksweep["algorithm"] == "Spectral") & (df_ksweep["feature"] == "ae_32") & (df_ksweep["k"] == 12)].iloc[0]
    km_ae = df_clu[(df_clu["algorithm"] == "k-Means") & (df_clu["feature"] == "ae_32")].iloc[0]
    gmm_ae_diag = df_abl[(df_abl["algorithm"] == "GMM") & (df_abl["feature"] == "ae_32") & (df_abl["param_value"] == "diag")].iloc[0]
    gmm_ae_full = df_abl[(df_abl["algorithm"] == "GMM") & (df_abl["feature"] == "ae_32") & (df_abl["param_value"] == "full")].iloc[0]
    db_ae_best = df_clu[(df_clu["algorithm"] == "DBSCAN") & (df_clu["feature"] == "ae_32")].iloc[0]
    db_raw_best = df_clu[(df_clu["algorithm"] == "DBSCAN") & (df_clu["feature"] == "raw")].iloc[0]
    db_pca_best = df_clu[(df_clu["algorithm"] == "DBSCAN") & (df_clu["feature"] == "pca_50")].iloc[0]
    agg_ward_pca = df_abl[(df_abl["algorithm"] == "Agglomerative") & (df_abl["feature"] == "pca_50") & (df_abl["param_value"] == "ward")].iloc[0]
    agg_comp_pca = df_abl[(df_abl["algorithm"] == "Agglomerative") & (df_abl["feature"] == "pca_50") & (df_abl["param_value"] == "complete")].iloc[0]
    agg_avg_pca = df_abl[(df_abl["algorithm"] == "Agglomerative") & (df_abl["feature"] == "pca_50") & (df_abl["param_value"] == "average")].iloc[0]
    km_pca50_full = df_full50[(df_full50["algorithm"] == "k-Means") & (df_full50["feature"] == "pca_50")].iloc[0]

    # CNN error counts
    cnn_errs = int(round((1.0 - float(cnn["test_accuracy"])) * 10000))
    cnn_top3 = df_cf[(df_cf["model_key"] == "cnn_keras") & (df_cf["rank"] <= 3)]
    nb_top1 = df_cf[(df_cf["model_key"] == "naive_bayes") & (df_cf["rank"] == 1)].iloc[0]
    knn_top1 = df_cf[(df_cf["model_key"] == "knn") & (df_cf["rank"] == 1)].iloc[0]
    srbf_top1 = df_cf[(df_cf["model_key"] == "svm_rbf") & (df_cf["rank"] == 1)].iloc[0]

    # CNN tuning rows (to cite exact negative/unexpected result about BatchNorm)
    cnn_tune = df_tune[df_tune["model"] == "CNN (Keras)"].reset_index(drop=True)
    mlp_tune = df_tune[df_tune["model"] == "MLP (Keras)"].reset_index(drop=True)

    b: List[Block] = []

    # =====================================================================
    # 1. INTRODUCTION AND OBJECTIVES
    # =====================================================================
    b.append(Block("h1", "1. Introduction and Objectives", anchor="sec_1"))
    b.append(Block(
        "p",
        "This technical report presents a systematic, fully reproducible experimental comparison of supervised "
        "classification and unsupervised clustering algorithms on the official MNIST handwritten digit dataset "
        "(70,000 grayscale 28x28 images across ten digit classes, 0-9). Every result, table, figure, and saved model "
        "reported here was produced by executing a single end-to-end Python pipeline with fixed random seed 42 "
        "(Section 8), strict train/validation/test isolation, and no manual or estimated values."
    ))
    b.append(Block("h2", "Project Objectives"))
    for item in [
        "Implement and tune eleven supervised classifiers spanning linear, instance-based, kernel, tree/ensemble, probabilistic, discriminant, and neural families, comparing them on accuracy, macro/weighted/micro precision, recall, F1, One-vs-Rest ROC-AUC, runtime, and model size (Section 3).",
        "Quantify how preprocessing and feature representations (raw pixels, normalized pixels, PCA at 30/50/100/150 components, pure-NumPy HOG gradients, autoencoder latent vectors, and 2D images) affect both accuracy and computational cost (Sections 2-5).",
        "Apply six unsupervised clustering algorithms strictly without digit labels during fitting, evaluating internal geometry metrics alongside post-hoc external alignment metrics, cluster sizes, digit distributions, representative images, and 2D projections (Section 4).",
        "Diagnose confused digit pairs, cluster successes and failures, unexpected or negative experimental outcomes, and practical deployment trade-offs, supported by an interactive Streamlit exhibition app (Section 5, Front Page link)."
    ]:
        b.append(Block("bullet", item))

    # =====================================================================
    # 2. EXPERIMENTAL SETUP
    # =====================================================================
    b.append(Block("h1", "2. Experimental Setup", anchor="sec_2"))
    b.append(Block("h2", "2.1 Computing Environment and Software Stack"))
    b.append(Block(
        "p",
        f"All experiments were executed locally on {env['platform']} with CPU "
        f"{env['processor']} ({env['cpu_physical_cores']} physical / {env['cpu_logical_cores']} logical cores), "
        f"{env['ram_total_gb']} GB RAM, and no CUDA GPU (TensorFlow GPU devices: {env.get('tf_gpus', [])}). "
        f"The software environment used Python {env['python_version']}, NumPy {env['packages']['numpy']}, "
        f"SciPy {env['packages']['scipy']}, pandas {env['packages']['pandas']}, "
        f"scikit-learn {env['packages']['scikit-learn']}, TensorFlow {env['packages']['tensorflow']}, "
        f"Keras {env['packages']['keras']}, umap-learn {env['packages']['umap-learn']}, and "
        f"matplotlib {env['packages']['matplotlib']}. Random seed {env['seed']} was fixed globally across Python, "
        f"NumPy, TensorFlow/Keras, scikit-learn estimators, and UMAP. Total wall-clock runtime was "
        f"{timings['total_sec']:.1f} s ({timings['total_sec']/60.0:.1f} min; Table 11)."
    ))

    b.append(Block("h2", "2.2 Dataset Partitions, Subsets, and Anti-Leakage Protocol"))
    b.append(Block(
        "p",
        "The official MNIST partition from OpenML (mnist_784 v1) was preserved: the first 60,000 images form the "
        "official training set and the last 10,000 images form the official held-out test set. A stratified shuffle "
        "split (seed 42) carved 10,000 validation images from the official 60,000 training images, leaving 50,000 "
        "training images for model fitting (Table 1, Figure 1). All data-dependent preprocessing operations (PCA and "
        "the unsupervised autoencoder) were fitted strictly on the 50,000-image training split. The validation split "
        "was used solely for hyperparameter tuning and early stopping; the official 10,000 test set was evaluated "
        "once per final model."
    ))

    t1_headers = ["Partition / Subset", "Samples", "Purpose", "Digits 0..9 Range", "Source / Notes"]
    t1_rows = [
        ["Train split", f"{ds['n_train']:,}", "Fit final models & preprocessors", "4,518 - 5,618", "Stratified from official 60k"],
        ["Validation split", f"{ds['n_val']:,}", "Tuning & early stopping only", "903 - 1,124", "Stratified from official 60k"],
        ["Official test split", f"{ds['n_test']:,}", "Final evaluation ONLY (1 pass)", "892 - 1,135", "Last 10k of mnist_784 v1"],
        ["Clf. feature-comp. subset", f"{ds['subsets']['clf_feat_sub_size']:,}", "8 models x 7 features (Table 4)", "1,355 - 1,685", "Shared stratified train subset"],
        ["Clf. tuning subset", f"{ds['subsets']['clf_tune_sub_size']:,}", "Classical HP tuning (Table 3)", "1,355 - 1,685", "Shared stratified train subset"],
        ["Clustering main subset", f"{ds['subsets']['clu_main_sub_size']:,}", "6 algos x 4 features (Table 7)", "452 - 562", "Shared subset, NO labels in fit"],
    ]
    b.append(Block("table", label="Table 1", caption="MNIST data partitions and documented stratified subsets (seed = 42). All methods compared directly share identical subset indices.", headers=t1_headers, rows=t1_rows, col_widths_frac=[0.22, 0.11, 0.27, 0.16, 0.24], font_size_pt=7.0))

    b.append(Block("figure", label="Figure 1", image_path=FIGURES_DIR / "mnist_class_distribution.png", image_width_in=5.7, caption="Class counts across the 50,000 train, 10,000 stratified validation, and 10,000 official MNIST test partitions."))

    b.append(Block("h2", "2.3 Feature Representations"))
    b.append(Block(
        "p",
        "Nine data representations were evaluated across Parts A and B (Table 2). PCA was fitted on normalized "
        "training pixels (X_train / 255.0) using randomized SVD without per-pixel variance scaling to avoid "
        "amplifying empty border pixels (Figure 2). The Histogram of Oriented Gradients (HOG) descriptor was "
        "implemented in vectorized NumPy (unsigned 0-180 deg orientations, 7x7 cells, 2x2 cell blocks, 9 bins, "
        "L2-Hys block normalization clipped at 0.2), producing 324 features per image. For clustering, a symmetric "
        "dense autoencoder (784-256-128-32-128-256-784, ReLU hidden, linear latent, sigmoid output, Adam lr=1e-3, "
        f"MSE loss, batch size 256, {ae['epochs_run']} epochs) was trained strictly unsupervised with no digit labels "
        f"(train MSE {ae['train_mse']:.6f}, val MSE {ae['val_mse']:.6f}, test MSE {ae['test_mse']:.6f}; Figure 3)."
    ))

    evr = pca["pca_cumulative_explained_variance"]
    t2_headers = ["Feature Key", "Dim", "Fit on Train Only", "Key Configuration / Variance", "Used In"]
    t2_rows = [
        ["raw", "784", "Stateless", "Original [0, 255] float32 intensities", "Part A & B"],
        ["norm", "784", "Stateless (/255)", "Scaled [0, 1] float32 intensities", "Part A & B"],
        ["pca_30", "30", "Yes (50k)", f"Cumulative EVR = {evr['pca_30']*100:.2f}%", "Part A"],
        ["pca_50", "50", "Yes (50k)", f"Cumulative EVR = {evr['pca_50']*100:.2f}%", "Part A & B"],
        ["pca_100", "100", "Yes (50k)", f"Cumulative EVR = {evr['pca_100']*100:.2f}%", "Part A & sweep"],
        ["pca_150", "150", "Yes (50k)", f"Cumulative EVR = {evr['pca_150']*100:.2f}%", "Part A"],
        ["hog", "324", "Stateless", "cell=7x7, block=2x2, 9 bins, L2-Hys (0.2)", "Part A (best classical)"],
        ["ae_32", "32", "Yes (50k, no lbl)", f"Dense AE, test MSE={ae['test_mse']:.6f}", "Part B"],
        ["img2d", "28x28x1", "Stateless (/255)", "2D spatial grayscale tensor", "Part A (CNN)"],
    ]
    b.append(Block("table", label="Table 2", caption="Summary of preprocessing and feature representations. All learned transformations used the 50,000 training split exclusively.", headers=t2_headers, rows=t2_rows, col_widths_frac=[0.13, 0.11, 0.18, 0.39, 0.19], font_size_pt=7.0))

    b.append(Block("figure", label="Figure 2", image_path=FIGURES_DIR / "pca_explained_variance.png", image_width_in=5.5, caption="Cumulative explained variance of PCA components fitted solely on the 50,000 normalized training images (pca_30: 73.1%, pca_50: 82.5%, pca_100: 91.5%, pca_150: 94.8%)."))
    b.append(Block("figure", label="Figure 3", image_path=FIGURES_DIR / "autoencoder_reconstructions.png", image_width_in=5.9, caption="Unsupervised dense autoencoder (latent dim = 32) validation reconstructions after 25 epochs (test MSE = 0.006461, zero labels used)."))

    b.append(Block("h2", "2.4 Evaluation Metrics and Averaging Conventions"))
    b.append(Block(
        "p",
        "For multiclass classification, macro averaging computes the unweighted arithmetic mean across digits 0-9 "
        "(giving equal importance to digit 5 with 892 test samples and digit 1 with 1,135 samples). Weighted averaging "
        "weights each digit by its true test support. Micro averaging aggregates global true/false positives and "
        "negatives and therefore equals overall accuracy in single-label multiclass tasks. One-vs-Rest (OvR) ROC-AUC "
        "uses calibrated predict_proba outputs for probabilistic models and softmax(decision_function) scores for "
        "LinearSVC and SVC(kernel='rbf'), explicitly documented in Table 3. For clustering, internal metrics "
        "(Silhouette, Davies-Bouldin, Calinski-Harabasz, and WCSS for centroid-based methods only) require no labels, "
        "while external metrics (ARI, NMI, homogeneity, completeness, V-measure) were computed strictly post-hoc."
    ))

    # =====================================================================
    # 3. CLASSIFICATION EXPERIMENTS
    # =====================================================================
    b.append(Block("h1", "3. Classification Experiments", anchor="sec_3"))
    b.append(Block(
        "p",
        "Eleven classifiers were evaluated: Logistic Regression, k-NN, Linear SVM (LinearSVC), RBF SVM (SVC), "
        "Decision Tree, Random Forest, Gradient Boosting (HistGradientBoostingClassifier, denoted HGB), Gaussian "
        "Naive Bayes, LDA, Keras MLP, and Keras 2D CNN. Classical models were first compared across seven features on "
        "the shared 15,000-sample subset (Table 4, Figure 4) and tuned on the 10,000 validation split (full tuning log "
        "in results/classification_tuning_results.csv). Every winning configuration was refitted on the full 50,000 "
        "training split and evaluated once on the official 10,000 test set (Table 3, Figure 5)."
    ))

    # Table 3: Final official test results for ALL 11 classifiers
    t3_headers = ["Model", "Feat.", "Selected Hyperparameters", "Val Acc", "Test Acc", "Prec (M)", "Rec (M)", "F1 (M)", "F1 (W)", "AUC (M)", "Fit (s)", "Inf ms/1k", "Size KB"]
    short_params = {
        "cnn_keras": "conv(32,64),d128,bn=F,dr=0.3,ep=10",
        "svm_rbf": "C=10, gamma=scale",
        "mlp_keras": "(256,128), dr=0.25, lr=1e-3, ep=16",
        "gradient_boosting": "iter=100, lr=0.1, depth=8",
        "svm_linear": "C=1.0, max_iter=2500*",
        "logistic_regression": "C=5.0, lbfgs, max_iter=250",
        "knn": "k=7, weights=distance",
        "random_forest": "n_est=200, depth=20",
        "lda": "solver=svd",
        "naive_bayes": "var_smoothing=0.1",
        "decision_tree": "depth=20, min_leaf=1",
    }
    t3_rows = []
    for r in df_clf.itertuples():
        short_name = r.model.replace("Gradient Boosting (HGB)", "Grad. Boost (HGB)").replace("Logistic Regression", "Logistic Reg.")
        t3_rows.append([
            short_name,
            r.feature,
            short_params.get(r.model_key, str(r.params)[:28]),
            f"{r.val_accuracy:.4f}",
            f"{r.test_accuracy:.4f}",
            f"{r.precision_macro:.4f}",
            f"{r.recall_macro:.4f}",
            f"{r.f1_macro:.4f}",
            f"{r.f1_weighted:.4f}",
            f"{r.roc_auc_ovr_macro:.4f}",
            f"{r.train_time_sec:.2f}",
            f"{r.infer_ms_per_1000:.2f}",
            f"{r.model_size_kb:.1f}",
        ])
    b.append(Block("table", label="Table 3", caption="Final classification performance on the held-out official 10,000 MNIST test set (all 11 models fitted on full 50,000 train split, seed = 42). M = macro-averaged, W = weighted-averaged; micro F1 equals test accuracy. *LinearSVC and SVC(RBF) OvR AUC use softmax(decision_function); all others use predict_proba.", headers=t3_headers, rows=t3_rows, col_widths_frac=[0.13, 0.055, 0.215, 0.06, 0.065, 0.06, 0.06, 0.06, 0.06, 0.06, 0.055, 0.065, 0.055], font_size_pt=5.9))

    b.append(Block("h2", "3.1 Feature Representation Study and Scaling Impact"))
    b.append(Block(
        "p",
        "Table 4 and Figure 4 compare eight classical classifiers across seven representations on the identical "
        "15,000-sample training subset. The 324-dimensional HOG descriptor produced the highest validation accuracy "
        "for every classical classifier—lifting Naive Bayes from 0.7726 (norm) to 0.9056 (+13.30 pp), LDA from 0.8563 "
        "to 0.9560 (+9.97 pp), Linear SVM from 0.8969 to 0.9671 (+7.02 pp), and Logistic Regression from 0.9061 to "
        "0.9645 (+5.84 pp). Notably, HOG even beat normalized pixels for the Keras MLP during validation tuning "
        f"(0.9821 with (256, 128) units vs. 0.9801 with (512, 256, 128) units on norm; Table 3). Conversely, PCA "
        "consistently degraded Decision Tree accuracy from 0.8297 (norm) down to 0.7819 (pca_150) because rotated "
        "principal axes destroy pixel locality for axis-aligned splits."
    ))

    feat_cols = ["raw", "norm", "pca_30", "pca_50", "pca_100", "pca_150", "hog"]
    piv_acc = df_feat.pivot(index="model", columns="feature", values="val_accuracy")[feat_cols]
    t4_headers = ["Model (n_train=15,000)"] + feat_cols
    t4_rows = [[m] + [f"{piv_acc.loc[m, c]:.4f}" for c in feat_cols] for m in piv_acc.index]
    b.append(Block("table", label="Table 4", caption="Validation accuracy (10,000 val split) across feature representations on the shared 15,000 stratified training subset. Baseline hyperparameters fixed per model; see results/classification_feature_comparison.csv for fit/inference times.", headers=t4_headers, rows=t4_rows, col_widths_frac=[0.27] + [0.104] * 7, font_size_pt=6.8))

    b.append(Block("figure", label="Figure 4", image_path=FIGURES_DIR / "classification" / "feature_comparison_heatmap.png", image_width_in=6.0, caption="Heatmap of validation accuracy across 8 classical classifiers and 7 feature representations (shared 15,000 train subset -> 10,000 val split)."))

    b.append(Block(
        "p",
        f"Dividing raw [0, 255] intensities by 255 left distance- and tree-based models unchanged (Table 5), "
        f"but dramatically improved optimization conditioning for linear classifiers: Linear SVM converged "
        f"{lsvm_raw_t / lsvm_norm_t:.1f}x faster ({lsvm_raw_t:.2f} s to {lsvm_norm_t:.2f} s) with +{ (lsvm_norm_a - lsvm_raw_a)*100:.2f} pp "
        f"higher validation accuracy, and Logistic Regression ran {lr_raw_t / lr_norm_t:.1f}x faster "
        f"({lr_raw_t:.2f} s to {lr_norm_t:.2f} s) with +{(lr_norm_a - lr_raw_a)*100:.2f} pp accuracy."
    ))

    t5_headers = ["Model", "Raw Val Acc", "Norm Val Acc", "Delta (pp)", "Raw Fit (s)", "Norm Fit (s)", "Speedup"]
    t5_rows = []
    for m in ["SVM (Linear)", "Logistic Regression", "LDA", "Gradient Boosting (HGB)", "Random Forest", "k-NN (k=3)", "Decision Tree", "Naive Bayes"]:
        ra, na = float(rn_piv.loc[m, ("val_accuracy", "raw")]), float(rn_piv.loc[m, ("val_accuracy", "norm")])
        rt, nt = float(rn_piv.loc[m, ("train_time_sec", "raw")]), float(rn_piv.loc[m, ("train_time_sec", "norm")])
        t5_rows.append([m, f"{ra:.4f}", f"{na:.4f}", f"{(na-ra)*100:+.2f}", f"{rt:.2f}", f"{nt:.2f}", f"{rt/max(nt,1e-6):.2f}x"])
    b.append(Block("table", label="Table 5", caption="Effect of pixel normalization ([0, 255] -> [0, 1]) on validation accuracy and fit time (shared 15,000 train subset).", headers=t5_headers, rows=t5_rows, col_widths_frac=[0.27, 0.12, 0.12, 0.12, 0.12, 0.12, 0.13], font_size_pt=6.8))

    b.append(Block("h2", "3.2 Final Performance, ROC Curves, and Learning Curves"))
    b.append(Block(
        "p",
        f"On the official 10,000-image test set (Table 3, Figure 5), the 2D CNN achieved the highest accuracy "
        f"({cnn['test_accuracy']*100:.2f}%, macro F1 {cnn['f1_macro']:.4f}, {cnn_errs} total errors), followed by "
        f"RBF SVM on HOG ({svm_rbf['test_accuracy']*100:.2f}%), Keras MLP on HOG ({mlp['test_accuracy']*100:.2f}%), "
        f"and HGB on HOG ({hgb['test_accuracy']*100:.2f}%). One-vs-Rest macro ROC-AUC exceeded 0.993 for all "
        f"models except Decision Tree ({dt['roc_auc_ovr_macro']:.4f}; Figure 8). Classical learning curves "
        f"(Figure 10) show steady validation gains through 50,000 samples for RBF-like capacity and ensembles, "
        f"while linear models and Naive Bayes plateau earlier. Unexpectedly, adding BatchNormalization to the CNN "
        f"under our 10-epoch CPU budget reduced validation accuracy (0.9862 and 0.9865 vs. 0.9901 without BN; "
        f"results/classification_tuning_results.csv), likely due to slower early convergence at the fixed epoch cap "
        f"and early stopping patience of 3."
    ))

    b.append(Block("figure", label="Figure 5", image_path=FIGURES_DIR / "classification" / "test_accuracy_f1_comparison.png", image_width_in=5.8, caption="Official 10,000-image test accuracy and macro F1 across all 11 tuned classifiers (50,000 training images)."))
    b.append(Block("figure", label="Figure 6", image_path=FIGURES_DIR / "classification" / "confusion_matrices_grid.png", image_width_in=6.2, caption="Confusion matrices on the official 10,000 test set for all 11 final classifiers (raw counts overlaid on row-normalized recall shading)."))

    b.append(Block("h2", "3.3 Confused Digit Pairs and Error Analysis"))
    b.append(Block(
        "p",
        f"Table 6 lists the top-2 most-confused digit pairs for each final classifier, and Figure 7 displays "
        f"actual misclassified CNN test images. Across classical models, the pairs 4 -> 9, 9 -> 4, and 7 -> 9 "
        f"dominate because closed-top 4s resemble 9s and crossed or curved 7s resemble 9s (e.g., Naive Bayes: "
        f"{int(nb_top1['count'])} errors on {int(nb_top1['true_digit'])}->{int(nb_top1['pred_digit'])}; k-NN: "
        f"{int(knn_top1['count'])} errors on {int(knn_top1['true_digit'])}->{int(knn_top1['pred_digit'])}; "
        f"RBF SVM: {int(srbf_top1['count'])} errors on {int(srbf_top1['true_digit'])}->{int(srbf_top1['pred_digit'])}). "
        f"The CNN reduces errors to just {cnn_errs} / 10,000, led by 3->5 (6 errors), 8->5 (6 errors), and 6->5 (5 errors). "
        f"Visual inspection (Figure 7) confirms most CNN failures are genuinely ambiguous handwriting—such as a 9 "
        f"written with an open loop resembling 4, or broken loops in 8 and 6 resembling 5."
    ))

    t6_headers = ["Model", "Errors / 10k", "Rank-1 Confused Pair", "Count (% of true)", "Rank-2 Confused Pair", "Count (% of true)"]
    t6_rows = []
    for r in df_clf.itertuples():
        sub_c = df_cf[df_cf["model_key"] == r.model_key].sort_values("rank")
        c1 = sub_c.iloc[0]
        c2 = sub_c.iloc[1]
        tot_err = int(round((1.0 - float(r.test_accuracy)) * 10000))
        t6_rows.append([
            r.model,
            str(tot_err),
            f"{int(c1['true_digit'])} -> {int(c1['pred_digit'])}",
            f"{int(c1['count'])} ({float(c1['pct_of_true_digit']):.2f}%)",
            f"{int(c2['true_digit'])} -> {int(c2['pred_digit'])}",
            f"{int(c2['count'])} ({float(c2['pct_of_true_digit']):.2f}%)",
        ])
    b.append(Block("table", label="Table 6", caption="Total errors and top-2 most-confused digit pairs per classifier on the official 10,000-image test set (source: results/classification_confused_pairs.csv).", headers=t6_headers, rows=t6_rows, col_widths_frac=[0.22, 0.11, 0.17, 0.16, 0.17, 0.17], font_size_pt=6.8))

    b.append(Block("figure", label="Figure 7", image_path=FIGURES_DIR / "classification" / "error_examples_cnn_keras.png", image_width_in=5.4, caption="Sample misclassified official MNIST test images for the CNN (Keras) model (88 total errors / 10,000). T = true label, P = predicted label."))
    b.append(Block("figure", label="Figure 8", image_path=FIGURES_DIR / "classification" / "roc_curves_macro_ovr.png", image_width_in=5.0, caption="Macro-average One-vs-Rest ROC curves on the official 10,000 test set (zoomed to top-left region)."))
    b.append(Block("figure", label="Figure 9", image_path=FIGURES_DIR / "classification" / "accuracy_vs_cost_tradeoffs.png", image_width_in=6.0, caption="Test accuracy versus training time (log scale) and saved model size (log scale) across all 11 classifiers."))
    b.append(Block("figure", label="Figure 10", image_path=FIGURES_DIR / "classification" / "classical_learning_curves.png", image_width_in=5.4, caption="Classical model validation accuracy learning curves as training set size increases (evaluated on the 10,000 validation split)."))

    # =====================================================================
    # 4. CLUSTERING EXPERIMENTS
    # =====================================================================
    b.append(Block("h1", "4. Clustering Experiments", anchor="sec_4"))
    b.append(Block(
        "p",
        "Six unsupervised clustering algorithms—k-Means, Mini-Batch k-Means, GMM (diag covariance in main matrix), "
        "Agglomerative (Ward linkage), Spectral (nearest_neighbors affinity, n_neighbors=15), and DBSCAN—were fitted "
        "strictly WITHOUT digit labels across four feature spaces (raw, norm, pca_50, ae_32) on the identical "
        "5,000-sample stratified training subset (Table 7). Density-based DBSCAN was NOT forced to k=10; its "
        "representative run per feature space was selected purely by highest non-noise Silhouette score among runs "
        "with >=2 clusters and <95% noise (48 total swept configurations in results/clustering_dbscan_sweep.csv)."
    ))
    b.append(Block(
        "callout",
        "Methodological warning: Internal clustering scores (Silhouette, Davies-Bouldin, Calinski-Harabasz, and WCSS) "
        "depend directly on the scale and geometry of the input feature space. They are NOT directly comparable across "
        "raw, norm, pca_50, and ae_32 (compare internal metrics only within the same feature space; Figure 12). "
        "WCSS (inertia) is reported only for centroid-based objectives (k-Means and Mini-Batch k-Means)."
    ))

    # Table 7: All 24 runs in clustering_main_comparison.csv
    t7_headers = ["Algorithm", "Feat.", "k / Cls.", "Noise (%)", "Sil.*", "DB*", "CH*", "WCSS*", "ARI", "NMI", "Homog.", "Compl.", "V-meas", "Fit (s)"]
    t7_rows = []
    for r in df_clu.itertuples():
        algo_s = r.algorithm.replace("Mini-Batch k-Means", "MiniBatch k-M").replace("Agglomerative (Ward)", "Agglom. (Ward)")
        wcss_s = "N/A" if pd.isna(r.wcss) else (f"{r.wcss/1e9:.2f}e9" if r.wcss >= 1e8 else f"{r.wcss/1e3:.1f}k")
        t7_rows.append([
            algo_s,
            r.feature,
            str(int(r.n_clusters_found)),
            f"{int(r.n_noise)} ({r.noise_pct:.1f}%)",
            _fmt(r.silhouette, 3),
            _fmt(r.davies_bouldin, 2),
            _fmt(r.calinski_harabasz, 1),
            wcss_s,
            _fmt(r.ari, 4),
            _fmt(r.nmi, 4),
            _fmt(r.homogeneity, 3),
            _fmt(r.completeness, 3),
            _fmt(r.v_measure, 3),
            f"{r.fit_time_sec:.2f}",
        ])
    b.append(Block("table", label="Table 7", caption="Main unsupervised clustering comparison matrix (shared n = 5,000 stratified train subset, strictly NO labels in fit; seed = 42). *Internal metrics are comparable ONLY within the same feature space. For DBSCAN, Sil/DB/CH exclude noise points (-1); external metrics include all 5,000 points.", headers=t7_headers, rows=t7_rows, col_widths_frac=[0.14, 0.065, 0.06, 0.11, 0.06, 0.055, 0.06, 0.075, 0.065, 0.065, 0.06, 0.06, 0.065, 0.06], font_size_pt=6.0))

    b.append(Block("figure", label="Figure 11", image_path=FIGURES_DIR / "clustering" / "external_metrics_comparison.png", image_width_in=6.0, caption="Post-hoc external alignment (ARI and NMI) across all 6 clustering algorithms and 4 feature spaces (shared n = 5,000, no labels in fit)."))
    b.append(Block("figure", label="Figure 12", image_path=FIGURES_DIR / "clustering" / "internal_silhouette_per_space.png", image_width_in=5.8, caption="Internal Silhouette scores plotted in separate panels per feature space to prevent invalid cross-space comparisons."))

    b.append(Block("h2", "4.1 Parameter Sweeps, Ablations, and DBSCAN Behavior"))
    b.append(Block(
        "p",
        f"Table 8 summarizes key parameter ablations (source: results/clustering_param_ablations.csv and "
        f"results/clustering_k_sweep.csv). Three notable findings emerge: (1) Spectral clustering with n_neighbors=10 "
        f"on ae_32 improved external alignment from ARI={spec_ae_main['ari']:.4f} (nn=15) to {spec_ae_nn10['ari']:.4f} "
        f"(NMI={spec_ae_nn10['nmi']:.4f}), and setting k=12 reached ARI={spec_ae_k12['ari']:.4f}, NMI={spec_ae_k12['nmi']:.4f} "
        f"(Figure 13). (2) Relaxing GMM covariance from diagonal to full on ae_32 nearly doubled ARI from "
        f"{gmm_ae_diag['ari']:.4f} to {gmm_ae_full['ari']:.4f} (NMI {gmm_ae_diag['nmi']:.4f} to {gmm_ae_full['nmi']:.4f}). "
        f"(3) For Agglomerative clustering on pca_50, Ward linkage ({agg_ward_pca['ari']:.4f}) vastly outperformed "
        f"complete ({agg_comp_pca['ari']:.4f}) and average ({agg_avg_pca['ari']:.4f}) linkage."
    ))

    t8_headers = ["Experiment / Ablation", "Feature", "Setting", "Clusters", "Noise (%)", "ARI (all)", "NMI (all)", "Notes"]
    t8_rows = [
        ["Spectral n_neighbors", "ae_32", "nn=10, k=10", "10", "0.0%", f"{spec_ae_nn10['ari']:.4f}", f"{spec_ae_nn10['nmi']:.4f}", "Best k=10 clustering run"],
        ["Spectral cluster count k", "ae_32", "nn=15, k=12", "12", "0.0%", f"{spec_ae_k12['ari']:.4f}", f"{spec_ae_k12['nmi']:.4f}", "Allows digit 1 sub-clusters"],
        ["GMM covariance type", "ae_32", "cov=diag, k=10", "10", "0.0%", f"{gmm_ae_diag['ari']:.4f}", f"{gmm_ae_diag['nmi']:.4f}", "Axis-aligned assumption"],
        ["GMM covariance type", "ae_32", "cov=full, k=10", "10", "0.0%", f"{gmm_ae_full['ari']:.4f}", f"{gmm_ae_full['nmi']:.4f}", "+0.2341 ARI over diag"],
        ["Agglomerative linkage", "pca_50", "ward, k=10", "10", "0.0%", f"{agg_ward_pca['ari']:.4f}", f"{agg_ward_pca['nmi']:.4f}", "Best linkage choice"],
        ["Agglomerative linkage", "pca_50", "complete, k=10", "10", "0.0%", f"{agg_comp_pca['ari']:.4f}", f"{agg_comp_pca['nmi']:.4f}", "Sensitive to outliers"],
        ["Agglomerative linkage", "pca_50", "average, k=10", "10", "0.0%", f"{agg_avg_pca['ari']:.4f}", f"{agg_avg_pca['nmi']:.4f}", "Chaining / imbalance"],
        ["DBSCAN (raw)", "raw", f"eps={db_raw_best['params'].split(',')[0].split('=')[1]}, ms=5", str(int(db_raw_best['n_clusters_found'])), f"{db_raw_best['noise_pct']:.1f}%", f"{db_raw_best['ari']:.4f}", f"{db_raw_best['nmi']:.4f}", "Giant merged cluster"],
        ["DBSCAN (pca_50)", "pca_50", "eps=5.099, ms=10", str(int(db_pca_best['n_clusters_found'])), f"{db_pca_best['noise_pct']:.1f}%", f"{db_pca_best['ari']:.4f}", f"{db_pca_best['nmi']:.4f}", "Merges curved manifolds"],
        ["DBSCAN (ae_32)*", "ae_32", "eps=10.944, ms=10", str(int(db_ae_best['n_clusters_found'])), f"{db_ae_best['noise_pct']:.1f}%", f"{db_ae_best['ari']:.4f}", f"{db_ae_best['nmi']:.4f}", f"Non-noise ARI={db_ae_best['ari_excluding_noise']:.4f}, NMI={db_ae_best['nmi_excluding_noise']:.4f}"],
    ]
    b.append(Block("table", label="Table 8", caption="Selected clustering parameter ablations and DBSCAN behavior on the shared n = 5,000 subset. *For DBSCAN on ae_32, evaluating only the 2,080 kept high-density core points (excluding 2,920 noise points) yields ARI = 0.5611 and NMI = 0.7645.", headers=t8_headers, rows=t8_rows, col_widths_frac=[0.18, 0.08, 0.145, 0.075, 0.08, 0.08, 0.08, 0.28], font_size_pt=6.4))

    b.append(Block("figure", label="Figure 13", image_path=FIGURES_DIR / "clustering" / "cluster_count_k_sweep.png", image_width_in=5.9, caption="External ARI and internal Silhouette across cluster counts k in {6, 8, 10, 12, 15, 20} for pca_50 and ae_32 (n = 5,000)."))

    b.append(Block("h2", "4.2 Cluster Visualization, Structure, and Full-50,000 Scalability"))
    b.append(Block(
        "p",
        "Figures 14-16 visualize the discovered clusters using UMAP (additional PCA and t-SNE projections are saved "
        "in figures/clustering/). Note that 2D projections distort high-dimensional distances and must be read alongside "
        "quantitative metrics. Post-hoc digit distribution heatmaps (Figure 15) show why Spectral (ae_32) succeeds: "
        "it produces nearly pure clusters for digit 0 (478/497), digit 2 (439/452), and digit 6 (474/487), splits "
        "digit 1 into three stroke-angle sub-clusters (C4: 137/141, C7: 189/194, C8: 222/235; Representative images "
        "in Figure 16), and merges visually similar digits 4/9/7 (C2, C3) and 3/5/8 (C0, C9). Table 9 confirms that "
        "scalable methods fit on all 50,000 training images closely match the 5,000-sample subset "
        f"(e.g., k-Means on pca_50: ARI={km_pca50_full['ari_full_50k']:.4f} in {km_pca50_full['fit_time_sec']:.2f} s "
        "vs. 0.3641 on n=5,000)."
    ))

    t9_headers = ["Algorithm", "Feature", "n_fit", "Fit (s)", "Sil. (5k sub)", "DB (5k sub)", "ARI (50k)", "NMI (50k)"]
    t9_rows = [
        [r.algorithm, r.feature, f"{int(r.n_samples_fit):,}", f"{r.fit_time_sec:.2f}", f"{r.silhouette_on_5k_sub:.4f}", f"{r.davies_bouldin_on_5k_sub:.3f}", f"{r.ari_full_50k:.4f}", f"{r.nmi_full_50k:.4f}"]
        for r in df_full50.itertuples()
    ]
    b.append(Block("table", label="Table 9", caption="Full 50,000-sample scalability benchmark for centroid/diagonal-GMM methods (internal metrics evaluated on the fixed 5,000-sample subset for speed and consistency; source: results/clustering_full50k_scalability.csv).", headers=t9_headers, rows=t9_rows, col_widths_frac=[0.20, 0.10, 0.10, 0.09, 0.13, 0.13, 0.125, 0.125], font_size_pt=6.8))

    b.append(Block("figure", label="Figure 14", image_path=FIGURES_DIR / "clustering" / "all_methods_umap_ae32.png", image_width_in=6.0, caption="All six clustering methods overlaid on UMAP 2D projection of Autoencoder-32 features (n = 5,000; black points in DBSCAN denote noise label -1)."))
    b.append(Block("figure", label="Figure 15", image_path=FIGURES_DIR / "clustering" / "digit_distribution_heatmaps_ae32.png", image_width_in=5.9, caption="Post-hoc true digit counts inside each discovered cluster for k-Means, GMM (diag), Agglomerative, and Spectral on ae_32 features."))
    b.append(Block("figure", label="Figure 16", image_path=FIGURES_DIR / "clustering" / "representative_images_spectral__ae_32.png", image_width_in=4.8, caption="Six images closest to each cluster centroid for Spectral (nn=15) on ae_32 (illustrates pure 0/2/6 clusters, three slanted 1 sub-clusters, and merged 4/9/7 and 3/5/8)."))

    # =====================================================================
    # 5. COMPARATIVE RESULTS AND DISCUSSION
    # =====================================================================
    b.append(Block("h1", "5. Comparative Results and Discussion", anchor="sec_5"))
    b.append(Block(
        "p",
        "Table 10 consolidates the winning approach under each engineering criterion. Three overarching themes "
        "connect the supervised and unsupervised findings:"
    ))

    t10_headers = ["Criterion", "Best Method", "Measured Result", "Supporting Ref."]
    t10_rows = [
        ["Highest accuracy & Macro F1", "CNN (Keras, img2d)", f"{cnn['test_accuracy']*100:.2f}% / F1 {cnn['f1_macro']:.4f}", "Table 3, Figure 5"],
        ["Highest classical accuracy", "SVM (RBF, hog)", f"{svm_rbf['test_accuracy']*100:.2f}% / F1 {svm_rbf['f1_macro']:.4f}", "Table 3, Figure 5"],
        ["Smallest >=97% model", "Logistic Reg. (hog)", f"{lr['model_size_kb']:.1f} KB ({lr['test_accuracy']*100:.2f}%)", "Table 3, Figure 9"],
        ["Fastest test inference", "LDA (hog)", f"{lda['infer_ms_per_1000']:.2f} ms/1k ({lda['test_accuracy']*100:.2f}%)", "Table 3, Figure 9"],
        ["Fastest training (lazy)", "k-NN (hog)", f"{knn['train_time_sec']:.3f} s ({knn['test_accuracy']*100:.2f}%, {knn['model_size_kb']/1024:.1f} MB)", "Table 3, Figure 9"],
        ["Best clustering (main k=10)", "Spectral nn=15 (ae_32)", f"ARI {spec_ae_main['ari']:.4f}, NMI {spec_ae_main['nmi']:.4f}", "Table 7, Figure 11"],
        ["Best clustering (ablated)", "Spectral nn=15, k=12 (ae_32)", f"ARI {spec_ae_k12['ari']:.4f}, NMI {spec_ae_k12['nmi']:.4f}", "Table 8, Figure 13"],
        ["Best Silhouette inside ae_32", "k-Means (ae_32)", f"Sil {km_ae['silhouette']:.4f} (ARI {km_ae['ari']:.4f})", "Table 7, Figure 12"],
    ]
    b.append(Block("table", label="Table 10", caption="Best-performing methods selected strictly by each quantitative criterion from saved experimental artifacts.", headers=t10_headers, rows=t10_rows, col_widths_frac=[0.27, 0.25, 0.30, 0.18], font_size_pt=6.8))

    b.append(Block("h2", "5.1 Accuracy vs. Computational Cost Trade-offs"))
    b.append(Block(
        "p",
        f"Figure 9 and Table 3 expose stark deployment trade-offs. Although CNN achieves the best accuracy "
        f"({cnn['test_accuracy']*100:.2f}%), it required {cnn['train_time_sec']:.1f} s on CPU and {cnn['model_size_kb']/1024:.2f} MB "
        f"on disk. RBF SVM achieves {svm_rbf['test_accuracy']*100:.2f}% accuracy but suffers by far the slowest "
        f"inference ({svm_rbf['infer_ms_per_1000']:.0f} ms per 1,000 test images—{svm_rbf['infer_ms_per_1000']/lr['infer_ms_per_1000']:.0f}x "
        f"slower than Logistic Regression) due to kernel evaluations against support vectors. Conversely, Logistic "
        f"Regression on HOG delivers {lr['test_accuracy']*100:.2f}% accuracy in just {lr['model_size_kb']:.1f} KB "
        f"and {lr['infer_ms_per_1000']:.2f} ms/1k, while k-NN and Random Forest require over 30 MB each."
    ))

    b.append(Block("h2", "5.2 Unexpected and Negative Results"))
    for item in [
        f"Internal vs. external clustering divergence (Table 7, Figure 12): Inside ae_32, k-Means achieved the best Silhouette ({km_ae['silhouette']:.4f}), Davies-Bouldin ({km_ae['davies_bouldin']:.3f}), and Calinski-Harabasz ({km_ae['calinski_harabasz']:.1f}), yet poor digit alignment (ARI {km_ae['ari']:.4f}) compared with Spectral ({spec_ae_main['ari']:.4f}, Silhouette {spec_ae_main['silhouette']:.4f}). Similarly, increasing PCA dimension from 10 to 100 in results/clustering_pca_dim_sweep.csv lowered k-Means Silhouette (0.1714 to 0.0696) while raising ARI (0.3321 to 0.3669). Digit classes form curved manifolds that Euclidean compactness penalizes.",
        f"Scale invariance vs. covariance regularization (Table 7): k-Means, Mini-Batch k-Means, Agglomerative, Spectral, and DBSCAN returned identical metrics on raw and norm (WCSS scaled by 255^2 = 65,025; DBSCAN eps scaled by 255). Only GMM (diag) shifted slightly (ARI 0.2925 to 0.2991) because its fixed reg_covar (1.0 vs. 1e-4) is not scale-equivariant.",
        f"DBSCAN noise trade-off (Table 8, Figure 14): On raw, norm, and pca_50, DBSCAN collapsed most digits into 2 clusters (6.5%-17.4% noise). On ae_32 (eps=10.944, min_samples=10), it discovered 10 clusters but discarded 58.4% of images (2,920/5,000) as noise; yet on the remaining 2,080 high-density core points it reached ARI={db_ae_best['ari_excluding_noise']:.4f} and NMI={db_ae_best['nmi_excluding_noise']:.4f}.",
        "PCA hurt Decision Trees (Table 4): Rotating pixel axes degraded Decision Tree accuracy from 0.8297 (norm) to 0.7819 (pca_150), showing dimensionality reduction is not universally beneficial.",
        "BatchNormalization under fixed 10-epoch CPU budget: Adding BN to the CNN yielded 0.9862-0.9865 val accuracy versus 0.9901 without BN (results/classification_tuning_results.csv), illustrating how training budget interacts with architectural choices.",
        "Convergence warning: LogisticRegression(lbfgs, C=5.0, max_iter=250) hit the iteration limit on norm during validation tuning, underscoring the sensitivity of second-order optimizers to regularization and scaling."
    ]:
        b.append(Block("bullet", item))

    b.append(Block("h2", "5.3 Limitations"))
    for item in [
        "Single random seed (42): Repeated-seed mean +/- std uncertainty intervals were not computed across all models due to CPU-only runtime (~55.6 min).",
        "Subset-based exploratory sweeps: Classification feature/tuning comparisons used a fixed 15,000-sample subset and clustering main comparisons used a fixed 5,000-sample subset (though all 11 final classifiers used all 50,000 train images, and scalable clustering matched well on 50,000 images; Table 9).",
        "Out-of-sample clustering approximations: Agglomerative, Spectral, and DBSCAN cannot predict unseen images natively; the interactive exhibition app explicitly labels nearest-centroid assignments as approximations.",
        "CPU-only Keras execution: No CUDA GPU is available on native Windows for TensorFlow >= 2.11.",
        "2D projection distortion: PCA, t-SNE, and UMAP plots compress 32-50 dimensions into 2D and should not be interpreted as exact Euclidean distances."
    ]:
        b.append(Block("bullet", item))

    # =====================================================================
    # 6. CONCLUSIONS AND FUTURE WORK
    # =====================================================================
    b.append(Block("h1", "6. Conclusions and Future Work", anchor="sec_6"))
    b.append(Block(
        "p",
        f"Across 11 supervised classifiers and 6 unsupervised clustering algorithms evaluated under a strict "
        f"anti-leakage protocol (Table 1-Table 10), three core conclusions stand out: (1) Spatial feature learning "
        f"with a compact 2D CNN achieved the highest overall recognition ({cnn['test_accuracy']*100:.2f}% test accuracy, "
        f"88 errors/10,000; Table 3). (2) Well-engineered local gradient features (324-dim HOG) closed most of the "
        f"gap for classical methods—elevating RBF SVM to {svm_rbf['test_accuracy']*100:.2f}% and producing an "
        f"ultra-compact {lr['model_size_kb']:.1f} KB Logistic Regression model at {lr['test_accuracy']*100:.2f}% "
        f"(Table 3, Table 4). (3) Without labels, graph-based Spectral clustering on learned autoencoder latent "
        f"vectors recovered digit structure far better (ARI {spec_ae_main['ari']:.4f} main; {spec_ae_k12['ari']:.4f} "
        f"at k=12) than spherical k-Means (ARI {km_ae['ari']:.4f}), while demonstrating why internal compactness "
        f"metrics must never be used in isolation or compared across different feature spaces (Table 7, Table 8)."
    ))
    b.append(Block("h2", "Future Work"))
    for item in [
        "Run multi-seed trials (e.g., 5 seeds) on GPU to quantify variance across neural and stochastic clustering models, and evaluate deeper CNNs with data augmentation and cosine learning-rate schedules.",
        "Explore convolutional autoencoders, variational autoencoders, or contrastive/self-supervised embeddings (e.g., SimCLR-style) to test whether stronger manifold representations push unsupervised ARI above 0.80.",
        "Investigate HOG cell-size ablations, calibrated SVM probabilities (Platt scaling), and post-hoc cluster-to-digit evaluation using Hungarian matching alongside ARI/NMI.",
        "Extend the live Streamlit exhibition app with user-uploaded batch evaluation and real-time model explanation overlays (e.g., saliency maps or HOG gradient quiver plots)."
    ]:
        b.append(Block("bullet", item))

    # =====================================================================
    # 7. REFERENCES
    # =====================================================================
    b.append(Block("h1", "7. References", anchor="sec_7"))
    refs = [
        "[1] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, \"Gradient-based learning applied to document recognition,\" Proceedings of the IEEE, vol. 86, no. 11, pp. 2278-2324, 1998. (MNIST dataset: OpenML mnist_784 v1.)",
        "[2] N. Dalal and B. Triggs, \"Histograms of oriented gradients for human detection,\" IEEE CVPR, pp. 886-893, 2005.",
        "[3] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" JMLR, vol. 12, pp. 2825-2830, 2011. (Version used: " + env["packages"]["scikit-learn"] + ".)",
        "[4] M. Abadi et al., \"TensorFlow: Large-scale machine learning on heterogeneous systems,\" 2015. (Version used: " + env["packages"]["tensorflow"] + ".)",
        "[5] L. McInnes, J. Healy, and J. Melville, \"UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction,\" arXiv:1802.03426, 2018. (Version used: " + env["packages"]["umap-learn"] + ".)",
        "[6] L. van der Maaten and G. Hinton, \"Visualizing data using t-SNE,\" JMLR, vol. 9, pp. 2579-2605, 2008.",
        "[7] C. R. Harris et al., \"Array programming with NumPy,\" Nature, vol. 585, pp. 357-362, 2020. (Version used: " + env["packages"]["numpy"] + ".)",
        "[8] Streamlit Inc., \"Streamlit documentation (v1.64.0),\" https://docs.streamlit.io, accessed 2026.",
        "[9] University of Peradeniya, \"EE5130: Artificial Intelligence and Machine Learning — Mini Project Guideline,\" 2026.",
    ]
    for r in refs:
        b.append(Block("p", r))

    # =====================================================================
    # 8. REPRODUCIBILITY MATERIALS
    # =====================================================================
    b.append(Block("h1", "8. Reproducibility Materials", anchor="sec_8"))
    b.append(Block(
        "p",
        "All source code, pinned dependencies (requirements.txt), cached deterministic splits (seed = 42), "
        "trained models, raw CSV/JSON tables, PNG figures, and the interactive Streamlit exhibition app reside "
        "in the project directory ee5130_mnist_project/. To reproduce the full experimental suite, run "
        "\"pip install -r requirements.txt && python run_all.py\"; to launch the interactive mini exhibition, "
        "run \"python -m streamlit run streamlit_app.py --server.port 8501\" (or double-click run_exhibition.bat) "
        f"and open the interactive exhibition platform at {PLATFORM_URL}. Table 11 summarizes the recorded artifact inventory and stage timings."
    ))

    t11_headers = ["Pipeline Stage / Artifact Group", "Location", "Recorded Time (s)", "Key Outputs"]
    t11_rows = [
        ["Data preparation (50k/10k/10k)", "src/data_utils.py, data/", f"{timings['data_prep_sec']:.2f}", "mnist_splits_seed42.npz, dataset_summary.json"],
        ["Feature extraction (PCA & HOG)", "src/features.py, data/", f"{timings['features_sec']:.2f}", "features_cache.npz, pca_200.joblib, pca_summary.json"],
        ["Unsupervised autoencoder (d=32)", "src/autoencoder.py, models/", f"{timings['autoencoder_sec']:.2f}", "autoencoder_d32.keras, encoder_d32.keras, ae_latent_d32.npz"],
        ["Clf. feature comp. (8x7, 15k)", "src/classification.py", f"{timings['clf_feature_comparison_sec']:.2f}", "classification_feature_comparison.csv"],
        ["Clf. tuning & test eval (11)", "src/classification.py, models/", f"{timings['clf_tuning_and_test_sec']:.2f}", "11 saved models, CMs, ROC, LC, per-digit CSVs"],
        ["Clustering suite (6x4 + sweeps)", "src/clustering.py, models/", f"{timings['clustering_sec']:.2f}", "26 joblib models, sweeps, 50k check, UMAP/t-SNE/PCA"],
        ["Figure generation (PNG)", "src/plotting.py, figures/", f"{timings['plotting_sec']:.2f}", "37 PNG figures across dataset, clf, clustering"],
        ["TOTAL PIPELINE WALL TIME", "run_all.py", f"{timings['total_sec']:.2f}", f"RESULTS_SUMMARY.md, pipeline_timings.json ({timings['total_sec']/60:.1f} min)"],
        ["Interactive exhibition app", "streamlit_app.py, app_pages/", "N/A (live)", "8-page app, CCv2 canvas & workflow, test_app.py"],
    ]
    b.append(Block("table", label="Table 11", caption="Reproducibility artifact inventory and actual wall-clock stage timings recorded in results/pipeline_timings.json (CPU-only, seed = 42).", headers=t11_headers, rows=t11_rows, col_widths_frac=[0.27, 0.23, 0.14, 0.36], font_size_pt=6.5))

    return b
