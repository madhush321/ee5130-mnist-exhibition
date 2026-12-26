"""Supervised classification experiments for EE5130 MNIST Mini Project.

Strict anti-leakage protocol:
  - Feature extraction / PCA fitted on the 50,000 train split only.
  - Feature comparisons and hyperparameter tuning evaluated strictly on the 10,000 val split.
  - Official 10,000 test split is evaluated ONCE per final selected model.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from .config import (
    CLF_LC_SUBSET_SIZES,
    CLF_MODELS_DIR,
    CLF_SLOW_LC_SUBSET_SIZES,
    DATA_DIR,
    RESULTS_DIR,
    SEED,
    save_json,
    set_global_seeds,
)
from .data_utils import MNISTData
from .features import FeatureStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _get_scores(model: Any, X: np.ndarray, is_keras: bool = False) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return (y_pred, y_score_ovr_probs, score_source)."""
    if is_keras:
        probs = model.predict(X, batch_size=512, verbose=0).astype(np.float64)
        return np.argmax(probs, axis=1), probs, "predict_proba"

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X).astype(np.float64)
        return np.argmax(probs, axis=1), probs, "predict_proba"

    if hasattr(model, "decision_function"):
        dec = model.decision_function(X).astype(np.float64)
        if dec.ndim == 2 and dec.shape[1] == 10:
            probs = softmax(dec, axis=1)
            return model.predict(X), probs, "softmax(decision_function)"

    y_pred = model.predict(X)
    return y_pred, label_binarize(y_pred, classes=list(range(10))).astype(np.float64), "hard_pred_fallback"


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, Any]:
    y_true_bin = label_binarize(y_true, classes=list(range(10)))
    # Ensure numerical stability (no NaNs/Infs)
    score_safe = np.nan_to_num(y_score, nan=0.0, posinf=1.0, neginf=0.0)
    try:
        auc_macro = float(roc_auc_score(y_true_bin, score_safe, average="macro", multi_class="ovr"))
        auc_weighted = float(roc_auc_score(y_true_bin, score_safe, average="weighted", multi_class="ovr"))
    except Exception:
        auc_macro = float("nan")
        auc_weighted = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_micro": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "recall_micro": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "roc_auc_ovr_macro": auc_macro,
        "roc_auc_ovr_weighted": auc_weighted,
    }


def _file_size_bytes(path: Path) -> int:
    return int(os.path.getsize(path)) if path.exists() else 0


def _most_confused_pairs(cm: np.ndarray, top_k: int = 10) -> List[Dict[str, Any]]:
    rows = []
    for t in range(10):
        row_total = int(cm[t].sum())
        for p in range(10):
            if t == p:
                continue
            cnt = int(cm[t, p])
            if cnt > 0:
                rows.append(
                    {
                        "true_digit": t,
                        "pred_digit": p,
                        "count": cnt,
                        "pct_of_true_digit": round(100.0 * cnt / max(row_total, 1), 3),
                    }
                )
    rows.sort(key=lambda r: r["count"], reverse=True)
    return rows[:top_k]


# ---------------------------------------------------------------------------
# Keras model builders
# ---------------------------------------------------------------------------
def build_mlp(
    input_dim: int,
    hidden_units: Tuple[int, ...] = (512, 256),
    dropout: float = 0.25,
    learning_rate: float = 1e-3,
):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential(name="mnist_mlp")
    model.add(layers.Input(shape=(input_dim,)))
    for u in hidden_units:
        model.add(layers.Dense(u, activation="relu"))
        if dropout > 0:
            model.add(layers.Dropout(dropout))
    model.add(layers.Dense(10, activation="softmax"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_cnn(
    filters: Tuple[int, int] = (32, 64),
    dense_units: int = 128,
    dropout: float = 0.3,
    learning_rate: float = 1e-3,
    use_batchnorm: bool = True,
):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential(name="mnist_cnn")
    model.add(layers.Input(shape=(28, 28, 1)))
    model.add(layers.Conv2D(filters[0], kernel_size=(3, 3), padding="same", activation="relu"))
    if use_batchnorm:
        model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(layers.Conv2D(filters[1], kernel_size=(3, 3), padding="same", activation="relu"))
    if use_batchnorm:
        model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D(pool_size=(2, 2)))

    model.add(layers.Flatten())
    model.add(layers.Dense(dense_units, activation="relu"))
    if dropout > 0:
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(10, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Phase 1: Apples-to-apples feature representation comparison (shared 15k train -> 10k val)
# ---------------------------------------------------------------------------
def run_feature_comparison(data: MNISTData, features: FeatureStore) -> pd.DataFrame:
    out_csv = RESULTS_DIR / "classification_feature_comparison.csv"
    sub = data.clf_feat_sub_idx
    y_sub = data.y_train[sub]
    y_val = data.y_val

    feat_names = ["raw", "norm", "pca_30", "pca_50", "pca_100", "pca_150", "hog"]

    # Fixed sensible baselines for apples-to-apples feature comparison
    model_specs: List[Tuple[str, Callable[[], Any]]] = [
        ("Logistic Regression", lambda: LogisticRegression(C=1.0, max_iter=150, solver="lbfgs", random_state=SEED)),
        ("k-NN (k=3)", lambda: KNeighborsClassifier(n_neighbors=3, n_jobs=-1)),
        ("SVM (Linear)", lambda: LinearSVC(C=0.5, max_iter=2000, dual="auto", random_state=SEED)),
        ("Decision Tree", lambda: DecisionTreeClassifier(max_depth=20, random_state=SEED)),
        ("Random Forest", lambda: RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=SEED)),
        ("Naive Bayes", lambda: GaussianNB(var_smoothing=1e-2)),
        ("LDA", lambda: LinearDiscriminantAnalysis(solver="svd")),
        ("Gradient Boosting (HGB)", lambda: HistGradientBoostingClassifier(max_iter=80, max_depth=8, learning_rate=0.1, random_state=SEED)),
    ]

    rows: List[Dict[str, Any]] = []
    for feat in feat_names:
        X_tr = features.train[feat][sub]
        X_va = features.val[feat]
        dim = int(X_tr.shape[1])
        print(f"  [FeatComp] Feature={feat} (dim={dim}, n_train={len(y_sub)})")
        for mname, builder in model_specs:
            # Skip raw/norm for HGB? No, keep it in; HGB handles 784 fine in ~10-20s, or catch failures cleanly
            try:
                model = builder()
                t0 = time.perf_counter()
                model.fit(X_tr, y_sub)
                fit_s = time.perf_counter() - t0

                t1 = time.perf_counter()
                y_pred = model.predict(X_va)
                pred_s = time.perf_counter() - t1

                acc = float(accuracy_score(y_val, y_pred))
                f1m = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
                f1w = float(f1_score(y_val, y_pred, average="weighted", zero_division=0))
                row = {
                    "model": mname,
                    "feature": feat,
                    "feature_dim": dim,
                    "n_train_fit": int(len(y_sub)),
                    "n_val_eval": int(len(y_val)),
                    "val_accuracy": acc,
                    "val_f1_macro": f1m,
                    "val_f1_weighted": f1w,
                    "train_time_sec": round(fit_s, 3),
                    "val_infer_time_sec": round(pred_s, 3),
                    "status": "ok",
                    "error": "",
                }
                print(f"    - {mname:24s} | val_acc={acc:.4f} | f1_m={f1m:.4f} | fit={fit_s:.2f}s")
            except Exception as e:
                print(f"    - {mname:24s} | FAILED: {e}")
                row = {
                    "model": mname,
                    "feature": feat,
                    "feature_dim": dim,
                    "n_train_fit": int(len(y_sub)),
                    "n_val_eval": int(len(y_val)),
                    "val_accuracy": float("nan"),
                    "val_f1_macro": float("nan"),
                    "val_f1_weighted": float("nan"),
                    "train_time_sec": float("nan"),
                    "val_infer_time_sec": float("nan"),
                    "status": "failed",
                    "error": str(e),
                }
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


# ---------------------------------------------------------------------------
# Phase 2: Validation hyperparameter tuning for ALL 11 classifiers
# ---------------------------------------------------------------------------
def _eval_val_trial(
    model_name: str,
    feature: str,
    params_str: str,
    model_builder: Callable[[], Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model = model_builder()
    model.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    y_pred = model.predict(X_va)
    acc = float(accuracy_score(y_va, y_pred))
    f1m = float(f1_score(y_va, y_pred, average="macro", zero_division=0))
    print(f"    [{model_name}] {feature} | {params_str} -> val_acc={acc:.4f}, f1_m={f1m:.4f} ({fit_s:.2f}s)")
    return {
        "model": model_name,
        "feature": feature,
        "params": params_str,
        "n_train_fit": int(len(y_tr)),
        "val_accuracy": acc,
        "val_f1_macro": f1m,
        "train_time_sec": round(fit_s, 3),
    }


def run_validation_tuning_and_final_eval(
    data: MNISTData,
    features: FeatureStore,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    set_global_seeds(SEED)

    sub = data.clf_tune_sub_idx
    y_sub = data.y_train[sub]
    y_train_full = data.y_train
    y_val = data.y_val
    y_test = data.y_test

    tuning_rows: List[Dict[str, Any]] = []
    # Keep track of best classical configs: key -> (model_name, feature, builder_fn, params_dict, full_fit_ok)
    best_classical: Dict[str, Dict[str, Any]] = {}

    def _select_best(key: str, model_name: str, trials: List[Tuple[Dict[str, Any], Callable[[], Any], Dict[str, Any], str, bool]]):
        # trials: list of (row, builder_fn, params_dict, feature, use_full_train_for_final)
        for row, *_ in trials:
            tuning_rows.append(row)
        best_tuple = max(trials, key=lambda t: t[0]["val_accuracy"])
        best_classical[key] = {
            "model_name": model_name,
            "feature": best_tuple[3],
            "builder": best_tuple[1],
            "params": best_tuple[2],
            "use_full_train": best_tuple[4],
            "best_val_acc": best_tuple[0]["val_accuracy"],
        }
        print(f"  => BEST {model_name}: feature={best_tuple[3]}, params={best_tuple[2]}, val_acc={best_tuple[0]['val_accuracy']:.4f}")

    # 1) Logistic Regression (tune on shared 15k subset across norm, pca_100, hog & C)
    print("\n--- Tuning: Logistic Regression ---")
    trials = []
    for feat in ["norm", "pca_100", "hog"]:
        for C in [0.1, 1.0, 5.0]:
            p = {"C": C, "max_iter": 250, "solver": "lbfgs", "random_state": SEED}
            b = lambda pp=p: LogisticRegression(**pp)
            r = _eval_val_trial("Logistic Regression", feat, f"C={C}", b, features.train[feat][sub], y_sub, features.val[feat], y_val)
            trials.append((r, b, p, feat, True))
    _select_best("logistic_regression", "Logistic Regression", trials)

    # 2) k-NN (tune k, weights, feature on shared 15k subset)
    print("\n--- Tuning: k-NN ---")
    trials = []
    for feat in ["norm", "pca_50", "hog"]:
        for k in [1, 3, 5, 7, 9]:
            for w in ["uniform", "distance"]:
                p = {"n_neighbors": k, "weights": w, "n_jobs": -1}
                b = lambda pp=p: KNeighborsClassifier(**pp)
                r = _eval_val_trial("k-NN", feat, f"k={k}, weights={w}", b, features.train[feat][sub], y_sub, features.val[feat], y_val)
                trials.append((r, b, p, feat, True))
    _select_best("knn", "k-NN", trials)

    # 3) SVM (Linear)
    print("\n--- Tuning: SVM (Linear) ---")
    trials = []
    for feat in ["norm", "pca_100", "hog"]:
        for C in [0.05, 0.2, 1.0]:
            p = {"C": C, "max_iter": 2500, "dual": "auto", "random_state": SEED}
            b = lambda pp=p: LinearSVC(**pp)
            r = _eval_val_trial("SVM (Linear)", feat, f"C={C}", b, features.train[feat][sub], y_sub, features.val[feat], y_val)
            trials.append((r, b, p, feat, True))
    _select_best("svm_linear", "SVM (Linear)", trials)

    # 4) SVM (RBF) - tuned on shared 15k subset; final fit on full 50k (for compact pca/hog)
    print("\n--- Tuning: SVM (RBF) ---")
    trials = []
    for feat in ["pca_50", "hog"]:
        for C in [1.0, 5.0, 10.0]:
            for gamma in ["scale", 0.05]:
                p = {"kernel": "rbf", "C": C, "gamma": gamma, "decision_function_shape": "ovr", "random_state": SEED}
                b = lambda pp=p: SVC(**pp)
                r = _eval_val_trial("SVM (RBF)", feat, f"C={C}, gamma={gamma}", b, features.train[feat][sub], y_sub, features.val[feat], y_val)
                # Full 50k RBF SVM on pca_50/hog runs reasonably fast on CPU (~15-60s)
                trials.append((r, b, p, feat, True))
    # Also test norm (15k subset) to compare raw pixel space fairly
    for C, gamma in [(5.0, "scale")]:
        p = {"kernel": "rbf", "C": C, "gamma": gamma, "decision_function_shape": "ovr", "random_state": SEED}
        b = lambda pp=p: SVC(**pp)
        r = _eval_val_trial("SVM (RBF)", "norm", f"C={C}, gamma={gamma}", b, features.train["norm"][sub], y_sub, features.val["norm"], y_val)
        trials.append((r, b, p, "norm", False))  # keep 15k if norm wins to avoid extreme runtime
    _select_best("svm_rbf", "SVM (RBF)", trials)

    # 5) Decision Tree
    print("\n--- Tuning: Decision Tree ---")
    trials = []
    for feat in ["norm", "pca_50", "hog"]:
        for md in [12, 20, None]:
            for msl in [1, 5]:
                p = {"max_depth": md, "min_samples_leaf": msl, "random_state": SEED}
                b = lambda pp=p: DecisionTreeClassifier(**pp)
                r = _eval_val_trial("Decision Tree", feat, f"max_depth={md}, min_leaf={msl}", b, features.train[feat][sub], y_sub, features.val[feat], y_val)
                trials.append((r, b, p, feat, True))
    _select_best("decision_tree", "Decision Tree", trials)

    # 6) Random Forest
    print("\n--- Tuning: Random Forest ---")
    trials = []
    for feat in ["norm", "hog"]:
        for ne in [100, 200]:
            for md in [20, None]:
                p = {"n_estimators": ne, "max_depth": md, "n_jobs": -1, "random_state": SEED}
                b = lambda pp=p: RandomForestClassifier(**pp)
                r = _eval_val_trial("Random Forest", feat, f"n_est={ne}, max_depth={md}", b, features.train[feat][sub], y_sub, features.val[feat], y_val)
                trials.append((r, b, p, feat, True))
    _select_best("random_forest", "Random Forest", trials)

    # 7) Gradient Boosting (HistGradientBoostingClassifier)
    print("\n--- Tuning: Gradient Boosting (HGB) ---")
    trials = []
    for feat in ["pca_50", "hog"]:
        for mi in [100, 200]:
            for lr in [0.05, 0.1]:
                p = {"max_iter": mi, "learning_rate": lr, "max_depth": 8, "random_state": SEED}
                b = lambda pp=p: HistGradientBoostingClassifier(**pp)
                r = _eval_val_trial("Gradient Boosting (HGB)", feat, f"max_iter={mi}, lr={lr}", b, features.train[feat][sub], y_sub, features.val[feat], y_val)
                trials.append((r, b, p, feat, True))
    _select_best("gradient_boosting", "Gradient Boosting (HGB)", trials)

    # 8) Naive Bayes (GaussianNB)
    print("\n--- Tuning: Naive Bayes ---")
    trials = []
    for feat in ["norm", "pca_50", "pca_100", "hog"]:
        for vs in [1e-9, 1e-6, 1e-4, 1e-2, 1e-1]:
            p = {"var_smoothing": vs}
            b = lambda pp=p: GaussianNB(**pp)
            r = _eval_val_trial("Naive Bayes", feat, f"var_smoothing={vs}", b, features.train[feat][sub], y_sub, features.val[feat], y_val)
            trials.append((r, b, p, feat, True))
    _select_best("naive_bayes", "Naive Bayes", trials)

    # 9) LDA
    print("\n--- Tuning: LDA ---")
    trials = []
    for feat in ["norm", "pca_50", "pca_100", "hog"]:
        p_svd = {"solver": "svd"}
        b_svd = lambda pp=p_svd: LinearDiscriminantAnalysis(**pp)
        r = _eval_val_trial("LDA", feat, "solver=svd", b_svd, features.train[feat][sub], y_sub, features.val[feat], y_val)
        trials.append((r, b_svd, p_svd, feat, True))
        for sh in ["auto", 0.1]:
            p_lsqr = {"solver": "lsqr", "shrinkage": sh}
            b_lsqr = lambda pp=p_lsqr: LinearDiscriminantAnalysis(**pp)
            r = _eval_val_trial("LDA", feat, f"solver=lsqr, shrinkage={sh}", b_lsqr, features.train[feat][sub], y_sub, features.val[feat], y_val)
            trials.append((r, b_lsqr, p_lsqr, feat, True))
    _select_best("lda", "LDA", trials)

    # -----------------------------------------------------------------------
    # Tune Neural Networks (MLP & CNN) using validation split + EarlyStopping
    # -----------------------------------------------------------------------
    import tensorflow as tf

    print("\n--- Tuning: MLP (Keras) ---")
    mlp_configs = [
        {"feature": "norm", "hidden_units": (256, 128), "dropout": 0.2, "lr": 1e-3, "epochs": 20, "batch_size": 128},
        {"feature": "norm", "hidden_units": (512, 256), "dropout": 0.25, "lr": 1e-3, "epochs": 20, "batch_size": 128},
        {"feature": "norm", "hidden_units": (512, 256, 128), "dropout": 0.3, "lr": 1e-3, "epochs": 20, "batch_size": 128},
        {"feature": "hog", "hidden_units": (256, 128), "dropout": 0.25, "lr": 1e-3, "epochs": 20, "batch_size": 128},
    ]
    best_mlp_info: Optional[Dict[str, Any]] = None
    best_mlp_model = None
    best_mlp_hist = None
    for cfg in mlp_configs:
        set_global_seeds(SEED)
        feat = cfg["feature"]
        X_tr_m = features.train[feat]
        X_va_m = features.val[feat]
        m = build_mlp(X_tr_m.shape[1], cfg["hidden_units"], cfg["dropout"], cfg["lr"])
        cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
        t0 = time.perf_counter()
        hist = m.fit(X_tr_m, y_train_full, validation_data=(X_va_m, y_val), epochs=cfg["epochs"], batch_size=cfg["batch_size"], callbacks=cbs, verbose=0)
        fit_s = time.perf_counter() - t0
        y_pred_va = np.argmax(m.predict(X_va_m, batch_size=512, verbose=0), axis=1)
        va_acc = float(accuracy_score(y_val, y_pred_va))
        va_f1 = float(f1_score(y_val, y_pred_va, average="macro"))
        pstr = f"units={cfg['hidden_units']}, dropout={cfg['dropout']}, lr={cfg['lr']}, ep={len(hist.history['loss'])}"
        print(f"    [MLP] {feat} | {pstr} -> val_acc={va_acc:.4f}, f1_m={va_f1:.4f} ({fit_s:.2f}s)")
        tuning_rows.append(
            {
                "model": "MLP (Keras)",
                "feature": feat,
                "params": pstr,
                "n_train_fit": int(len(y_train_full)),
                "val_accuracy": va_acc,
                "val_f1_macro": va_f1,
                "train_time_sec": round(fit_s, 3),
            }
        )
        if best_mlp_info is None or va_acc > best_mlp_info["best_val_acc"]:
            best_mlp_info = {"cfg": cfg, "best_val_acc": va_acc, "train_time_sec": fit_s, "params_str": pstr}
            best_mlp_model = m
            best_mlp_hist = hist.history

    assert best_mlp_info is not None and best_mlp_model is not None and best_mlp_hist is not None
    print(f"  => BEST MLP: {best_mlp_info['cfg']['feature']} | {best_mlp_info['params_str']} -> val_acc={best_mlp_info['best_val_acc']:.4f}")
    mlp_hist_df = pd.DataFrame(best_mlp_hist)
    mlp_hist_df.insert(0, "epoch", np.arange(1, len(mlp_hist_df) + 1))
    mlp_hist_df.to_csv(RESULTS_DIR / "mlp_learning_curve.csv", index=False)

    print("\n--- Tuning: CNN (Keras, 2D images) ---")
    cnn_configs = [
        {"filters": (32, 64), "dense_units": 128, "dropout": 0.3, "lr": 1e-3, "use_bn": False, "epochs": 10, "batch_size": 128},
        {"filters": (32, 64), "dense_units": 128, "dropout": 0.35, "lr": 1e-3, "use_bn": True, "epochs": 10, "batch_size": 128},
        {"filters": (32, 64), "dense_units": 256, "dropout": 0.4, "lr": 5e-4, "use_bn": True, "epochs": 10, "batch_size": 128},
    ]
    X_tr_img = features.train["img2d"]
    X_va_img = features.val["img2d"]
    best_cnn_info: Optional[Dict[str, Any]] = None
    best_cnn_model = None
    best_cnn_hist = None
    for cfg in cnn_configs:
        set_global_seeds(SEED)
        m = build_cnn(cfg["filters"], cfg["dense_units"], cfg["dropout"], cfg["lr"], cfg["use_bn"])
        cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
        t0 = time.perf_counter()
        hist = m.fit(X_tr_img, y_train_full, validation_data=(X_va_img, y_val), epochs=cfg["epochs"], batch_size=cfg["batch_size"], callbacks=cbs, verbose=0)
        fit_s = time.perf_counter() - t0
        y_pred_va = np.argmax(m.predict(X_va_img, batch_size=512, verbose=0), axis=1)
        va_acc = float(accuracy_score(y_val, y_pred_va))
        va_f1 = float(f1_score(y_val, y_pred_va, average="macro"))
        pstr = f"filters={cfg['filters']}, dense={cfg['dense_units']}, bn={cfg['use_bn']}, drop={cfg['dropout']}, lr={cfg['lr']}, ep={len(hist.history['loss'])}"
        print(f"    [CNN] img2d | {pstr} -> val_acc={va_acc:.4f}, f1_m={va_f1:.4f} ({fit_s:.2f}s)")
        tuning_rows.append(
            {
                "model": "CNN (Keras)",
                "feature": "img2d",
                "params": pstr,
                "n_train_fit": int(len(y_train_full)),
                "val_accuracy": va_acc,
                "val_f1_macro": va_f1,
                "train_time_sec": round(fit_s, 3),
            }
        )
        if best_cnn_info is None or va_acc > best_cnn_info["best_val_acc"]:
            best_cnn_info = {"cfg": cfg, "best_val_acc": va_acc, "train_time_sec": fit_s, "params_str": pstr}
            best_cnn_model = m
            best_cnn_hist = hist.history

    assert best_cnn_info is not None and best_cnn_model is not None and best_cnn_hist is not None
    print(f"  => BEST CNN: img2d | {best_cnn_info['params_str']} -> val_acc={best_cnn_info['best_val_acc']:.4f}")
    cnn_hist_df = pd.DataFrame(best_cnn_hist)
    cnn_hist_df.insert(0, "epoch", np.arange(1, len(cnn_hist_df) + 1))
    cnn_hist_df.to_csv(RESULTS_DIR / "cnn_learning_curve.csv", index=False)

    tuning_df = pd.DataFrame(tuning_rows)
    tuning_df.to_csv(RESULTS_DIR / "classification_tuning_results.csv", index=False)

    # -----------------------------------------------------------------------
    # Phase 3: Refit final classical models (full 50k train where feasible)
    # and evaluate ALL 11 final models ONCE on the held-out 10,000 test set
    # -----------------------------------------------------------------------
    print("\n=== FINAL TEST SET EVALUATION (HELD-OUT 10,000 IMAGES) ===")
    cm_dir = RESULTS_DIR / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)

    test_rows: List[Dict[str, Any]] = []
    per_digit_rows: List[Dict[str, Any]] = []
    confused_rows: List[Dict[str, Any]] = []
    roc_data: Dict[str, Any] = {}
    error_examples: Dict[str, np.ndarray] = {}
    lc_rows: List[Dict[str, Any]] = []

    def _record_final(
        key: str,
        display_name: str,
        feature: str,
        params_str: str,
        n_train_fit: int,
        val_acc: float,
        fit_s: float,
        model: Any,
        model_path: Path,
        is_keras: bool,
        X_te: np.ndarray,
    ):
        t_inf = time.perf_counter()
        y_pred, y_score, score_src = _get_scores(model, X_te, is_keras=is_keras)
        infer_s = time.perf_counter() - t_inf

        metrics = _compute_metrics(y_test, y_pred, y_score)
        cm = confusion_matrix(y_test, y_pred, labels=list(range(10)))
        pd.DataFrame(cm, index=[f"true_{i}" for i in range(10)], columns=[f"pred_{i}" for i in range(10)]).to_csv(
            cm_dir / f"cm_{key}.csv"
        )

        size_bytes = _file_size_bytes(model_path)
        row = {
            "model_key": key,
            "model": display_name,
            "feature": feature,
            "feature_dim": int(np.prod(X_te.shape[1:])),
            "params": params_str,
            "n_train_fit": int(n_train_fit),
            "val_accuracy": round(float(val_acc), 6),
            "test_accuracy": round(metrics["accuracy"], 6),
            "precision_macro": round(metrics["precision_macro"], 6),
            "recall_macro": round(metrics["recall_macro"], 6),
            "f1_macro": round(metrics["f1_macro"], 6),
            "precision_weighted": round(metrics["precision_weighted"], 6),
            "recall_weighted": round(metrics["recall_weighted"], 6),
            "f1_weighted": round(metrics["f1_weighted"], 6),
            "precision_micro": round(metrics["precision_micro"], 6),
            "recall_micro": round(metrics["recall_micro"], 6),
            "f1_micro": round(metrics["f1_micro"], 6),
            "roc_auc_ovr_macro": round(metrics["roc_auc_ovr_macro"], 6),
            "roc_auc_ovr_weighted": round(metrics["roc_auc_ovr_weighted"], 6),
            "roc_score_source": score_src,
            "train_time_sec": round(fit_s, 3),
            "test_infer_time_sec": round(infer_s, 3),
            "infer_ms_per_1000": round(1000.0 * infer_s / (len(y_test) / 1000.0), 3),
            "model_size_bytes": size_bytes,
            "model_size_kb": round(size_bytes / 1024.0, 2),
            "model_size_mb": round(size_bytes / (1024.0**2), 4),
            "model_file": str(model_path.relative_to(CLF_MODELS_DIR.parent.parent)),
        }
        test_rows.append(row)
        print(
            f"  [TEST] {display_name:24s} ({feature:7s}, n={n_train_fit:5d}) | "
            f"acc={metrics['accuracy']:.4f} | f1_m={metrics['f1_macro']:.4f} | "
            f"AUC={metrics['roc_auc_ovr_macro']:.4f} | fit={fit_s:.2f}s | size={size_bytes/1024:.1f}KB"
        )

        # Per-digit metrics
        prec, rec, f1, sup = precision_recall_fscore_support(y_test, y_pred, labels=list(range(10)), zero_division=0)
        for d in range(10):
            per_digit_rows.append(
                {
                    "model_key": key,
                    "model": display_name,
                    "digit": d,
                    "precision": round(float(prec[d]), 6),
                    "recall": round(float(rec[d]), 6),
                    "f1": round(float(f1[d]), 6),
                    "support": int(sup[d]),
                }
            )

        # Most-confused digit pairs
        for rank, pair in enumerate(_most_confused_pairs(cm, top_k=10), start=1):
            confused_rows.append({"model_key": key, "model": display_name, "rank": rank, **pair})

        # Store misclassified test predictions for plotting example images
        mis_idx = np.where(y_pred != y_test)[0]
        error_examples[f"{key}_idx"] = mis_idx.astype(np.int64)
        error_examples[f"{key}_pred"] = y_pred[mis_idx].astype(np.int64)
        error_examples[f"{key}_true"] = y_test[mis_idx].astype(np.int64)

        # Store macro-averaged OvR ROC curve (interpolated onto fixed FPR grid)
        fpr_grid = np.linspace(0.0, 1.0, 201)
        y_true_bin = label_binarize(y_test, classes=list(range(10)))
        mean_tpr = np.zeros_like(fpr_grid)
        per_class_curves = {}
        score_safe = np.nan_to_num(y_score, nan=0.0, posinf=1.0, neginf=0.0)
        for c in range(10):
            fpr_c, tpr_c, _ = roc_curve(y_true_bin[:, c], score_safe[:, c])
            mean_tpr += np.interp(fpr_grid, fpr_c, tpr_c)
            per_class_curves[str(c)] = {
                "auc": float(roc_auc_score(y_true_bin[:, c], score_safe[:, c])),
            }
        mean_tpr /= 10.0
        mean_tpr[0] = 0.0
        roc_data[key] = {
            "model": display_name,
            "fpr_grid": fpr_grid.tolist(),
            "mean_tpr": mean_tpr.tolist(),
            "macro_auc": float(metrics["roc_auc_ovr_macro"]),
            "per_class_auc": per_class_curves,
        }

    # Classical models
    for key, info in best_classical.items():
        feat = info["feature"]
        use_full = info["use_full_train"]
        if use_full:
            X_tr_f = features.train[feat]
            y_tr_f = y_train_full
        else:
            X_tr_f = features.train[feat][sub]
            y_tr_f = y_sub
        X_va_f = features.val[feat]
        X_te_f = features.test[feat]

        model = info["builder"]()
        t0 = time.perf_counter()
        model.fit(X_tr_f, y_tr_f)
        fit_s = time.perf_counter() - t0
        val_acc_final = float(accuracy_score(y_val, model.predict(X_va_f)))

        mpath = CLF_MODELS_DIR / f"{key}.joblib"
        joblib.dump(model, mpath, compress=3)

        _record_final(
            key=key,
            display_name=info["model_name"],
            feature=feat,
            params_str=str(info["params"]),
            n_train_fit=len(y_tr_f),
            val_acc=val_acc_final,
            fit_s=fit_s,
            model=model,
            model_path=mpath,
            is_keras=False,
            X_te=X_te_f,
        )

        # Learning curve across training sizes (evaluated on val split, strictly NOT test!)
        sizes = CLF_LC_SUBSET_SIZES if use_full and key != "svm_rbf" else CLF_SLOW_LC_SUBSET_SIZES
        # Deterministic stratified nested indices using random permutation per class
        rng = np.random.RandomState(SEED)
        perm = rng.permutation(len(y_tr_f))
        for n in sizes:
            if n > len(y_tr_f):
                continue
            idx_n = perm[:n]
            m_lc = info["builder"]()
            t_lc = time.perf_counter()
            m_lc.fit(X_tr_f[idx_n], y_tr_f[idx_n])
            lc_fit = time.perf_counter() - t_lc
            # Cap train eval at 10k for speed
            eval_idx = idx_n[: min(len(idx_n), 10000)]
            tr_acc_lc = float(accuracy_score(y_tr_f[eval_idx], m_lc.predict(X_tr_f[eval_idx])))
            va_acc_lc = float(accuracy_score(y_val, m_lc.predict(X_va_f)))
            lc_rows.append(
                {
                    "model_key": key,
                    "model": info["model_name"],
                    "feature": feat,
                    "train_size": int(n),
                    "train_accuracy": round(tr_acc_lc, 6),
                    "val_accuracy": round(va_acc_lc, 6),
                    "fit_time_sec": round(lc_fit, 3),
                }
            )

    # Save & evaluate MLP
    mlp_feat = best_mlp_info["cfg"]["feature"]
    mlp_path = CLF_MODELS_DIR / "mlp_keras.keras"
    best_mlp_model.save(mlp_path)
    _record_final(
        key="mlp_keras",
        display_name="MLP (Keras)",
        feature=mlp_feat,
        params_str=best_mlp_info["params_str"],
        n_train_fit=len(y_train_full),
        val_acc=best_mlp_info["best_val_acc"],
        fit_s=best_mlp_info["train_time_sec"],
        model=best_mlp_model,
        model_path=mlp_path,
        is_keras=True,
        X_te=features.test[mlp_feat],
    )

    # Save & evaluate CNN
    cnn_path = CLF_MODELS_DIR / "cnn_keras.keras"
    best_cnn_model.save(cnn_path)
    _record_final(
        key="cnn_keras",
        display_name="CNN (Keras)",
        feature="img2d",
        params_str=best_cnn_info["params_str"],
        n_train_fit=len(y_train_full),
        val_acc=best_cnn_info["best_val_acc"],
        fit_s=best_cnn_info["train_time_sec"],
        model=best_cnn_model,
        model_path=cnn_path,
        is_keras=True,
        X_te=features.test["img2d"],
    )

    test_df = pd.DataFrame(test_rows).sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    per_digit_df = pd.DataFrame(per_digit_rows)
    confused_df = pd.DataFrame(confused_rows)
    lc_df = pd.DataFrame(lc_rows)

    test_df.to_csv(RESULTS_DIR / "classification_test_results.csv", index=False)
    per_digit_df.to_csv(RESULTS_DIR / "classification_per_digit_metrics.csv", index=False)
    confused_df.to_csv(RESULTS_DIR / "classification_confused_pairs.csv", index=False)
    lc_df.to_csv(RESULTS_DIR / "classification_learning_curves.csv", index=False)
    save_json(roc_data, RESULTS_DIR / "classification_roc_curves.json")
    np.savez_compressed(DATA_DIR / "classification_error_examples.npz", **error_examples)

    # Save an extra raw-pixel vs normalized-pixel comparison summary JSON for easy reference
    save_json(
        {
            "best_classical_configs": {
                k: {
                    "model_name": v["model_name"],
                    "feature": v["feature"],
                    "params": {pk: str(pv) for pk, pv in v["params"].items()},
                    "use_full_train": v["use_full_train"],
                    "val_accuracy_on_tune_subset": v["best_val_acc"],
                }
                for k, v in best_classical.items()
            },
            "best_mlp": {k: v for k, v in best_mlp_info.items() if k != "cfg"} | {"cfg": {ck: str(cv) for ck, cv in best_mlp_info["cfg"].items()}},
            "best_cnn": {k: v for k, v in best_cnn_info.items() if k != "cfg"} | {"cfg": {ck: str(cv) for ck, cv in best_cnn_info["cfg"].items()}},
        },
        RESULTS_DIR / "classification_best_configs.json",
    )

    return tuning_df, test_df, per_digit_df, confused_df
