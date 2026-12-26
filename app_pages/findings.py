"""Page 7: Findings — best model per criterion, correct/incorrect/ambiguous gallery, limitations & conclusions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from app_utils.loaders import (
    load_all_classifiers,
    load_csv,
    load_error_examples,
    load_features_cache,
    load_json,
    load_mnist_splits_cache,
)

df_clf = load_csv("results/classification_test_results.csv")
df_fc = load_csv("results/classification_feature_comparison.csv")
df_clu = load_csv("results/clustering_main_comparison.csv")
df_abl = load_csv("results/clustering_param_ablations.csv")
env = load_json("results/environment.json")
timings = load_json("results/pipeline_timings.json")

st.markdown(
    "Evidence-based summary of the **best models under different criteria**, real **correct / incorrect / ambiguous** "
    "official test examples, **limitations**, and **conclusions**."
)

# 1. Best model per criterion (computed dynamically from saved CSVs)
st.subheader("Best model per criterion", icon=":material/emoji_events:")
best_acc = df_clf.sort_values("test_accuracy", ascending=False).iloc[0]
best_f1 = df_clf.sort_values("f1_macro", ascending=False).iloc[0]
best_auc = df_clf.sort_values("roc_auc_ovr_macro", ascending=False).iloc[0]
best_cls = df_clf[~df_clf["model"].str.contains("Keras")].sort_values("test_accuracy", ascending=False).iloc[0]
smallest_97 = df_clf[df_clf["test_accuracy"] >= 0.97].sort_values("model_size_kb").iloc[0]
fastest_inf = df_clf.sort_values("infer_ms_per_1000").iloc[0]
fastest_fit = df_clf.sort_values("train_time_sec").iloc[0]
best_clu_main = df_clu.sort_values("ari", ascending=False).iloc[0]
best_clu_abl = df_abl.sort_values("ari", ascending=False).iloc[0]
best_sil_ae = df_clu[df_clu["feature"] == "ae_32"].sort_values("silhouette", ascending=False).iloc[0]

criteria_df = pd.DataFrame(
    [
        {"Criterion": "Highest test accuracy (overall)", "Winner": f"{best_acc['model']} ({best_acc['feature']})", "Measured value": f"{best_acc['test_accuracy']*100:.2f}%", "Evidence": "Official 10,000 test split"},
        {"Criterion": "Highest Macro F1", "Winner": f"{best_f1['model']} ({best_f1['feature']})", "Measured value": f"{best_f1['f1_macro']:.4f}", "Evidence": "Official 10,000 test split"},
        {"Criterion": "Highest Macro OvR ROC-AUC", "Winner": f"{best_auc['model']} ({best_auc['feature']})", "Measured value": f"{best_auc['roc_auc_ovr_macro']:.4f}", "Evidence": "Official 10,000 test split"},
        {"Criterion": "Highest classical accuracy", "Winner": f"{best_cls['model']} ({best_cls['feature']})", "Measured value": f"{best_cls['test_accuracy']*100:.2f}%", "Evidence": "Official 10,000 test split"},
        {"Criterion": "Smallest ≥97% accuracy model", "Winner": f"{smallest_97['model']} ({smallest_97['feature']})", "Measured value": f"{smallest_97['model_size_kb']:.1f} KB ({smallest_97['test_accuracy']*100:.2f}%)", "Evidence": "Saved file size on disk"},
        {"Criterion": "Fastest test inference", "Winner": f"{fastest_inf['model']} ({fastest_inf['feature']})", "Measured value": f"{fastest_inf['infer_ms_per_1000']:.2f} ms / 1k", "Evidence": "10,000 test images"},
        {"Criterion": "Fastest training (lazy learner)", "Winner": f"{fastest_fit['model']} ({fastest_fit['feature']})", "Measured value": f"{fastest_fit['train_time_sec']:.3f} s", "Evidence": "50,000 train fit time"},
        {"Criterion": "Best clustering ARI (main matrix)", "Winner": f"{best_clu_main['algorithm']} ({best_clu_main['feature']})", "Measured value": f"ARI={best_clu_main['ari']:.4f}, NMI={best_clu_main['nmi']:.4f}", "Evidence": "Shared n=5,000, no labels in fit"},
        {"Criterion": "Best clustering ARI (ablation)", "Winner": f"Spectral nn=10 ({best_clu_abl['feature']})", "Measured value": f"ARI={best_clu_abl['ari']:.4f}, NMI={best_clu_abl['nmi']:.4f}", "Evidence": "clustering_param_ablations.csv"},
        {"Criterion": "Best Silhouette inside ae_32", "Winner": f"{best_sil_ae['algorithm']} (ae_32)", "Measured value": f"Sil={best_sil_ae['silhouette']:.4f} (ARI={best_sil_ae['ari']:.4f})", "Evidence": "Internal metric, ae_32 only"},
    ]
)
st.dataframe(criteria_df, hide_index=True, width="stretch")

# 2. Correct, incorrect & ambiguous examples from saved CNN / SVM RBF / MLP on official test set
st.subheader("Correct, incorrect, and ambiguous test examples", icon=":material/collections:")
st.caption("Pulled directly from the saved official 10,000-image test set using the saved **CNN (Keras)**, **SVM (RBF)**, and **MLP (Keras)** models.")

splits = load_mnist_splits_cache()
ed = load_error_examples()
X_test, y_test = splits["X_test_raw"], splits["y_test"]

cnn_err_idx = ed["cnn_keras_idx"]
cnn_err_pred = ed["cnn_keras_pred"]
cnn_err_true = ed["cnn_keras_true"]
cnn_err_set = set(int(i) for i in cnn_err_idx)
svm_err_set = set(int(i) for i in ed["svm_rbf_idx"])
mlp_err_set = set(int(i) for i in ed["mlp_keras_idx"])

# Disagreement = ambiguous cases where at least one of top-3 models disagrees with another
union_err = sorted(cnn_err_set | svm_err_set | mlp_err_set)
ambig_idx = [i for i in union_err if not (i in cnn_err_set and i in svm_err_set and i in mlp_err_set)]

# Correct by all 3 top models (one per digit)
all_correct_by_digit = []
for d in range(10):
    cands = np.where(y_test == d)[0]
    for ci in cands:
        if int(ci) not in union_err:
            all_correct_by_digit.append(int(ci))
            break

ex_tabs = st.tabs([
    f"Correct by top 3 (10 examples)",
    f"Incorrect — CNN ({len(cnn_err_idx)} total)",
    f"Ambiguous — top-3 disagree ({len(ambig_idx)} total)",
])

with ex_tabs[0]:
    cols = st.columns(10)
    for j, ti in enumerate(all_correct_by_digit):
        with cols[j]:
            st.image(X_test[ti].reshape(28, 28).astype(np.uint8), caption=f"#{ti} y={int(y_test[ti])}", width="stretch")

with ex_tabs[1]:
    show_n = min(20, len(cnn_err_idx))
    for rs in range(0, show_n, 10):
        cols = st.columns(10)
        for j in range(10):
            p = rs + j
            if p >= show_n:
                break
            ti = int(cnn_err_idx[p])
            with cols[j]:
                st.image(X_test[ti].reshape(28, 28).astype(np.uint8), caption=f"T:{int(cnn_err_true[p])} P:{int(cnn_err_pred[p])}", width="stretch")

with ex_tabs[2]:
    show_a = min(20, len(ambig_idx))
    st.caption("Images where **CNN**, **SVM (RBF)**, and **MLP** do **not** all make the same mistake/prediction.")
    # Map error predictions for quick caption lookup
    svm_p_map = {int(i): int(p) for i, p in zip(ed["svm_rbf_idx"], ed["svm_rbf_pred"])}
    mlp_p_map = {int(i): int(p) for i, p in zip(ed["mlp_keras_idx"], ed["mlp_keras_pred"])}
    cnn_p_map = {int(i): int(p) for i, p in zip(cnn_err_idx, cnn_err_pred)}
    for rs in range(0, show_a, 10):
        cols = st.columns(10)
        for j in range(10):
            p = rs + j
            if p >= show_a:
                break
            ti = int(ambig_idx[p])
            t = int(y_test[ti])
            c_p = cnn_p_map.get(ti, t)
            s_p = svm_p_map.get(ti, t)
            m_p = mlp_p_map.get(ti, t)
            with cols[j]:
                st.image(X_test[ti].reshape(28, 28).astype(np.uint8), caption=f"T:{t} C:{c_p} S:{s_p} M:{m_p}", width="stretch")
    st.caption("Caption key: `T` = true label, `C` = CNN, `S` = SVM (RBF), `M` = MLP.")

# 3. Conclusions & Limitations
c_conc, c_lim = st.columns(2)
with c_conc:
    with st.container(border=True):
        st.subheader("Main conclusions", icon=":material/check_circle:")
        st.markdown(
            "- **Spatial structure wins overall**: the 2D **CNN** achieved **99.12%** test accuracy (only 88/10,000 errors).\n"
            "- **Feature engineering dramatically boosts classical models**: the 324-dim **HOG** descriptor beat raw, normalized, and PCA features for every classical model **and** MLP (`0.9821` vs `0.9801` val).\n"
            "- **Simple scaling matters**: normalizing `[0, 255] → [0, 1]` made Linear SVM **~57× faster** (`272.80 s → 4.81 s`) and lifted val accuracy by `+3.12%`.\n"
            "- **Strong lightweight deployment option**: **Logistic Regression on HOG** achieved **97.59%** accuracy in just **12.5 KB** and **1.46 ms/1k**.\n"
            "- **Graph clustering outperforms spherical clustering on digits**: **Spectral clustering on `ae_32`** reached **ARI=0.5411 / NMI=0.6871** (`0.5637 / 0.7012` at `nn=10`), far ahead of k-Means (`0.2837`), despite k-Means having higher Silhouette (`0.0987`).\n"
            "- **Internal scores require care**: Silhouette, DB, and CH are not directly comparable across feature spaces or dimensions."
        )
with c_lim:
    with st.container(border=True):
        st.subheader("Limitations & honest caveats", icon=":material/warning:")
        st.markdown(
            "- **Single random seed (`42`)**: repeated-seed mean ± std intervals were not run across all models due to CPU runtime (~55.6 min total).\n"
            "- **Documented subsets**: clustering main matrix (`n=5,000`) and classification feature/tuning sweeps (`n=15,000`) used fixed stratified subsets; all 11 final classifiers were fitted on the full `50,000` train split.\n"
            "- **Nearest-centroid approximations**: Agglomerative, Spectral, and DBSCAN cannot predict unseen points natively; Page 6 explicitly labels those assignments as approximations.\n"
            "- **DBSCAN in high dimensions**: density-based clustering yielded either 2 merged clusters (`raw`/`norm`/`pca_50`) or 10 clusters with **58.4% noise** (`ae_32`).\n"
            "- **Convergence warning**: `LogisticRegression(lbfgs, C=5.0, max_iter=250)` hit the iteration limit on `norm` during tuning.\n"
            "- **2D projection distortion**: PCA, t-SNE, and UMAP plots distort high-dimensional distances."
        )

# 4. Reproducibility evidence
with st.expander("Recorded environment & pipeline timings", icon=":material/settings:"):
    e1, e2 = st.columns(2)
    with e1:
        st.json(env)
    with e2:
        st.json(timings)
