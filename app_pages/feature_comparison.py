"""Page 4: Feature comparison — raw, norm, PCA, HOG, AE, and 2D images side by side."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from app_utils.loaders import FIGURES_DIR, load_csv, load_json

df_fc = load_csv("results/classification_feature_comparison.csv")
df_clu = load_csv("results/clustering_main_comparison.csv")
df_pca_sw = load_csv("results/clustering_pca_dim_sweep.csv")
pca_meta = load_json("results/pca_summary.json")
ae_meta = load_json("results/autoencoder_summary.json")

st.markdown(
    "Side-by-side comparison of every preprocessing and feature representation used in this project for "
    "**classification accuracy**, **unsupervised clustering quality**, and **computational cost**."
)

# Summary specification table
st.subheader("Representation overview", icon=":material/layers:")
overview_rows = [
    {"Feature": "raw", "Dim": "784", "Fit on train only": "Stateless", "Used in": "Classification & clustering", "Notes": "Original [0, 255] uint8 cast to float32"},
    {"Feature": "norm", "Dim": "784", "Fit on train only": "Stateless (÷255)", "Used in": "Classification & clustering", "Notes": "Scaled [0, 1]; fixes optimization conditioning"},
    {"Feature": "pca_30", "Dim": "30", "Fit on train only": "Yes (50k train)", "Used in": "Classification", "Notes": f"{pca_meta['pca_cumulative_explained_variance']['pca_30']*100:.2f}% cumulative variance"},
    {"Feature": "pca_50", "Dim": "50", "Fit on train only": "Yes (50k train)", "Used in": "Classification & clustering", "Notes": f"{pca_meta['pca_cumulative_explained_variance']['pca_50']*100:.2f}% cumulative variance"},
    {"Feature": "pca_100", "Dim": "100", "Fit on train only": "Yes (50k train)", "Used in": "Classification & PCA sweep", "Notes": f"{pca_meta['pca_cumulative_explained_variance']['pca_100']*100:.2f}% cumulative variance"},
    {"Feature": "pca_150", "Dim": "150", "Fit on train only": "Yes (50k train)", "Used in": "Classification", "Notes": f"{pca_meta['pca_cumulative_explained_variance']['pca_150']*100:.2f}% cumulative variance"},
    {"Feature": "hog", "Dim": str(pca_meta["hog_config"]["feature_dim"]), "Fit on train only": "Stateless descriptor", "Used in": "Classification (winner!)", "Notes": f"cell={pca_meta['hog_config']['cell_size']}, block={pca_meta['hog_config']['block_size']}, bins={pca_meta['hog_config']['orientations']}, L2-Hys"},
    {"Feature": "ae_32", "Dim": str(ae_meta["latent_dim"]), "Fit on train only": "Yes (50k, NO labels)", "Used in": "Clustering", "Notes": f"Dense AE, {ae_meta['epochs_run']} epochs, test MSE={ae_meta['test_mse']:.6f}"},
    {"Feature": "img2d", "Dim": "28×28×1", "Fit on train only": "Stateless (÷255)", "Used in": "CNN (Keras)", "Notes": "Preserves 2D spatial neighborhood structure"},
]
st.dataframe(pd.DataFrame(overview_rows), hide_index=True, width="stretch")

tabs = st.tabs(["Classification accuracy & cost", "Raw vs normalized speedup", "Clustering quality by space", "PCA & Autoencoder details"])

with tabs[0]:
    st.caption("Evidence: shared **15,000 stratified train subset → 10,000 val split** (`results/classification_feature_comparison.csv`).")
    piv_acc = df_fc.pivot(index="model", columns="feature", values="val_accuracy")[["raw", "norm", "pca_30", "pca_50", "pca_100", "pca_150", "hog"]]
    piv_time = df_fc.pivot(index="model", columns="feature", values="train_time_sec")[["raw", "norm", "pca_30", "pca_50", "pca_100", "pca_150", "hog"]]

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Validation accuracy by feature**")
        st.dataframe(piv_acc.style.format("{:.4f}"), width="stretch")
    with c2:
        st.markdown("**Training time (seconds) by feature**")
        st.dataframe(piv_time.style.format("{:.2f}"), width="stretch")

    st.image(str(FIGURES_DIR / "classification" / "feature_comparison_heatmap.png"), caption="Classification validation accuracy across 8 classical models × 7 features (shared 15,000 train subset).", width="stretch")

    # Interactive bar comparison
    sel_models = st.pills("Highlight models in chart", options=df_fc["model"].unique().tolist(), default=["Logistic Regression", "SVM (Linear)", "k-NN (k=3)", "Naive Bayes", "LDA", "Gradient Boosting (HGB)"], selection_mode="multi", key="fc_models")
    if sel_models:
        sub_fc = df_fc[df_fc["model"].isin(sel_models)].copy()
        feat_order = ["raw", "norm", "pca_30", "pca_50", "pca_100", "pca_150", "hog"]
        ch = (
            alt.Chart(sub_fc)
            .mark_line(point=True)
            .encode(
                x=alt.X("feature:N", sort=feat_order, title="Feature representation"),
                y=alt.Y("val_accuracy:Q", title="Validation accuracy", scale=alt.Scale(zero=False)),
                color="model:N",
                tooltip=["model", "feature", "feature_dim", alt.Tooltip("val_accuracy:Q", format=".4f"), alt.Tooltip("train_time_sec:Q", format=".2f")],
            )
            .properties(height=320)
        )
        st.altair_chart(ch, width="stretch")

with tabs[1]:
    rn = df_fc[df_fc["feature"].isin(["raw", "norm"])].pivot(index="model", columns="feature", values=["val_accuracy", "train_time_sec"])
    rn_rows = []
    for m in rn.index:
        ra, na = float(rn.loc[m, ("val_accuracy", "raw")]), float(rn.loc[m, ("val_accuracy", "norm")])
        rt, nt = float(rn.loc[m, ("train_time_sec", "raw")]), float(rn.loc[m, ("train_time_sec", "norm")])
        rn_rows.append(
            {
                "Model": m,
                "Raw val acc": round(ra, 4),
                "Norm val acc": round(na, 4),
                "Acc delta": round(na - ra, 4),
                "Raw fit (s)": round(rt, 2),
                "Norm fit (s)": round(nt, 2),
                "Speedup (×)": round(rt / max(nt, 1e-6), 2),
            }
        )
    st.dataframe(pd.DataFrame(rn_rows), hide_index=True, width="stretch")
    st.caption(
        "Dividing pixel values by `255` leaves tree-based and distance-based models unchanged, "
        "but dramatically improves conditioning and speed for linear/gradient-optimized models "
        "(**Linear SVM: ~57× faster, +3.12% val acc**; **Logistic Regression: ~9.6× faster, +2.50% val acc**)."
    )

with tabs[2]:
    st.warning(
        "Internal clustering metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz, WCSS) depend on the scale "
        "and geometry of each feature space and are **NOT directly comparable across `raw`, `norm`, `pca_50`, and `ae_32`**. "
        "Compare **external metrics (ARI, NMI, V-measure)** across feature spaces, and compare internal metrics only **within** the same space.",
        icon=":material/warning:",
    )
    st.caption("Evidence: shared **n = 5,000 stratified subset**, strictly NO labels during fitting (`results/clustering_main_comparison.csv`).")
    piv_ari = df_clu.pivot(index="algorithm", columns="feature", values="ari")[["raw", "norm", "pca_50", "ae_32"]]
    piv_nmi = df_clu.pivot(index="algorithm", columns="feature", values="nmi")[["raw", "norm", "pca_50", "ae_32"]]
    piv_time_c = df_clu.pivot(index="algorithm", columns="feature", values="fit_time_sec")[["raw", "norm", "pca_50", "ae_32"]]
    cc1, cc2 = st.columns(2)
    with cc1:
        st.markdown("**Post-hoc ARI by feature space**")
        st.dataframe(piv_ari.style.format("{:.4f}"), width="stretch")
    with cc2:
        st.markdown("**Post-hoc NMI by feature space**")
        st.dataframe(piv_nmi.style.format("{:.4f}"), width="stretch")
    st.markdown("**Clustering fit time (seconds) by feature space**")
    st.dataframe(piv_time_c.style.format("{:.2f}"), width="stretch")
    st.image(str(FIGURES_DIR / "clustering" / "external_metrics_comparison.png"), caption="Post-hoc external alignment (ARI & NMI) across 6 algorithms × 4 feature spaces.", width="stretch")

with tabs[3]:
    c1, c2 = st.columns(2)
    with c1:
        st.image(str(FIGURES_DIR / "pca_explained_variance.png"), caption="PCA cumulative explained variance (fitted on 50,000 train only).", width="stretch")
        st.markdown("**PCA dimension sweep — k-Means (k=10, n=5,000)**")
        st.dataframe(df_pca_sw[["pca_dim", "silhouette", "davies_bouldin", "ari", "nmi", "fit_time_sec"]], hide_index=True, width="stretch")
        st.caption("Notice Silhouette drops as PCA dim grows (0.1714 → 0.0696) while ARI rises (0.3321 → 0.3669) — direct proof that internal scores cannot be compared across dimensions.")
    with c2:
        st.image(str(FIGURES_DIR / "autoencoder_loss_curve.png"), caption=f"Unsupervised autoencoder loss curve ({ae_meta['architecture']}).", width="stretch")
        st.image(str(FIGURES_DIR / "autoencoder_reconstructions.png"), caption=f"Validation reconstructions (test MSE = {ae_meta['test_mse']:.6f}, labels used = {ae_meta['labels_used']}).", width="stretch")
