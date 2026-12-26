"""Page 5: Clustering explorer — choose method, features, settings; inspect projections, sizes, distributions & rep. images."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_utils.inference import get_subset_feature_matrix
from app_utils.loaders import (
    FIGURES_DIR,
    load_clustering_visual_bundle,
    load_csv,
    load_json,
    load_mnist_splits_cache,
)

df_main = load_csv("results/clustering_main_comparison.csv")
df_dbscan = load_csv("results/clustering_dbscan_sweep.csv")
df_ksweep = load_csv("results/clustering_k_sweep.csv")
df_bic = load_csv("results/clustering_gmm_bic_aic.csv")
df_abl = load_csv("results/clustering_param_ablations.csv")
df_full50k = load_csv("results/clustering_full50k_scalability.csv")
df_dist = load_csv("results/clustering_digit_distributions.csv")
proto_notes = load_json("results/clustering_protocol_notes.json")

st.markdown(
    "Explore the saved unsupervised clustering runs (**no digit labels used during fitting**). "
    "External metrics (`ARI`, `NMI`, homogeneity, completeness, V-measure) and digit distributions "
    "were evaluated strictly **after** clustering finished."
)
st.warning(proto_notes["internal_metric_comparability_warning"], icon=":material/warning:")

# Selectors
ALGO_TO_PREFIX = {
    "k-Means": "kmeans",
    "Mini-Batch k-Means": "minibatch_kmeans",
    "GMM (diag)": "gmm",
    "GMM (full)": "gmm_full",
    "Agglomerative (Ward)": "agglomerative",
    "Spectral": "spectral",
    "DBSCAN": "dbscan",
}

c1, c2, c3, c4 = st.columns([1.4, 1.1, 1.1, 1.2])
with c1:
    algo = st.selectbox("Clustering algorithm", options=list(ALGO_TO_PREFIX.keys()), index=5, key="ce_algo")
prefix = ALGO_TO_PREFIX[algo]
valid_feats = ["ae_32", "pca_50"] if algo == "GMM (full)" else ["ae_32", "pca_50", "norm", "raw"]
with c2:
    feat = st.selectbox("Feature space", options=valid_feats, index=0, key="ce_feat")
with c3:
    proj_type = st.segmented_control("2D projection", options=["UMAP", "t-SNE", "PCA"], default="UMAP", key="ce_proj") or "UMAP"
with c4:
    color_by = st.segmented_control("Color points by", options=["Cluster ID", "True digit"], default="Cluster ID", key="ce_color") or "Cluster ID"

run_key = f"{prefix}__{feat}"

# Look up metrics row
if algo == "GMM (full)":
    mrow = df_abl[(df_abl["algorithm"] == "GMM") & (df_abl["feature"] == feat) & (df_abl["param_value"] == "full")].iloc[0]
    params_txt = "k=10, cov=full, n_init=2"
else:
    mrow = df_main[(df_main["algorithm"] == algo) & (df_main["feature"] == feat)].iloc[0]
    params_txt = str(mrow["params"])

# Metrics strip
with st.container(horizontal=True):
    st.metric("Clusters found", int(mrow["n_clusters_found"]), delta=f"Noise: {int(mrow['n_noise'])} ({float(mrow['noise_pct']):.1f}%)", border=True)
    st.metric("ARI (post-hoc)", f"{float(mrow['ari']):.4f}", delta=f"NMI {float(mrow['nmi']):.4f}", border=True)
    st.metric("V-measure", f"{float(mrow['v_measure']):.4f}", delta=f"H {float(mrow['homogeneity']):.3f} · C {float(mrow['completeness']):.3f}", border=True)
    sil_v = mrow["silhouette"]
    db_v = mrow["davies_bouldin"]
    st.metric(f"Silhouette ({feat} only)", f"{float(sil_v):.4f}" if pd.notna(sil_v) else "N/A", delta=f"DB {float(db_v):.3f}" if pd.notna(db_v) else "N/A", border=True)
    st.metric("Fit time", f"{float(mrow['fit_time_sec']):.2f} s", delta=params_txt, border=True)

wcss_str = f"{float(mrow['wcss']):,.1f}" if pd.notna(mrow.get("wcss")) else "N/A (not centroid-based)"
st.caption(
    f"Settings: `{params_txt}` · Subset: shared **n = 5,000** stratified train subset (`SEED=42`) · "
    f"WCSS: `{wcss_str}` · Calinski-Harabasz ({feat} only): `{float(mrow['calinski_harabasz']):.2f}`"
)

# Interactive 2D projection scatter chart
vb = load_clustering_visual_bundle()
emb_space = "ae32" if feat == "ae_32" else "pca50"
emb_suffix = {"PCA": "pca2", "t-SNE": "tsne2", "UMAP": "umap2"}[proj_type]
emb = vb[f"{emb_space}_{emb_suffix}"]
lbls = vb[f"lbl_{run_key}"]
y_sub = vb["y_sub"]

if feat in ("raw", "norm"):
    st.caption(f"Note: 2D projections below visualize the **50-dim PCA space** colored by labels produced in **`{feat}`** space.")

plot_df = pd.DataFrame(
    {
        "x": emb[:, 0],
        "y": emb[:, 1],
        "Cluster": ["Noise (-1)" if int(c) == -1 else f"C{int(c)}" for c in lbls],
        "True digit": [str(int(d)) for d in y_sub],
    }
)
color_col = "Cluster" if color_by == "Cluster ID" else "True digit"
scatter = (
    alt.Chart(plot_df)
    .mark_circle(size=18, opacity=0.72)
    .encode(
        x=alt.X("x:Q", axis=alt.Axis(title=f"{proj_type} dim 1", labels=False)),
        y=alt.Y("y:Q", axis=alt.Axis(title=f"{proj_type} dim 2", labels=False)),
        color=alt.Color(f"{color_col}:N", scale=alt.Scale(scheme="category20" if color_col == "Cluster" else "category10")),
        tooltip=["Cluster", "True digit"],
    )
    .properties(height=420, title=f"{algo} ({feat}) — {proj_type} 2D projection colored by {color_by} (n=5,000; 2D distorts high-dim distances)")
    .interactive()
)
st.altair_chart(scatter, width="stretch")

tabs = st.tabs(["Cluster sizes & digit distribution", "Representative images", "Parameter & k sweeps", "Full-50k scalability & saved tables"])

with tabs[0]:
    sub_d = df_dist[df_dist["run_key"] == run_key].sort_values("cluster_id").copy()
    if len(sub_d) > 0:
        c_sz, c_hm = st.columns([1.0, 1.5])
        with c_sz:
            sub_d["Label"] = ["Noise (-1)" if int(c) == -1 else f"C{int(c)}" for c in sub_d["cluster_id"]]
            sz_bar = (
                alt.Chart(sub_d)
                .mark_bar(color="#1f5a99")
                .encode(
                    x=alt.X("Label:N", title="Cluster"),
                    y=alt.Y("size:Q", title="Number of images"),
                    tooltip=["Label", "size", "majority_digit", alt.Tooltip("purity:Q", format=".3f")],
                )
                .properties(height=300, title="Cluster sizes")
            )
            st.altair_chart(sz_bar, width="stretch")
        with c_hm:
            digit_cols = [f"digit_{d}" for d in range(10)]
            hm_rows = []
            for r in sub_d.itertuples():
                lbl_s = "Noise (-1)" if int(r.cluster_id) == -1 else f"C{int(r.cluster_id)}"
                tot = max(int(r.size), 1)
                for d in range(10):
                    cnt = int(getattr(r, f"digit_{d}"))
                    hm_rows.append({"Cluster": lbl_s, "Digit": str(d), "Count": cnt, "RowPct": 100.0 * cnt / tot})
            hm_df = pd.DataFrame(hm_rows)
            base = alt.Chart(hm_df).encode(x=alt.X("Digit:N"), y=alt.Y("Cluster:N"))
            hm_c = base.mark_rect().encode(color=alt.Color("RowPct:Q", scale=alt.Scale(scheme="yelloworangered"), title="Share (%)"), tooltip=["Cluster", "Digit", "Count", alt.Tooltip("RowPct:Q", format=".1f")])
            hm_t = base.mark_text(fontSize=9).encode(text=alt.Text("Count:Q"), color=alt.condition(alt.datum.RowPct > 55, alt.value("white"), alt.value("#18212b")))
            st.altair_chart((hm_c + hm_t).properties(height=300, title="True digit distribution per cluster (post-hoc)"), width="stretch")
        st.dataframe(sub_d[["cluster_id", "size", "majority_digit", "purity"] + digit_cols], hide_index=True, width="stretch")
    else:
        st.caption("Cluster distribution table not available for this run.")

with tabs[1]:
    splits = load_mnist_splits_cache()
    sub_idx = splits["clu_main_sub_idx"]
    X_sub = get_subset_feature_matrix(feat)
    cids = [int(c) for c in sorted(np.unique(lbls)) if int(c) != -1]
    if not cids:
        st.warning("No non-noise clusters found for this configuration.")
    else:
        show_cids = cids[:12]
        st.caption(f"6 images closest to each cluster centroid in `{feat}` space (noise `-1` excluded). Showing {len(show_cids)} of {len(cids)} cluster(s).")
        for cid in show_cids:
            mask_idx = np.where(lbls == cid)[0]
            centroid = X_sub[mask_idx].mean(axis=0, keepdims=True)
            order = np.argsort(np.linalg.norm(X_sub[mask_idx] - centroid, axis=1))[:6]
            cols = st.columns([0.9] + [1] * 6)
            with cols[0]:
                st.markdown(f"**C{cid}**  \n`n={len(mask_idx)}`")
            for j in range(6):
                if j >= len(order):
                    break
                li = int(mask_idx[order[j]])
                orig_i = int(sub_idx[li])
                with cols[j + 1]:
                    st.image(splits["X_train_raw"][orig_i].reshape(28, 28).astype(np.uint8), caption=f"y={int(y_sub[li])}", width="stretch")

with tabs[2]:
    sc1, sc2 = st.columns(2)
    with sc1:
        st.image(str(FIGURES_DIR / "clustering" / "cluster_count_k_sweep.png"), caption="Cluster count sweep (k in {6, 8, 10, 12, 15, 20}).", width="stretch")
        st.image(str(FIGURES_DIR / "clustering" / "gmm_bic_aic.png"), caption="GMM (diag) BIC & AIC curves.", width="stretch")
    with sc2:
        st.image(str(FIGURES_DIR / "clustering" / "wcss_elbow_curves.png"), caption="k-Means & Mini-Batch k-Means WCSS elbow curves.", width="stretch")
        st.image(str(FIGURES_DIR / "clustering" / "dbscan_k_distance_curves.png"), caption="Unsupervised 10-NN distance plots for DBSCAN.", width="stretch")
    st.markdown("**DBSCAN `(eps, min_samples)` sweep (no forced `k=10`; noise reported explicitly)**")
    st.dataframe(df_dbscan[["feature", "eps", "min_samples", "n_clusters_found", "n_noise", "noise_pct", "silhouette", "ari", "nmi", "ari_excluding_noise"]], hide_index=True, width="stretch")
    st.markdown("**Algorithm parameter ablations (GMM covariance, Agglomerative linkage, Spectral `n_neighbors`)**")
    st.dataframe(df_abl, hide_index=True, width="stretch")

with tabs[3]:
    st.markdown("**Full 6 × 4 main comparison matrix (`n = 5,000`, shared subset)**")
    st.dataframe(df_main, hide_index=True, width="stretch")
    st.markdown("**Full 50,000-sample scalability benchmark (scalable methods only)**")
    st.dataframe(df_full50k, hide_index=True, width="stretch")
    st.caption(proto_notes["wcss_applicability"])
    st.caption(proto_notes["dbscan_selection_criterion"])
