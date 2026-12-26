"""Front page: title, course EE5130, team members, clickable workflow, KPIs, and section buttons."""

from __future__ import annotations

import streamlit as st

from app_utils.components import workflow_diagram
from app_utils.loaders import TEAM_MEMBERS, load_csv, load_json

pages = st.session_state["page_registry"]

# Header banner
with st.container(border=True):
    st.caption(":blue-badge[EE5130: Artificial Intelligence and Machine Learning]  :green-badge[Mini Exhibition]  :gray-badge[Seed = 42]")
    st.header("Comparative study of supervised classification and unsupervised clustering on MNIST")
    st.markdown(
        "Interactive exhibition showcasing **11 saved classifiers**, **6 unsupervised clustering algorithms**, "
        "and **systematic preprocessing/feature comparisons** evaluated strictly on the official MNIST partitions."
    )

    st.caption("Project team")
    cols = st.columns(3)
    for idx, (name, reg) in enumerate(TEAM_MEMBERS):
        with cols[idx % 3]:
            st.markdown(f"**{name}**  \n`{reg}`")

# Clickable workflow diagram (CCv2)
clicked = workflow_diagram(key="home_workflow_v2")
if clicked and clicked in pages:
    st.switch_page(pages[clicked])

# Load headline verified results strictly from saved CSV/JSON
clf_df = load_csv("results/classification_test_results.csv").sort_values("test_accuracy", ascending=False)
clu_df = load_csv("results/clustering_main_comparison.csv")
clu_abl = load_csv("results/clustering_param_ablations.csv")
env = load_json("results/environment.json")
ds = load_json("results/dataset_summary.json")

best_clf = clf_df.iloc[0]
best_classical = clf_df[~clf_df["model"].str.contains("Keras")].iloc[0]
smallest_strong = clf_df[clf_df["test_accuracy"] >= 0.97].sort_values("model_size_kb").iloc[0]
best_clu_main = clu_df.sort_values("ari", ascending=False).iloc[0]
best_clu_abl = clu_abl.sort_values("ari", ascending=False).iloc[0]

st.subheader("Headline experimental results", icon=":material/analytics:")
with st.container(horizontal=True):
    st.metric(
        "Best test accuracy (CNN)",
        f"{best_clf['test_accuracy'] * 100:.2f}%",
        delta=f"F1 macro {best_clf['f1_macro'] * 100:.2f}%",
        border=True,
    )
    st.metric(
        "Best classical model",
        f"{best_classical['test_accuracy'] * 100:.2f}%",
        delta=f"{best_classical['model']} ({best_classical['feature']})",
        border=True,
    )
    st.metric(
        "Smallest ≥97% model",
        f"{smallest_strong['model_size_kb']:.1f} KB",
        delta=f"{smallest_strong['model']} ({smallest_strong['test_accuracy'] * 100:.2f}%)",
        border=True,
    )
    st.metric(
        "Best clustering ARI (n=5k)",
        f"{best_clu_main['ari']:.4f}",
        delta=f"{best_clu_main['algorithm']} ({best_clu_main['feature']})",
        border=True,
    )
    st.metric(
        "Best ablated ARI (nn=10)",
        f"{best_clu_abl['ari']:.4f}",
        delta=f"NMI {best_clu_abl['nmi']:.4f}",
        border=True,
    )

st.caption(
    f"Evidence protocol: official MNIST {ds['n_train']:,} train / {ds['n_val']:,} val (stratified from 60,000 train) / "
    f"{ds['n_test']:,} official test (held out for final evaluation only). "
    f"Preprocessing fitted on train only. Saved models only — zero retraining. "
    f"Environment: Python {env['python_version']}, {env['cpu_physical_cores']}C/{env['cpu_logical_cores']}T CPU, {env['ram_total_gb']} GB RAM."
)

# Section navigation buttons
st.subheader("Explore sections", icon=":material/apps:")
nav_cards = [
    ("dataset_explorer", "1. Dataset explorer", "Browse 50k/10k/10k samples by digit, inspect pixel stats & class balance.", ":material/database:"),
    ("live_prediction", "2. Live prediction", "Draw, upload, or pick a test digit — compare all 11 saved classifiers live.", ":material/draw:"),
    ("classifier_comparison", "3. Classifier comparison", "Sortable metrics, interactive charts, confusion matrices, ROC & error gallery.", ":material/leaderboard:"),
    ("feature_comparison", "4. Feature comparison", "Raw, norm, PCA, HOG, AE & 2D images side by side for accuracy, clustering & cost.", ":material/layers:"),
    ("clustering_explorer", "5. Clustering explorer", "6 methods × 4 features, PCA/t-SNE/UMAP projections, sweeps & rep. images.", ":material/bubble_chart:"),
    ("cluster_assignment", "6. Cluster assignment", "Assign any digit to a cluster (exact predict or labeled nearest-centroid approx.).", ":material/hub:"),
    ("findings", "7. Findings & conclusions", "Best model per criterion, correct/wrong/ambiguous gallery & limitations.", ":material/lightbulb:"),
]

grid_cols = st.columns(2)
for i, (key, title, desc, icon) in enumerate(nav_cards):
    with grid_cols[i % 2]:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(desc)
            if st.button(f"Open {title.split('. ', 1)[1]}", key=f"nav_btn_{key}", icon=icon, width="stretch"):
                st.switch_page(pages[key])
