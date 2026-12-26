"""EE5130 MNIST Mini Exhibition — Streamlit Multi-Page Application."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="EE5130 MNIST Mini Exhibition",
    page_icon=":material/school:",
    layout="wide",
)

# Register all pages with clean Material Symbols icons
home_page = st.Page("app_pages/home.py", title="Overview", icon=":material/home:", default=True)
dataset_page = st.Page("app_pages/dataset_explorer.py", title="Dataset explorer", icon=":material/database:")
live_page = st.Page("app_pages/live_prediction.py", title="Live prediction", icon=":material/draw:")
clf_page = st.Page("app_pages/classifier_comparison.py", title="Classifier comparison", icon=":material/leaderboard:")
feat_page = st.Page("app_pages/feature_comparison.py", title="Feature comparison", icon=":material/layers:")
clu_page = st.Page("app_pages/clustering_explorer.py", title="Clustering explorer", icon=":material/bubble_chart:")
assign_page = st.Page("app_pages/cluster_assignment.py", title="Cluster assignment", icon=":material/hub:")
findings_page = st.Page("app_pages/findings.py", title="Findings & conclusions", icon=":material/lightbulb:")

# Shared page registry so home.py workflow diagram and buttons can route via st.switch_page
st.session_state["page_registry"] = {
    "home": home_page,
    "dataset_explorer": dataset_page,
    "live_prediction": live_page,
    "classifier_comparison": clf_page,
    "feature_comparison": feat_page,
    "clustering_explorer": clu_page,
    "cluster_assignment": assign_page,
    "findings": findings_page,
}

nav = st.navigation(
    {
        "": [home_page],
        "Explore & demo": [dataset_page, live_page, assign_page],
        "Experimental evidence": [clf_page, feat_page, clu_page, findings_page],
    },
    position="sidebar",
)

st.title(nav.title, icon=nav.icon)
nav.run()
