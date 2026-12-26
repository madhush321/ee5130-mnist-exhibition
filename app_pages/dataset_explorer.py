"""Page 1: Dataset explorer — browse official MNIST splits by digit."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_utils.loaders import load_json, load_mnist_splits_cache

splits = load_mnist_splits_cache()
ds_meta = load_json("results/dataset_summary.json")

st.markdown(
    "Browse handwritten digit images from the exact partitions saved during the experiment. "
    "All preprocessing and feature transformers were fitted strictly on the **50,000 train** split."
)

# Evidence strip
with st.container(horizontal=True):
    st.metric("Train split", f"{ds_meta['n_train']:,}", delta="Fit models & preprocessors", border=True)
    st.metric("Validation split", f"{ds_meta['n_val']:,}", delta="Stratified from 60k train", border=True)
    st.metric("Official test split", f"{ds_meta['n_test']:,}", delta="Final evaluation only", border=True)
    st.metric("Clustering subset", f"{ds_meta['subsets']['clu_main_sub_size']:,}", delta="Stratified, no labels in fit", border=True)

# Controls
c1, c2, c3, c4 = st.columns([1.4, 1.4, 1.0, 1.0])
with c1:
    split_name = st.segmented_control(
        "Partition",
        options=["Train (50k)", "Validation (10k)", "Official test (10k)"],
        default="Official test (10k)",
        key="ds_split",
    ) or "Official test (10k)"
with c2:
    digit_choice = st.selectbox("Filter by digit", options=["All"] + list(range(10)), index=0, key="ds_digit")
with c3:
    n_show = st.select_slider("Images per page", options=[10, 20, 30, 40, 50], value=30, key="ds_nshow")
with c4:
    page_num = st.number_input("Page", min_value=1, value=1, step=1, key="ds_page")

if split_name.startswith("Train"):
    X_cur, y_cur = splits["X_train_raw"], splits["y_train"]
elif split_name.startswith("Val"):
    X_cur, y_cur = splits["X_val_raw"], splits["y_val"]
else:
    X_cur, y_cur = splits["X_test_raw"], splits["y_test"]

if digit_choice == "All":
    indices = np.arange(len(y_cur))
else:
    indices = np.where(y_cur == int(digit_choice))[0]

max_page = max(1, int(np.ceil(len(indices) / n_show)))
if page_num > max_page:
    page_num = max_page
start = (int(page_num) - 1) * n_show
end = min(len(indices), start + n_show)
page_idxs = indices[start:end]

st.caption(
    f"Showing samples **{start + 1}–{end}** of **{len(indices):,}** matching images "
    f"(page {page_num}/{max_page}) in **{split_name}**."
)

# Image grid
ncols = 10
for row_start in range(0, len(page_idxs), ncols):
    cols = st.columns(ncols)
    for j in range(ncols):
        pos = row_start + j
        if pos >= len(page_idxs):
            break
        gi = int(page_idxs[pos])
        img = X_cur[gi].reshape(28, 28).astype(np.uint8)
        with cols[j]:
            st.image(img, caption=f"#{gi} (y={int(y_cur[gi])})", width="stretch")

# Single-sample pixel inspector
with st.expander("Inspect a single sample in detail", icon=":material/search:"):
    sel_idx = st.number_input(
        "Sample index in selected partition",
        min_value=0,
        max_value=len(y_cur) - 1,
        value=int(page_idxs[0]) if len(page_idxs) else 0,
        step=1,
        key="ds_inspect_idx",
    )
    arr = X_cur[int(sel_idx)].reshape(28, 28)
    ic1, ic2 = st.columns([1, 2])
    with ic1:
        st.image(arr.astype(np.uint8), caption=f"Partition index #{int(sel_idx)} · True digit = {int(y_cur[int(sel_idx)])}", width=220)
    with ic2:
        st.markdown(
            f"- **Shape**: `28 × 28` (`784` flattened pixels)\n"
            f"- **Raw intensity range**: `{arr.min():.0f}` to `{arr.max():.0f}`\n"
            f"- **Mean / Std intensity**: `{arr.mean():.2f}` / `{arr.std():.2f}`\n"
            f"- **Active pixels (>25/255)**: `{int((arr > 25).sum())}` / `784` (`{100*(arr>25).mean():.1f}%`)"
        )

# Class balance evidence chart & table
st.subheader("Partition class distribution", icon=":material/bar_chart:")
rows = []
for part, key in [("Train (50,000)", "train_class_counts"), ("Validation (10,000)", "val_class_counts"), ("Test (10,000)", "test_class_counts")]:
    for d in range(10):
        rows.append({"Partition": part, "Digit": str(d), "Count": ds_meta[key][str(d)]})
df_counts = pd.DataFrame(rows)

chart = (
    alt.Chart(df_counts)
    .mark_bar()
    .encode(
        x=alt.X("Digit:N", title="Digit class"),
        y=alt.Y("Count:Q", title="Number of images"),
        color=alt.Color("Partition:N"),
        xOffset="Partition:N",
        tooltip=["Partition", "Digit", "Count"],
    )
    .properties(height=300)
)
st.altair_chart(chart, width="stretch")

with st.expander("Exact partition counts & anti-leakage protocol", icon=":material/verified_user:"):
    piv = df_counts.pivot(index="Digit", columns="Partition", values="Count").reset_index()
    st.dataframe(piv, hide_index=True, width="stretch")
    st.caption(ds_meta["no_leakage_protocol"])
    st.caption(f"Source: `{ds_meta['source']}` · Seed: `{ds_meta['seed']}`")
