"""Page 6: Cluster assignment — assign a user's digit to a cluster (exact vs labeled nearest-centroid approx)."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_utils.components import digit_canvas
from app_utils.inference import CLUSTERING_ASSIGN_OPTIONS, assign_cluster
from app_utils.loaders import load_mnist_splits_cache
from app_utils.preprocess import (
    PreprocessResult,
    decode_data_url_image,
    load_uploaded_image,
    preprocess_to_mnist,
    wrap_mnist_array,
)

st.markdown(
    "Assign a handwritten digit to a discovered cluster from our **saved unsupervised clustering models**. "
    "Algorithms that cannot natively predict unseen points are **explicitly labeled as nearest-centroid approximations**."
)

# Algorithm & feature selection
ac1, ac2 = st.columns([1.4, 1.2])
with ac1:
    algo_name = st.selectbox("Clustering algorithm", options=list(CLUSTERING_ASSIGN_OPTIONS.keys()), index=0, key="ca_algo")
cfg = CLUSTERING_ASSIGN_OPTIONS[algo_name]
with ac2:
    feat_name = st.selectbox("Feature space", options=cfg["feats"], index=0, key="ca_feat")

if cfg["exact"]:
    st.badge("Exact model prediction (.predict())", icon=":material/check_circle:", color="green")
else:
    st.badge("Approximation — nearest centroid (cannot natively predict unseen points)", icon=":material/warning:", color="orange")
st.caption(cfg["method_note"])

# Input source
mode = st.segmented_control(
    "Input source",
    options=["Draw a digit", "Upload an image", "Pick a test sample"],
    default="Pick a test sample",
    key="ca_mode",
) or "Pick a test sample"

prep: PreprocessResult | None = None
true_label: int | None = None

if mode == "Draw a digit":
    brush = st.slider("Brush width (px)", min_value=10, max_value=30, value=18, step=2, key="ca_brush")
    data_url = digit_canvas(brush_width=brush, key="ca_canvas")
    if data_url:
        img, err = decode_data_url_image(data_url)
        if err:
            st.error(err, icon=":material/error:")
        elif img is not None:
            prep = preprocess_to_mnist(img, is_canvas_white_on_black=True)
    else:
        st.caption("Draw a digit above and click **Use drawing** to assign it to a cluster.")
elif mode == "Upload an image":
    uploaded = st.file_uploader("Upload a digit image (PNG, JPG, BMP, or WEBP)", type=["png", "jpg", "jpeg", "bmp", "webp"], key="ca_upload")
    if uploaded is not None:
        img, err = load_uploaded_image(uploaded)
        if err:
            st.error(err, icon=":material/error:")
        elif img is not None:
            prep = preprocess_to_mnist(img, is_canvas_white_on_black=False)
else:
    splits = load_mnist_splits_cache()
    X_test, y_test = splits["X_test_raw"], splits["y_test"]
    dc1, dc2 = st.columns([1.2, 1.8])
    with dc1:
        df_digit = st.selectbox("Filter test digit", options=["Any"] + list(range(10)), index=0, key="ca_test_digit")
    pool = np.arange(len(y_test)) if df_digit == "Any" else np.where(y_test == int(df_digit))[0]
    with dc2:
        pos = st.slider(f"Sample position ({len(pool):,} available)", min_value=0, max_value=len(pool) - 1, value=0, key="ca_test_pos")
    idx = int(pool[pos])
    true_label = int(y_test[idx])
    prep = wrap_mnist_array(X_test[idx])

if prep is not None and not prep.ok:
    st.warning(prep.error, icon=":material/warning:")
elif prep is not None and prep.ok and prep.img_28x28 is not None:
    res = assign_cluster(prep.img_28x28, algo_name, feat_name)

    st.subheader("Cluster assignment result", icon=":material/hub:")
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        st.image(prep.raw_preview, caption="Original input", width=150)
    with c2:
        st.image((prep.img_28x28 * 255.0).astype(np.uint8), caption="Processed 28×28 MNIST input", width=150)
    with c3:
        with st.container(horizontal=True):
            st.metric("Assigned cluster", f"C{res['cluster_id']}", delta="Approximation" if res["is_approximation"] else "Exact .predict()", border=True)
            st.metric("Cluster majority digit", str(res["majority_digit"]), delta=f"Purity {res['purity']*100:.1f}%", border=True)
            st.metric("Cluster size", f"{res['cluster_size']:,}", delta=f"{res['elapsed_ms']:.2f} ms", border=True)
        if true_label is not None:
            st.caption(f"Official test ground truth digit: **`{true_label}`** (used for post-hoc verification only; NOT passed to clustering).")

    if res["is_approximation"]:
        st.info(
            f"**Approximation notice:** `{algo_name}` does not support native out-of-sample prediction. "
            f"This digit was assigned to **`C{res['cluster_id']}`** by finding the **nearest cluster centroid** "
            f"computed from the saved `5,000`-sample subset in `{feat_name}` space. "
            "Treat this assignment as an approximation, especially for non-convex clusters (e.g., Spectral, DBSCAN).",
            icon=":material/info:",
        )

    ch1, ch2 = st.columns(2)
    with ch1:
        dd = pd.DataFrame({"Digit": list(res["digit_counts"].keys()), "Count": list(res["digit_counts"].values())})
        st.altair_chart(
            alt.Chart(dd).mark_bar(color="#2e7d5b").encode(
                x=alt.X("Digit:N", title="True digit inside assigned cluster (post-hoc)"),
                y=alt.Y("Count:Q", title="Images in cluster"),
                tooltip=["Digit", "Count"],
            ).properties(height=270, title=f"Digit composition of cluster C{res['cluster_id']} (n={res['cluster_size']:,})"),
            width="stretch",
        )
    with ch2:
        dist_df = res["distance_table"].copy()
        st.altair_chart(
            alt.Chart(dist_df).mark_bar().encode(
                x=alt.X("Cluster:N", sort=dist_df["Cluster"].tolist()),
                y=alt.Y("Euclidean distance:Q"),
                color=alt.condition(
                    alt.datum.Cluster == f"C{res['cluster_id']}",
                    alt.value("#1f5a99"),
                    alt.value("#b0c4de"),
                ),
                tooltip=["Cluster", alt.Tooltip("Euclidean distance:Q", format=".4f")],
            ).properties(height=270, title=f"Distance to cluster centroids in '{feat_name}' space"),
            width="stretch",
        )

    st.subheader(f"Representative images from cluster C{res['cluster_id']}", icon=":material/image:")
    rcols = st.columns(len(res["rep_images"]))
    for j, (arr, yd) in enumerate(res["rep_images"]):
        with rcols[j]:
            st.image(arr.astype(np.uint8), caption=f"y={yd}", width="stretch")
