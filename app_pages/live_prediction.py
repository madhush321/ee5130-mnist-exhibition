"""Page 2: Live prediction — draw, upload, or pick a test sample across ALL 11 saved classifiers."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_utils.components import digit_canvas
from app_utils.inference import predict_all_classifiers
from app_utils.loaders import load_mnist_splits_cache
from app_utils.preprocess import (
    PreprocessResult,
    decode_data_url_image,
    load_uploaded_image,
    preprocess_to_mnist,
    wrap_mnist_array,
)

st.markdown(
    "Provide a handwritten digit by **drawing**, **uploading an image**, or **picking an official test sample**. "
    "The input is preprocessed into MNIST `28×28` format and scored by **all 11 saved classifiers**."
)

mode = st.segmented_control(
    "Input source",
    options=["Draw a digit", "Upload an image", "Pick a test sample"],
    default="Draw a digit",
    key="lp_mode",
) or "Draw a digit"

prep: PreprocessResult | None = None
true_label: int | None = None
source_desc = ""

if mode == "Draw a digit":
    col_draw, col_opt = st.columns([1.2, 1.5])
    with col_draw:
        brush = st.slider("Brush width (px)", min_value=10, max_value=30, value=18, step=2, key="lp_brush")
        data_url = digit_canvas(brush_width=brush, key="lp_canvas")
    with col_opt:
        st.markdown("**Tips for best accuracy**")
        st.caption(
            "Draw a single centered digit (`0–9`) in one or two smooth strokes, then click **Use drawing**. "
            "If the canvas is blank, the app will detect and reject it cleanly."
        )
        if data_url:
            img, err = decode_data_url_image(data_url)
            if err:
                st.error(err, icon=":material/error:")
            elif img is not None:
                prep = preprocess_to_mnist(img, is_canvas_white_on_black=True)
                source_desc = "Drawn canvas image (280×280 → MNIST 28×28)"
        else:
            st.caption("Waiting for drawing — click **Use drawing** below the canvas to run all 11 classifiers.")

elif mode == "Upload an image":
    uploaded = st.file_uploader(
        "Upload a digit image (PNG, JPG, BMP, or WEBP)",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        key="lp_upload",
    )
    st.caption("Bright-background images (black ink on white paper) are automatically inverted to white-on-black MNIST format.")
    if uploaded is not None:
        img, err = load_uploaded_image(uploaded)
        if err:
            st.error(err, icon=":material/error:")
        elif img is not None:
            prep = preprocess_to_mnist(img, is_canvas_white_on_black=False)
            source_desc = f"Uploaded file `{uploaded.name}` ({img.size[0]}×{img.size[1]} px)"

else:
    splits = load_mnist_splits_cache()
    X_test, y_test = splits["X_test_raw"], splits["y_test"]
    fc1, fc2 = st.columns([1.2, 1.8])
    with fc1:
        digit_filter = st.selectbox("Filter test digit", options=["Any"] + list(range(10)), index=0, key="lp_test_digit")
    if digit_filter == "Any":
        pool = np.arange(len(y_test))
    else:
        pool = np.where(y_test == int(digit_filter))[0]
    with fc2:
        pos = st.slider(
            f"Sample position ({len(pool):,} available)",
            min_value=0,
            max_value=len(pool) - 1,
            value=0,
            key="lp_test_pos",
        )
    idx = int(pool[pos])
    true_label = int(y_test[idx])
    prep = wrap_mnist_array(X_test[idx])
    source_desc = f"Official MNIST test image #{idx} (true digit = {true_label})"

if prep is not None and not prep.ok:
    st.warning(prep.error, icon=":material/warning:")
    if prep.raw_preview is not None:
        st.image(prep.raw_preview, caption="Received input (rejected as blank/invalid)", width=200)
elif prep is not None and prep.ok and prep.img_28x28 is not None:
    st.subheader("MNIST preprocessing preview", icon=":material/image:")
    p1, p2, p3 = st.columns([1, 1, 1.8])
    with p1:
        st.image(prep.raw_preview, caption="Original input", width=180)
    with p2:
        st.image((prep.img_28x28 * 255.0).astype(np.uint8), caption="Processed 28×28 MNIST input", width=180)
    with p3:
        st.markdown(f"**Source**: {source_desc}")
        st.markdown(
            f"- **Auto-inverted**: `{'Yes (bright background detected)' if prep.auto_inverted else 'No'}`\n"
            f"- **Active pixels (>0.1)**: `{prep.active_pixels}` / `784` (`{prep.ink_ratio * 100:.1f}%`)\n"
            f"- **Detected bounding box**: `{prep.bbox}`\n"
            f"- **Center-of-mass shift (dx, dy)**: `{prep.com_shift}`"
        )
        if true_label is not None:
            st.badge(f"Ground truth digit: {true_label}", icon=":material/check_circle:", color="blue")

    # Run ALL 11 saved classifiers
    pred_df, probs_map = predict_all_classifiers(prep.img_28x28)

    # Headline consensus KPIs
    votes = pred_df["Prediction"].value_counts()
    maj_digit = int(votes.index[0])
    maj_count = int(votes.iloc[0])
    cnn_row = pred_df[pred_df["model_key"] == "cnn_keras"].iloc[0]

    st.subheader("Predictions from all 11 saved classifiers", icon=":material/analytics:")
    with st.container(horizontal=True):
        st.metric("Majority vote", str(maj_digit), delta=f"{maj_count} / {len(pred_df)} classifiers agree", border=True)
        st.metric("Best model (CNN)", str(int(cnn_row["Prediction"])), delta=f"Conf {cnn_row['Confidence (%)']:.2f}%", border=True)
        st.metric("Total live inference", f"{pred_df['Inference (ms)'].sum():.1f} ms", delta="All 11 models combined", border=True)
        if true_label is not None:
            n_correct = int((pred_df["Prediction"] == true_label).sum())
            st.metric("Correct models", f"{n_correct} / {len(pred_df)}", delta="vs official test label", border=True)

    display_df = pred_df.drop(columns=["model_key"]).copy()
    if true_label is not None:
        display_df["Matches truth"] = display_df["Prediction"] == true_label
    st.dataframe(
        display_df.sort_values("Test acc (%)", ascending=False),
        hide_index=True,
        width="stretch",
        column_config={
            "Confidence (%)": st.column_config.ProgressColumn("Confidence (%)", min_value=0, max_value=100, format="%.2f%%"),
            "Test acc (%)": st.column_config.NumberColumn("Saved test acc (%)", format="%.2f%%"),
            "Inference (ms)": st.column_config.NumberColumn("Time (ms)", format="%.2f"),
        },
    )
    st.caption(
        "`*` `LinearSVC` and `SVC (RBF)` do not expose calibrated probabilities natively; "
        "their confidence values are `softmax(decision_function)` scores and are not calibrated probabilities."
    )

    # Interactive per-model probability/score distribution
    st.subheader("Class probability / score breakdown", icon=":material/bar_chart:")
    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        model_opts = pred_df["Model"].tolist()
        sel_model = st.selectbox("Inspect classifier scores", options=model_opts, index=0, key="lp_score_model")
        sel_key = pred_df[pred_df["Model"] == sel_model].iloc[0]["model_key"]
        p_vec = probs_map[sel_key]
        prob_df = pd.DataFrame({"Digit": [str(d) for d in range(10)], "Score": p_vec * 100.0})
        bar = (
            alt.Chart(prob_df)
            .mark_bar()
            .encode(
                x=alt.X("Digit:N", title="Digit class"),
                y=alt.Y("Score:Q", title="Probability / softmax score (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.condition(
                    alt.datum.Digit == str(int(np.argmax(p_vec))),
                    alt.value("#1f5a99"),
                    alt.value("#9fb6cd"),
                ),
                tooltip=["Digit", alt.Tooltip("Score:Q", format=".2f")],
            )
            .properties(height=260)
        )
        st.altair_chart(bar, width="stretch")
    with c_right:
        vote_df = pd.DataFrame({"Digit": [str(d) for d in range(10)], "Votes": [int((pred_df["Prediction"] == d).sum()) for d in range(10)]})
        vbar = (
            alt.Chart(vote_df)
            .mark_bar(color="#2e7d5b")
            .encode(
                x=alt.X("Digit:N", title="Predicted digit"),
                y=alt.Y("Votes:Q", title="Number of classifiers", scale=alt.Scale(domain=[0, len(pred_df)])),
                tooltip=["Digit", "Votes"],
            )
            .properties(height=260, title="Ensemble consensus across 11 models")
        )
        st.altair_chart(vbar, width="stretch")
