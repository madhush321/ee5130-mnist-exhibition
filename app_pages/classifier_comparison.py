"""Page 3: Classifier comparison — sortable table, filters, charts, CMs, per-digit scores, error gallery."""

from __future__ import annotations

import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_utils.loaders import (
    FIGURES_DIR,
    load_confusion_matrix,
    load_csv,
    load_error_examples,
    load_json,
    load_mnist_splits_cache,
)

df_test = load_csv("results/classification_test_results.csv")
df_pd = load_csv("results/classification_per_digit_metrics.csv")
df_cf = load_csv("results/classification_confused_pairs.csv")
df_tune = load_csv("results/classification_tuning_results.csv")
df_lc = load_csv("results/classification_learning_curves.csv")
roc_json = load_json("results/classification_roc_curves.json")

st.markdown(
    "Side-by-side comparison of all **11 tuned classifiers** evaluated **once** on the held-out official "
    "**10,000-image MNIST test set** (all fitted on the full `50,000` training split; `SEED = 42`)."
)

# Filters
f1, f2, f3 = st.columns([2.2, 1.2, 1.0])
with f1:
    all_models = df_test["model"].tolist()
    chosen_models = st.pills("Filter classifiers", options=all_models, default=all_models, selection_mode="multi", key="cc_models")
    if not chosen_models:
        chosen_models = all_models
with f2:
    sort_col = st.selectbox(
        "Sort by",
        options=["test_accuracy", "f1_macro", "f1_weighted", "roc_auc_ovr_macro", "train_time_sec", "infer_ms_per_1000", "model_size_kb"],
        format_func=lambda c: {
            "test_accuracy": "Test accuracy",
            "f1_macro": "Macro F1",
            "f1_weighted": "Weighted F1",
            "roc_auc_ovr_macro": "Macro OvR ROC-AUC",
            "train_time_sec": "Training time (s)",
            "infer_ms_per_1000": "Inference time (ms/1k)",
            "model_size_kb": "Model size (KB)",
        }[c],
        key="cc_sort",
    )
with f3:
    asc = st.toggle("Ascending", value=sort_col in ("train_time_sec", "infer_ms_per_1000", "model_size_kb"), key="cc_asc")

filtered = df_test[df_test["model"].isin(chosen_models)].sort_values(sort_col, ascending=asc).reset_index(drop=True)

st.dataframe(
    filtered[
        [
            "model",
            "feature",
            "n_train_fit",
            "val_accuracy",
            "test_accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "f1_weighted",
            "roc_auc_ovr_macro",
            "roc_score_source",
            "train_time_sec",
            "infer_ms_per_1000",
            "model_size_kb",
        ]
    ],
    hide_index=True,
    width="stretch",
    column_config={
        "val_accuracy": st.column_config.NumberColumn("Val acc", format="%.4f"),
        "test_accuracy": st.column_config.NumberColumn("Test acc", format="%.4f"),
        "precision_macro": st.column_config.NumberColumn("Prec (macro)", format="%.4f"),
        "recall_macro": st.column_config.NumberColumn("Rec (macro)", format="%.4f"),
        "f1_macro": st.column_config.NumberColumn("F1 (macro)", format="%.4f"),
        "f1_weighted": st.column_config.NumberColumn("F1 (weighted)", format="%.4f"),
        "roc_auc_ovr_macro": st.column_config.NumberColumn("OvR AUC", format="%.4f"),
        "train_time_sec": st.column_config.NumberColumn("Train (s)", format="%.2f"),
        "infer_ms_per_1000": st.column_config.NumberColumn("Infer (ms/1k)", format="%.2f"),
        "model_size_kb": st.column_config.NumberColumn("Size (KB)", format="%.1f"),
    },
)
st.caption("Evidence source: `results/classification_test_results.csv` · Official 10,000 test split · Every model trained on 50,000 train split (`SEED=42`).")

tabs = st.tabs(["Charts & trade-offs", "Confusion matrices", "Per-digit scores", "Error gallery", "ROC & learning curves", "Tuning log"])

with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        bar_df = filtered.copy()
        bar_df["Test accuracy (%)"] = bar_df["test_accuracy"] * 100.0
        ch = (
            alt.Chart(bar_df)
            .mark_bar(color="#1f5a99")
            .encode(
                y=alt.Y("model:N", sort="-x", title=""),
                x=alt.X("Test accuracy (%):Q", scale=alt.Scale(domain=[min(80.0, float(bar_df["Test accuracy (%)"].min()) - 2), 100.5])),
                tooltip=["model", "feature", alt.Tooltip("Test accuracy (%):Q", format=".2f"), alt.Tooltip("f1_macro:Q", format=".4f")],
            )
            .properties(height=340, title="Official test accuracy (%)")
        )
        st.altair_chart(ch, width="stretch")
    with c2:
        sc = (
            alt.Chart(filtered)
            .mark_circle(size=120)
            .encode(
                x=alt.X("train_time_sec:Q", scale=alt.Scale(type="log"), title="Training time (s, log)"),
                y=alt.Y("test_accuracy:Q", scale=alt.Scale(domain=[min(0.84, float(filtered["test_accuracy"].min()) - 0.02), 1.005]), title="Test accuracy"),
                color="model:N",
                tooltip=["model", "feature", alt.Tooltip("test_accuracy:Q", format=".4f"), alt.Tooltip("train_time_sec:Q", format=".2f"), alt.Tooltip("model_size_kb:Q", format=".1f")],
            )
            .properties(height=340, title="Accuracy vs training time")
        )
        st.altair_chart(sc, width="stretch")
    st.image(str(FIGURES_DIR / "classification" / "accuracy_vs_cost_tradeoffs.png"), caption="Saved summary figure: accuracy vs training time and model size.", width="stretch")

with tabs[1]:
    cm_model = st.selectbox("Select classifier", options=df_test["model"].tolist(), index=0, key="cc_cm_model")
    cm_key = df_test[df_test["model"] == cm_model].iloc[0]["model_key"]
    norm_mode = st.toggle("Show row-normalized recall (%)", value=False, key="cc_cm_norm")
    cm_df = load_confusion_matrix(cm_key)
    mat = cm_df.values.astype(float)
    if norm_mode:
        mat = 100.0 * mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        fmt = ".1f"
    else:
        fmt = ".0f"
    hm_rows = [{"True": f"{ti}", "Predicted": f"{pi}", "Value": float(mat[ti, pi])} for ti in range(10) for pi in range(10)]
    hm_df = pd.DataFrame(hm_rows)
    base = alt.Chart(hm_df).encode(x=alt.X("Predicted:N"), y=alt.Y("True:N"))
    heat = base.mark_rect().encode(color=alt.Color("Value:Q", scale=alt.Scale(scheme="blues"), title="Recall (%)" if norm_mode else "Count"), tooltip=["True", "Predicted", alt.Tooltip("Value:Q", format=fmt)])
    text = base.mark_text(fontSize=10).encode(text=alt.Text("Value:Q", format=fmt), color=alt.condition(alt.datum.Value > float(mat.max() * 0.55), alt.value("white"), alt.value("#18212b")))
    st.altair_chart((heat + text).properties(height=380, title=f"{cm_model} — confusion matrix on 10,000 test images"), width="stretch")
    st.image(str(FIGURES_DIR / "classification" / "confusion_matrices_grid.png"), caption="All 11 confusion matrices on the official 10,000 test set.", width="stretch")

with tabs[2]:
    pd_model = st.selectbox("Select classifier for per-digit breakdown", options=df_test["model"].tolist(), index=0, key="cc_pd_model")
    sub_pd = df_pd[df_pd["model"] == pd_model][["digit", "precision", "recall", "f1", "support"]]
    st.dataframe(sub_pd, hide_index=True, width="stretch", column_config={"precision": st.column_config.NumberColumn(format="%.4f"), "recall": st.column_config.NumberColumn(format="%.4f"), "f1": st.column_config.NumberColumn(format="%.4f")})
    long_pd = sub_pd.melt(id_vars=["digit", "support"], value_vars=["precision", "recall", "f1"], var_name="Metric", value_name="Score")
    long_pd["digit"] = long_pd["digit"].astype(str)
    st.altair_chart(
        alt.Chart(long_pd).mark_bar().encode(
            x=alt.X("digit:N", title="Digit"),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[max(0.5, float(long_pd["Score"].min()) - 0.05), 1.005])),
            color="Metric:N",
            xOffset="Metric:N",
            tooltip=["digit", "Metric", alt.Tooltip("Score:Q", format=".4f"), "support"],
        ).properties(height=280),
        width="stretch",
    )
    st.image(str(FIGURES_DIR / "classification" / "per_digit_f1_heatmap.png"), caption="Per-digit F1 heatmap across all 11 classifiers.", width="stretch")

with tabs[3]:
    err_model = st.selectbox("Inspect errors for", options=df_test["model"].tolist(), index=0, key="cc_err_model")
    err_key = df_test[df_test["model"] == err_model].iloc[0]["model_key"]
    sub_cf = df_cf[df_cf["model_key"] == err_key][["rank", "true_digit", "pred_digit", "count", "pct_of_true_digit"]]
    st.markdown(f"**Top most-confused digit pairs — {err_model}**")
    st.dataframe(sub_cf, hide_index=True, width="stretch")

    ed = load_error_examples()
    splits = load_mnist_splits_cache()
    if f"{err_key}_idx" in ed:
        idxs = ed[f"{err_key}_idx"]
        preds = ed[f"{err_key}_pred"]
        trues = ed[f"{err_key}_true"]
        st.caption(f"Total misclassified official test images: **{len(idxs)} / 10,000** (`{100*len(idxs)/10000:.2f}%`). Filter by confused pair below:")
        pair_opts = ["All errors"] + [f"{r.true_digit} → {r.pred_digit} ({r.count})" for r in sub_cf.itertuples()]
        pair_sel = st.selectbox("Confused pair", options=pair_opts, index=0, key="cc_pair_sel")
        if pair_sel != "All errors":
            t_d = int(pair_sel.split(" → ")[0])
            p_d = int(pair_sel.split(" → ")[1].split(" ")[0])
            mask = (trues == t_d) & (preds == p_d)
            idxs_s, trues_s, preds_s = idxs[mask], trues[mask], preds[mask]
        else:
            idxs_s, trues_s, preds_s = idxs, trues, preds
        show_k = min(20, len(idxs_s))
        for rs in range(0, show_k, 10):
            cols = st.columns(10)
            for j in range(10):
                p = rs + j
                if p >= show_k:
                    break
                ti = int(idxs_s[p])
                with cols[j]:
                    st.image(splits["X_test_raw"][ti].reshape(28, 28).astype(np.uint8), caption=f"T:{int(trues_s[p])} P:{int(preds_s[p])}", width="stretch")

with tabs[4]:
    c1, c2 = st.columns(2)
    with c1:
        st.image(str(FIGURES_DIR / "classification" / "roc_curves_macro_ovr.png"), caption="Macro-average One-vs-Rest ROC curves (zoomed).", width="stretch")
    with c2:
        st.image(str(FIGURES_DIR / "classification" / "classical_learning_curves.png"), caption="Classical learning curves (val accuracy vs train size).", width="stretch")
    n1, n2 = st.columns(2)
    with n1:
        st.image(str(FIGURES_DIR / "classification" / "mlp_learning_curve.png"), caption="Best Keras MLP epoch-by-epoch learning curve.", width="stretch")
    with n2:
        st.image(str(FIGURES_DIR / "classification" / "cnn_learning_curve.png"), caption="Best Keras CNN epoch-by-epoch learning curve.", width="stretch")

with tabs[5]:
    st.caption("Complete validation hyperparameter sweep log (`results/classification_tuning_results.csv`). Test set was NOT used in any trial.")
    st.dataframe(df_tune, hide_index=True, width="stretch")
