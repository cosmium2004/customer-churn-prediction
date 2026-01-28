import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import shap
except Exception:
    shap = None

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_score,
    recall_score,
    f1_score,
)

from src.data_generator import generate_synthetic_data
from src.data_loader import load_csv
from src.data_prep import prepare_features
from src.model import train_ensemble_with_smote
from src.persistence import save_artifacts

st.set_page_config(page_title="Customer Churn Demo", layout="wide")

st.title("Customer Churn Prediction — Demo")

st.sidebar.header("Options")
rows = st.sidebar.slider("Synthetic rows", 500, 20000, 5000, step=500)
churn_rate = st.sidebar.slider("Churn rate", 1, 40, 15)
uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"])

# initialize session state keys
if 'trained' not in st.session_state:
    st.session_state['trained'] = False

if st.sidebar.button("Generate & Train"):
    with st.spinner("Preparing data and training models..."):
        if uploaded is not None:
            try:
                df = load_csv(uploaded)
            except Exception as e:
                st.error(f"Failed to load CSV: {e}")
                st.stop()
        else:
            df = generate_synthetic_data(n_samples=rows, churn_rate=churn_rate / 100.0)

        X_train, X_test, y_train, y_test, numeric_cols, scaler = prepare_features(df)

        # train
        result = train_ensemble_with_smote(X_train, y_train, X_test, y_test)

        # persist into session state so UI interactions don't clear results
        st.session_state['trained'] = True
        st.session_state['df'] = df
        st.session_state['X_train'] = X_train
        st.session_state['X_test'] = X_test
        st.session_state['y_train'] = y_train
        st.session_state['y_test'] = y_test
        st.session_state['result'] = result
        st.session_state['scaler'] = scaler
        st.success(f"Training complete — accuracy: {result['accuracy']:.3f}")

if not st.session_state.get('trained'):
    st.info("Use the sidebar and click **Generate & Train** to run the demo. You may upload a CSV to use your own data.")
else:
    # load from session state
    df = st.session_state['df']
    X_train = st.session_state['X_train']
    X_test = st.session_state['X_test']
    y_test = st.session_state['y_test']
    result = st.session_state['result']
    scaler = st.session_state.get('scaler')

    # compact layout: sample, threshold/metrics, and three small visualizations side-by-side
    st.subheader("Data sample")
    st.dataframe(df.sample(min(8, len(df))))

    # variable distribution selector
    st.subheader("Variable distributions")
    all_vars = df.columns.drop("churn").tolist()
    default_vars = [v for v in ["monthly_charges", "tenure", "customer_service_calls", "data_usage"] if v in all_vars]
    chosen = st.multiselect("Choose variables to display", all_vars, default=default_vars)
    if chosen:
        # compact grid of distributions
        n = len(chosen)
        cols_per_row = 3
        rows = (n + cols_per_row - 1) // cols_per_row
        idx = 0
        for r in range(rows):
            row_cols = st.columns(cols_per_row)
            for c in range(cols_per_row):
                if idx >= n:
                    break
                var = chosen[idx]
                with row_cols[c]:
                    st.caption(var)
                    fig, ax = plt.subplots(figsize=(3, 2.2))
                    if pd.api.types.is_numeric_dtype(df[var]):
                        sns.histplot(x=df[var].dropna(), kde=True, ax=ax, color="#1976D2")
                        ax.set_ylabel("")
                    else:
                        vc = df[var].value_counts()
                        sns.barplot(x=vc.index.astype(str), y=vc.values, ax=ax, palette="Blues")
                        ax.set_ylabel("")
                        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
                    st.pyplot(fig)
                idx += 1

    st.subheader("Model performance & Risk Scoring")
    threshold = st.slider("Prediction threshold", 0.0, 1.0, 0.5, 0.01)
    proba = result["probabilities"]
    preds_threshold = (proba >= threshold).astype(int)

    precision = precision_score(y_test, preds_threshold)
    recall = recall_score(y_test, preds_threshold)
    f1 = f1_score(y_test, preds_threshold)

    mcol1, mcol2, mcol3 = st.columns(3)
    mcol1.metric("Precision", f"{precision:.3f}")
    mcol2.metric("Recall", f"{recall:.3f}")
    mcol3.metric("F1 Score", f"{f1:.3f}")

    counts = df.churn.value_counts()
    col_a, col_b, col_c = st.columns([1, 1, 1])

    with col_a:
        st.caption("Churn distribution")
        fig1, ax1 = plt.subplots(figsize=(3, 3))
        ax1.pie(counts, labels=[f"Stay ({counts.get(0,0)})", f"Churn ({counts.get(1,0)})"], autopct="%1.1f%%", startangle=90, colors=["#4CAF50", "#F44336"])
        ax1.axis("equal")
        st.pyplot(fig1)

    with col_b:
        st.caption("ROC Curve")
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        fig2, ax2 = plt.subplots(figsize=(4, 3))
        ax2.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
        ax2.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax2.set_xlabel("FPR")
        ax2.set_ylabel("TPR")
        ax2.legend(loc="lower right")
        st.pyplot(fig2)

    with col_c:
        st.caption("Confusion Matrix")
        cm = confusion_matrix(y_test, preds_threshold)
        fig3, ax3 = plt.subplots(figsize=(3.5, 3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax3, cbar=False)
        ax3.set_xlabel("Predicted")
        ax3.set_ylabel("Actual")
        ax3.set_xticklabels(["Stay", "Churn"])
        ax3.set_yticklabels(["Stay", "Churn"], rotation=0)
        st.pyplot(fig3)

    # feature importances and risk table side-by-side
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Top Feature Importances")
        fi = result["feature_importances"]
        cols = X_train.columns.tolist()
        fi_df = pd.Series(fi, index=cols).sort_values(ascending=True)
        fig4, ax4 = plt.subplots(figsize=(5, min(4, len(fi_df) * 0.4)))
        fi_df.tail(8).plot(kind="barh", ax=ax4, color="#1976D2")
        ax4.set_xlabel("Importance")
        ax4.set_ylabel("")
        st.pyplot(fig4)

    with right:
        st.subheader("Risk scoring (sample)")
        sample_idx = np.arange(min(30, len(proba)))
        out_df = X_test.reset_index(drop=True).loc[sample_idx].copy()
        out_df["risk_score"] = (proba * 100).round(2)[: len(out_df)]
        out_df["predicted_churn"] = (preds_threshold[: len(out_df)])
        st.dataframe(out_df)
        csv = out_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download risk-scored sample CSV", csv, file_name="risk_scores_sample.csv", mime="text/csv")

    st.markdown("---")
    st.write("Classification report:")
    st.json(result["report"])

    # SHAP explainability and export
    if shap is None:
        st.info("Install `shap` to enable explainability (added to requirements).")
    else:
        with st.expander("SHAP explanations and export"):
            model_for_shap = result.get("rf") or result.get("gb")
            if model_for_shap is None:
                st.warning("No model available for SHAP explanations.")
            else:
                X_for_shap = X_test.copy().reset_index(drop=True)
                sv = None
                # Try modern API first
                try:
                    expl = shap.Explainer(model_for_shap, X_for_shap)
                    sh = expl(X_for_shap)
                    sv = sh.values
                    if sv is not None and sv.ndim == 3:
                        # pick the positive class explanation when present
                        sv = sv[:, 1, :]
                except Exception:
                    try:
                        expl = shap.TreeExplainer(model_for_shap)
                        shv = expl.shap_values(X_for_shap)
                        if isinstance(shv, list) and len(shv) > 1:
                            sv = np.array(shv)[1]
                        else:
                            sv = np.array(shv)
                    except Exception as e:
                        st.error(f"SHAP computation failed: {e}")
                        sv = None

                if sv is None:
                    st.warning("Unable to compute SHAP values for this model/data.")
                else:
                    # mean absolute SHAP importance
                    mean_abs = np.abs(sv).mean(axis=0)
                    shap_df = pd.DataFrame(sv, columns=X_for_shap.columns)
                    shap_imp = pd.Series(mean_abs, index=X_for_shap.columns).sort_values(ascending=True)
                    fig_shap, ax_shap = plt.subplots(figsize=(5, min(4, len(shap_imp) * 0.3)))
                    shap_imp.tail(12).plot(kind="barh", ax=ax_shap, color="#1976D2")
                    ax_shap.set_xlabel("Mean |SHAP value|")
                    st.pyplot(fig_shap)

                    st.caption("Per-customer SHAP values (sample)")
                    # reuse previously computed sample_idx if present, otherwise take top 30
                    if 'sample_idx' not in locals():
                        sample_idx = np.arange(min(30, len(proba)))

                    sample_shap = shap_df.loc[sample_idx].copy()
                    sample_shap["risk_score"] = (proba * 100).round(2)[: len(sample_shap)]
                    sample_shap["predicted_churn"] = preds_threshold[: len(sample_shap)]
                    st.dataframe(sample_shap)

                    # export CSV and JSON
                    csv_shap = sample_shap.to_csv(index=False).encode("utf-8")
                    st.download_button("Download SHAP CSV", csv_shap, file_name="shap_values_sample.csv", mime="text/csv")
                    json_shap = sample_shap.to_json(orient="records")
                    st.download_button("Download SHAP JSON", json_shap, file_name="shap_values_sample.json", mime="application/json")

    # Save artifacts
    if st.button("Save artifacts (models + scaler)"):
        models = {"rf": result["rf"], "gb": result["gb"]}
        out = save_artifacts("artifacts", models=models, scaler=scaler, feature_cols=X_train.columns.tolist())
        st.success(f"Artifacts saved: {out}")
# end of app
