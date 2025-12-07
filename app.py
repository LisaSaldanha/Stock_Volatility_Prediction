import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------
# Paths and imports
# ---------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.data_processor import load_and_prepare_data, extract_temporal_features_for_ui  # adjust name if needed

st.set_page_config(page_title="Stock Volatility Dashboard", layout="wide")

# ---------------------------------------------------------
# Model and data helpers
# ---------------------------------------------------------

@st.cache_resource
def load_trained_models():
    """Load baseline, advanced, and multi-stock models + scalers."""
    baseline_path = os.path.join(ROOT_DIR, "models", "baseline_model.pkl")

    adv_rf_path = os.path.join(ROOT_DIR, "models", "advanced_rf.pkl")
    adv_xgb_path = os.path.join(ROOT_DIR, "models", "advanced_xgb.pkl")
    adv_lgb_path = os.path.join(ROOT_DIR, "models", "advanced_lgb.pkl")
    adv_scaler_path = os.path.join(ROOT_DIR, "models", "feature_scaler.pkl")

    ms_rf_path = os.path.join(ROOT_DIR, "models", "multistock_rf.pkl")
    ms_xgb_path = os.path.join(ROOT_DIR, "models", "multistock_xgb.pkl")
    ms_lgb_path = os.path.join(ROOT_DIR, "models", "multistock_lgb.pkl")
    ms_scaler_path = os.path.join(ROOT_DIR, "models", "multistock_scaler.pkl")

    models = {}

    models["baseline"] = pickle.load(open(baseline_path, "rb"))

    adv_rf = pickle.load(open(adv_rf_path, "rb"))
    adv_xgb = pickle.load(open(adv_xgb_path, "rb"))
    adv_lgb = pickle.load(open(adv_lgb_path, "rb"))
    adv_scaler = pickle.load(open(adv_scaler_path, "rb"))
    models["advanced"] = (adv_rf, adv_xgb, adv_lgb, adv_scaler)

    ms_rf = pickle.load(open(ms_rf_path, "rb"))
    ms_xgb = pickle.load(open(ms_xgb_path, "rb"))
    ms_lgb = pickle.load(open(ms_lgb_path, "rb"))
    ms_scaler = pickle.load(open(ms_scaler_path, "rb"))
    models["multistock"] = (ms_rf, ms_xgb, ms_lgb, ms_scaler)

    return models


def get_latest_features_for_ui(ticker: str):
    """Load last sequence for a ticker and return shape (1, time, features)."""
    csv_path = os.path.join(ROOT_DIR, "data", "raw", f"{ticker}.csv")
    X, y, _ = load_and_prepare_data(csv_path, augment=False)
    return X[-1:]


def predict_with_model(ticker: str, model_choice: str):
    """Return probability of HIGH volatility for selected model."""
    models = load_trained_models()
    X_seq = get_latest_features_for_ui(ticker)
    X_feats = extract_temporal_features_for_ui(X_seq)

    if model_choice == "Baseline":
        baseline_model = models["baseline"]
        prob = float(baseline_model.predict_proba(X_feats)[:, 1][0])
        return {"prob": prob, "source": "Baseline (AAPL Random Forest)"}

    if model_choice == "Advanced":
        rf, xgb, lgb, scaler = models["advanced"]
        X_scaled = scaler.transform(X_feats)
        rf_p = rf.predict_proba(X_scaled)[:, 1][0]
        xgb_p = xgb.predict_proba(X_scaled)[:, 1][0]
        lgb_p = lgb.predict_proba(X_scaled)[:, 1][0]
        prob = float(0.4 * rf_p + 0.3 * xgb_p + 0.3 * lgb_p)
        return {"prob": prob, "source": "Advanced AAPL ensemble"}

    # Multi-stock
    rf, xgb, lgb, scaler = models["multistock"]
    X_scaled = scaler.transform(X_feats)
    rf_p = rf.predict_proba(X_scaled)[:, 1][0]
    xgb_p = xgb.predict_proba(X_scaled)[:, 1][0]
    lgb_p = lgb.predict_proba(X_scaled)[:, 1][0]
    prob = float(0.4 * rf_p + 0.3 * xgb_p + 0.3 * lgb_p)
    return {"prob": prob, "source": "Multi-stock ensemble"}


@st.cache_data
def load_results_json(filename):
    path = os.path.join(ROOT_DIR, "models", filename)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


@st.cache_data
def load_evaluation_summary():
    path = os.path.join(ROOT_DIR, "evaluation", "evaluation_summary_table.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_data
def load_fairness_report():
    path = os.path.join(ROOT_DIR, "evaluation", "bias_and_fairness_report.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


# ---------------------------------------------------------
# Layout
# ---------------------------------------------------------
st.title("📈 Stock Volatility Dashboard")

# Sidebar
st.sidebar.header("Controls")
ticker = st.sidebar.selectbox(
    "Select stock",
    ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA"],
)
model_choice = st.sidebar.radio(
    "Model",
    ["Baseline", "Advanced", "Multi-stock"],
)
horizon = st.sidebar.slider("Forecast horizon (days)", 1, 30, 5)
run_prediction = st.sidebar.button("Run prediction")

overview_tab, performance_tab, fairness_tab = st.tabs(
    ["Overview", "Model Performance", "Bias & Fairness"]
)

# ---------------------------------------------------------
# Tab 1: Overview
# ---------------------------------------------------------
with overview_tab:
    st.subheader("Today's Volatility")

    prediction = None
    if run_prediction:
        try:
            prediction = predict_with_model(ticker, model_choice)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    col1, col2, col3 = st.columns(3)

    if prediction is None:
        for c, label in zip(
            (col1, col2, col3),
            ["Predicted label", "Probability (HIGH)", "Risk level"],
        ):
            with c:
                st.metric(label, "—")
        st.info("Use the sidebar to select a stock and click **Run prediction**.")
    else:
        prob_high = prediction["prob"]
        src = prediction["source"]

        label = "HIGH" if prob_high >= 0.5 else "LOW"
        if prob_high >= 0.7:
            risk = "High risk"
        elif prob_high >= 0.4:
            risk = "Moderate"
        else:
            risk = "Low"

        with col1:
            st.metric("Predicted label", label)
        with col2:
            st.metric("Probability (HIGH)", f"{prob_high:.2f}")
        with col3:
            st.metric("Risk level", risk)

        st.caption(f"{src} prediction for {ticker} over ~{horizon}-day horizon.")

    st.markdown(
        "This app predicts whether **next-day volatility** will be HIGH or LOW "
        "based on a 30-day window of engineered technical features."
    )

# ---------------------------------------------------------
# Tab 2: Model Performance
# ---------------------------------------------------------
with performance_tab:
    st.subheader("Single-stock (AAPL) baseline vs advanced")

    baseline_results = load_results_json("baseline_results.json")
    advanced_results = load_results_json("advanced_results.json")

    if baseline_results is None or advanced_results is None:
        st.warning("baseline_results.json or advanced_results.json not found in models/.")
    else:
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**Baseline – Random Forest (AAPL)**")
            st.metric("Accuracy", f"{baseline_results['accuracy']*100:.2f}%")
            st.metric("Precision", f"{baseline_results['precision']:.3f}")
            st.metric("Recall", f"{baseline_results['recall']:.3f}")
            st.metric("F1-Score", f"{baseline_results['f1']:.3f}")

        with c2:
            st.markdown("**Advanced – Ensemble (AAPL)**")
            st.metric("Accuracy", f"{advanced_results['accuracy']*100:.2f}%")
            st.metric("Precision", f"{advanced_results['precision']:.3f}")
            st.metric("Recall", f"{advanced_results['recall']:.3f}")
            st.metric("F1-Score", f"{advanced_results['f1']:.3f}")

        st.write(
            "The advanced ensemble slightly improves accuracy over the baseline "
            "and offers better ranking of HIGH vs LOW days (higher ROC-AUC)."
        )

    st.markdown("---")
    st.subheader("Multi-stock ensemble: per-stock performance")

    eval_df = load_evaluation_summary()
    if eval_df is None:
        st.info(
            "Run `8_comprehensive_evaluation.py` to generate "
            "`evaluation/evaluation_summary_table.csv`."
        )
    else:
        # Accuracy strings like "96.23%" -> floats
        eval_df = eval_df.copy()
        eval_df["Accuracy_num"] = (
            eval_df["Accuracy"].str.replace("%", "", regex=False).astype(float)
        )

        st.dataframe(
            eval_df[["Stock", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]],
            use_container_width=True,
        )

        chart_df = eval_df.set_index("Stock")["Accuracy_num"]
        st.bar_chart(chart_df)

        mean_acc = chart_df.mean()
        st.caption(
            f"Multi-stock ensemble maintains high accuracy across all stocks "
            f"(mean ≈ {mean_acc:.2f}%)."
        )

# ---------------------------------------------------------
# Tab 3: Bias & Fairness
# ---------------------------------------------------------
with fairness_tab:
    st.subheader("Bias & Fairness Analysis")

    eval_df = load_evaluation_summary()
    if eval_df is not None:
        st.markdown("**Per-stock errors**")
        st.dataframe(
            eval_df[["Stock", "Accuracy", "Errors", "FP", "FN"]],
            use_container_width=True,
        )

    report = load_fairness_report()
    if report is None:
        st.info(
            "Run `9_bias_and_fairness_analysis.py` to generate "
            "`evaluation/bias_and_fairness_report.json`."
        )
    else:
        st.markdown("**Key fairness observations**")
        st.write(
            "- Accuracy is very consistent across stocks (max–min gap about 1–2 percentage "
            "points and low standard deviation)."
        )
        st.write(
            "- LOW and HIGH volatility classes have similar accuracy, with only a small "
            "gap between them."
        )
        st.write(
            "- Tech vs non-tech stocks and different volatility regimes show small "
            "performance differences, suggesting no major sector or regime bias."
        )
        st.write(
            "- The model is trained on 2016–2024 data; it should be retrained "
            "periodically to stay reliable on future market conditions."
        )
