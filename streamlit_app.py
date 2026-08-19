from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from run_forecast import build_features, load_data


ROOT = Path(__file__).parent
DATA_PATH = ROOT / "price_data.csv"
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="RTM-IEX Price Forecasting", page_icon="⚡", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #0b1220; }
    .hero { padding: 1.5rem 1.8rem; border-radius: 12px; background: #102a43; color: #f5f7f9; margin-bottom: 1.2rem; }
    .hero h1 { color: #f5f7f9; margin: 0; font-size: 2.2rem; }
    .hero p { color: #c9d6e2; margin: .45rem 0 0; font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_project_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    data = load_data(DATA_PATH)
    features, target = build_features(data)
    return data, features, target


@st.cache_resource
def load_project_models() -> tuple[dict, dict, list[str]]:
    required = [MODEL_DIR / "RF.joblib", MODEL_DIR / "XGB.joblib", MODEL_DIR / "metrics.json", MODEL_DIR / "feature_columns.json"]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing model artifacts: {', '.join(missing)}. Run python run_forecast.py once.")
    models = {name: joblib.load(MODEL_DIR / f"{name}.joblib") for name in ("RF", "XGB")}
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    feature_columns = json.loads((MODEL_DIR / "feature_columns.json").read_text(encoding="utf-8"))
    return models, metrics, feature_columns


st.markdown(
    """
    <div class="hero">
        <h1>RTM-IEX Price Forecasting</h1>
        <p>Interactive electricity market price forecasting using Random Forest and XGBoost.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    data, features, target = load_project_data()
    models, metrics, feature_columns = load_project_models()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()
except Exception as error:
    st.error(f"Project data could not be loaded: {error}")
    st.stop()

if list(features.columns) != feature_columns:
    st.error("Feature columns do not match the saved training schema. Retrain with python run_forecast.py.")
    st.stop()

with st.expander("📂 View/Edit Input Data", expanded=False):
    st.caption("Inspect or locally tweak the raw rows. Model predictions continue to use the saved training preprocessing and artifacts.")
    edited_data = st.data_editor(data, use_container_width=True, height=360, num_rows="dynamic", key="raw_price_data")
    st.download_button("Download edited table", edited_data.to_csv(index=False), "price_data_edited.csv", "text/csv", key="download_edited")

usable_dates = data.loc[target.index, ["Date", "TimeblockId"]].copy()
usable_dates["Timestamp"] = usable_dates["Date"] + pd.to_timedelta((usable_dates["TimeblockId"] - 1) * 15, unit="m")

with st.sidebar:
    st.header("Prediction Controls")
    selected_model = st.selectbox("Model", ["XGB", "RF"], format_func=lambda value: "XGBoost" if value == "XGB" else "Random Forest", help="Choose which saved model generates the prediction.")
    selected_date = st.date_input("Historical date", value=usable_dates["Date"].max().date(), help="Select a date available in the historical dataset.")
    available_blocks = usable_dates.loc[usable_dates["Date"].dt.date == selected_date, "TimeblockId"].astype(int).tolist()
    selected_block = st.selectbox("15-minute time block", available_blocks) if available_blocks else None
    predict_clicked = st.button("⚡ Predict selected row", type="primary", use_container_width=True)
    st.caption("This demo replays historical feature rows. It does not claim to be a live market forecast without future exogenous inputs.")

st.info(f"Dataset: {len(data):,} rows | Target: RTM_Price | Engineered inputs: {len(feature_columns)}")

tab_overview, tab_forecast, tab_insights = st.tabs(["📊 Market Overview", "📈 Forecast & Accuracy", "🔎 Market Insights"])

with tab_overview:
    with st.container(border=True):
        st.subheader("Market Overview")
        overview_cols = st.columns(3)
        overview_cols[0].metric("Latest RTM Price", f"₹ {data['RTM_Price'].iloc[-1]:,.2f} / MWh", help="The most recent observed RTM electricity price in the dataset.")
        overview_cols[1].metric("Average RTM Price", f"₹ {data['RTM_Price'].mean():,.2f} / MWh", help="The average observed RTM price across all historical rows.")
        overview_cols[2].metric("Peak RTM Price", f"₹ {data['RTM_Price'].max():,.2f} / MWh", help="The highest observed RTM price in the historical dataset.")
    with st.container(border=True):
        st.subheader("Historical RTM Price")
        overview_chart = go.Figure(go.Scatter(x=usable_dates["Timestamp"], y=target, name="RTM Price", mode="lines"))
        overview_chart.update_layout(height=430, template="plotly_dark", hovermode="x unified", xaxis_title="Time", yaxis_title="RTM Price (₹ / MWh)")
        st.plotly_chart(overview_chart, use_container_width=True)

if predict_clicked and selected_block is not None:
    matches = usable_dates[(usable_dates["Date"].dt.date == selected_date) & (usable_dates["TimeblockId"] == selected_block)]
    if matches.empty:
        st.error("The selected date and time block are not available after preprocessing.")
    else:
        row_index = matches.index[0]
        with st.status("⚡ Running forecast", expanded=True) as status:
            st.write("🔍 Loading cached model")
            model = models[selected_model]
            st.write("🧮 Preparing the saved feature schema")
            prediction = float(model.predict(features.loc[[row_index], feature_columns])[0])
            st.write("✅ Calculating the market-price estimate")
            status.update(label="Forecast complete", state="complete", expanded=False)
        actual = float(target.loc[row_index])
        timestamp = matches.loc[row_index, "Timestamp"]
        st.session_state["prediction"] = {"prediction": prediction, "actual": actual, "timestamp": timestamp, "model": selected_model}
        st.toast("Forecast completed successfully", icon="✅")

with tab_forecast:
    if "prediction" in st.session_state:
        result = st.session_state["prediction"]
        with st.container(border=True):
            st.subheader("Prediction Output")
            col1, col2, col3 = st.columns(3)
            col1.metric("Predicted RTM Price", f"₹ {result['prediction']:,.2f} / MWh", help="The model's estimated electricity price for the selected historical time block.")
            col2.metric("Actual RTM Price", f"₹ {result['actual']:,.2f} / MWh", help="The recorded RTM price used to compare this historical replay.")
            col3.metric("Absolute Difference", f"₹ {abs(result['prediction'] - result['actual']):,.2f}", help="The absolute gap between the model estimate and the recorded price.")
            st.caption(f"{result['model']} | Historical feature replay at {result['timestamp']:%d %b %Y, %H:%M}")
    else:
        st.info("Choose a date and time block in the sidebar, then run a forecast.")

    with st.container(border=True):
        st.subheader("Price Forecast")
        forecast_model = st.selectbox("Forecast result", ["XGB", "RF"], key="forecast_model", format_func=lambda value: "XGBoost" if value == "XGB" else "Random Forest")
        forecast = pd.read_csv(ROOT / f"Forecast_{forecast_model}.csv")
        forecast_dates = usable_dates.iloc[-len(forecast):].copy().reset_index(drop=True)
        forecast["Timestamp"] = forecast_dates["Timestamp"]
        forecast_chart = go.Figure()
        forecast_chart.add_trace(go.Scatter(x=forecast["Timestamp"], y=forecast["Actual RTM Price"], name="Actual", mode="lines+markers"))
        forecast_chart.add_trace(go.Scatter(x=forecast["Timestamp"], y=forecast["Predicted RTM Price"], name="Predicted", mode="lines+markers"))
        forecast_chart.update_layout(height=430, template="plotly_dark", hovermode="x unified", xaxis_title="Time", yaxis_title="RTM Price (₹ / MWh)", legend_title="Series")
        st.plotly_chart(forecast_chart, use_container_width=True)
        st.download_button("Download forecast CSV", forecast.to_csv(index=False), f"Forecast_{forecast_model}.csv", "text/csv")

    with st.container(border=True):
        st.subheader("Model Performance")
        performance = pd.DataFrame(metrics).T.reset_index(names="Model")
        performance["Model"] = performance["Model"].replace({"XGB": "XGBoost", "RF": "Random Forest"})
        performance = performance[["Model", "MAE", "RMSE", "R2"]]
        st.dataframe(performance.style.format({"MAE": "₹ {:.2f}", "RMSE": "₹ {:.2f}", "R2": "{:.3f}"}), use_container_width=True, hide_index=True)

with tab_insights:
    with st.container(border=True):
        st.subheader("Feature Importance")
        insight_model = models[st.session_state.get("prediction", {}).get("model", "XGB")]
        if hasattr(insight_model, "feature_importances_"):
            importance = pd.DataFrame({"Feature": feature_columns, "Importance": insight_model.feature_importances_}).nlargest(20, "Importance").sort_values("Importance")
            importance_chart = go.Figure(go.Bar(x=importance["Importance"], y=importance["Feature"], orientation="h", marker_color="#2f80ed"))
            importance_chart.update_layout(height=600, template="plotly_dark", xaxis_title="Importance", yaxis_title="Feature")
            st.plotly_chart(importance_chart, use_container_width=True)
        else:
            st.warning("This model does not expose native feature importance.")

    with st.container(border=True):
        st.subheader("Historical Data Explorer")
        minimum_date = data["Date"].min().date()
        maximum_date = data["Date"].max().date()
        explorer_dates = st.date_input("Date range", value=(minimum_date, maximum_date), min_value=minimum_date, max_value=maximum_date, key="explorer_dates")
        if isinstance(explorer_dates, tuple) and len(explorer_dates) == 2:
            start_date, end_date = explorer_dates
            history = data[data["Date"].dt.date.between(start_date, end_date)].copy()
        else:
            history = data.copy()
        history["Timestamp"] = history["Date"] + pd.to_timedelta((history["TimeblockId"] - 1) * 15, unit="m")
        history_chart = go.Figure(go.Scatter(x=history["Timestamp"], y=history["RTM_Price"], name="RTM Price", mode="lines"))
        history_chart.update_layout(height=420, template="plotly_dark", hovermode="x unified", xaxis_title="Time", yaxis_title="RTM Price (₹ / MWh)")
        st.plotly_chart(history_chart, use_container_width=True)
        st.download_button("Download historical data", history.to_csv(index=False), "price_data_filtered.csv", "text/csv")

with st.container(border=True):
    st.subheader("💡 Why This Matters")
    st.markdown(
        """
        This is a sample/demo project built to show how ML-driven price forecasting can support real-time market decisions.

        - Anticipate possible price spikes before committing to a market position.
        - Support more informed buy and sell timing on the exchange.
        - Spot relationships between demand, bids, and electricity prices.
        - Compare model estimates with recorded prices to understand forecast confidence.
        """
    )

with st.container(border=True):
    st.subheader("📖 How to Read This Dashboard")
    st.markdown(
        """
        **What this project does**

        The project studies electricity prices from the Indian Energy Exchange (IEX).
        It uses past prices, market bids, demand, time of day, weekdays, weekends,
        and earlier days to estimate the RTM price for a selected 15-minute block.

        **Understanding the figures**

        - **Actual:** The price that was recorded in the historical dataset.
        - **Predicted:** The price estimated by the selected model.
        - **Difference:** The gap between the actual and predicted prices. A smaller gap means a closer estimate.
        - **Price Forecast chart:** Compare the two lines. When they are close, the model followed the market movement well.
        - **Feature Importance:** Shows which inputs influenced the model most. A larger bar means the model relied on that input more often.

        **Understanding the model scores**

        - **MAE:** The average price error, measured in rupees per MWh. Lower is better.
        - **RMSE:** Similar to MAE, but gives extra weight to large mistakes. Lower is better.
        - **R²:** Shows how well the model follows price changes. Closer to 1 is better; a negative value means the model performed poorly for that test period.
        - **RTM Price:** The Real Time Market electricity price for one 15-minute time block.
        - **MWh:** Megawatt-hour, the unit used to measure electricity energy traded or priced in the market.
        """
    )
