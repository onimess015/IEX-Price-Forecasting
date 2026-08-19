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
    .stApp { background: #f5f7f9; }
    .hero { padding: 1.5rem 1.8rem; border-radius: 12px; background: #102a43; color: #f5f7f9; margin-bottom: 1.2rem; }
    .hero h1 { color: #f5f7f9; margin: 0; font-size: 2.2rem; }
    .hero p { color: #c9d6e2; margin: .45rem 0 0; font-size: 1rem; }
    .metric-card { background: white; border: 1px solid #d9e2ec; border-radius: 10px; padding: 1rem; }
    .metric-label { color: #627d98; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; }
    .metric-value { color: #102a43; font-size: 1.65rem; font-weight: 700; }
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
        <p>Interactive demonstration of Random Forest and XGBoost models trained on Indian Real Time Market data.</p>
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
    st.error("Feature columns do not match the saved training schema. Retrain the artifacts with python run_forecast.py.")
    st.stop()

usable_dates = data.loc[target.index, ["Date", "TimeblockId"]].copy()
usable_dates["Timestamp"] = usable_dates["Date"] + pd.to_timedelta((usable_dates["TimeblockId"] - 1) * 15, unit="m")

with st.sidebar:
    st.header("Prediction Controls")
    selected_model = st.selectbox("Model", ["XGB", "RF"], format_func=lambda value: "XGBoost" if value == "XGB" else "Random Forest")
    selected_date = st.date_input("Historical date", value=usable_dates["Date"].max().date())
    available_blocks = usable_dates.loc[usable_dates["Date"].dt.date == selected_date, "TimeblockId"].astype(int).tolist()
    if not available_blocks:
        st.warning("No usable feature row exists for this date.")
        selected_block = None
    else:
        selected_block = st.selectbox("15-minute time block", available_blocks)
    predict_clicked = st.button("Predict selected row", type="primary", use_container_width=True)
    st.caption("The current training pipeline supports historical feature replay. It does not contain future exogenous inputs for a live forecast.")

st.info(f"Dataset: {len(data):,} rows | Target: RTM_Price | Engineered inputs: {len(feature_columns)}")

if predict_clicked and selected_block is not None:
    matches = usable_dates[(usable_dates["Date"].dt.date == selected_date) & (usable_dates["TimeblockId"] == selected_block)]
    if matches.empty:
        st.error("The selected date and time block are not available after preprocessing.")
    else:
        row_index = matches.index[0]
        model = models[selected_model]
        try:
            prediction = float(model.predict(features.loc[[row_index], feature_columns])[0])
            actual = float(target.loc[row_index])
            timestamp = matches.loc[row_index, "Timestamp"]
            st.session_state["prediction"] = {"prediction": prediction, "actual": actual, "timestamp": timestamp, "model": selected_model}
        except Exception as error:
            st.error(f"Prediction failed: {error}")

if "prediction" in st.session_state:
    result = st.session_state["prediction"]
    st.subheader("Prediction Output")
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted RTM Price", f"₹ {result['prediction']:,.2f} / MWh")
    col2.metric("Actual RTM Price", f"₹ {result['actual']:,.2f} / MWh")
    col3.metric("Absolute Difference", f"₹ {abs(result['prediction'] - result['actual']):,.2f}")
    st.caption(f"{result['model']} | Historical feature replay at {result['timestamp']:%d %b %Y, %H:%M}")

st.divider()
st.subheader("Price Forecast")
forecast_model = st.selectbox("Forecast result", ["XGB", "RF"], key="forecast_model", format_func=lambda value: "XGBoost" if value == "XGB" else "Random Forest")
forecast_path = ROOT / f"Forecast_{forecast_model}.csv"
forecast = pd.read_csv(forecast_path)
forecast_dates = usable_dates.iloc[-len(forecast):].copy().reset_index(drop=True)
forecast["Timestamp"] = forecast_dates["Timestamp"]

figure = go.Figure()
figure.add_trace(go.Scatter(x=forecast["Timestamp"], y=forecast["Actual RTM Price"], name="Actual", mode="lines+markers"))
figure.add_trace(go.Scatter(x=forecast["Timestamp"], y=forecast["Predicted RTM Price"], name="Predicted", mode="lines+markers"))
figure.update_layout(height=430, hovermode="x unified", xaxis_title="Time", yaxis_title="RTM Price (₹ / MWh)", legend_title="Series")
st.plotly_chart(figure, use_container_width=True)
st.download_button("Download forecast CSV", forecast.to_csv(index=False), f"Forecast_{forecast_model}.csv", "text/csv")

st.subheader("Model Performance")
performance = pd.DataFrame(metrics).T.reset_index(names="Model")
performance["Model"] = performance["Model"].replace({"XGB": "XGBoost", "RF": "Random Forest"})
performance = performance[["Model", "MAE", "RMSE", "R2"]]
st.dataframe(performance.style.format({"MAE": "₹ {:.2f}", "RMSE": "₹ {:.2f}", "R2": "{:.3f}"}), use_container_width=True, hide_index=True)

st.subheader("Feature Importance")
model = models[forecast_model]
if hasattr(model, "feature_importances_"):
    importance = pd.DataFrame({"Feature": feature_columns, "Importance": model.feature_importances_}).nlargest(20, "Importance").sort_values("Importance")
    importance_figure = go.Figure(go.Bar(x=importance["Importance"], y=importance["Feature"], orientation="h", marker_color="#2f80ed"))
    importance_figure.update_layout(height=600, xaxis_title="Importance", yaxis_title="Feature")
    st.plotly_chart(importance_figure, use_container_width=True)
else:
    st.warning("This model does not expose native feature importance.")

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
history_figure = go.Figure(go.Scatter(x=history["Timestamp"], y=history["RTM_Price"], name="RTM Price", mode="lines"))
history_figure.update_layout(height=420, hovermode="x unified", xaxis_title="Time", yaxis_title="RTM Price (₹ / MWh)")
st.plotly_chart(history_figure, use_container_width=True)
st.download_button("Download historical data", history.to_csv(index=False), "price_data_filtered.csv", "text/csv")
