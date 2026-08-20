import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from run_forecast import build_features, load_data


ROOT = Path(__file__).parent
DATA_PATH = ROOT / "price_data.csv"
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="IEX RTM Price Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern dark palette
st.markdown(
    """
    <style>
    .stApp { background: #0b1220; color: #e2e8f0; }
    .hero {
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #102a43 0%, #1e3a5f 100%);
        color: #f8fafc;
        margin-bottom: 1.2rem;
        border: 1px solid #243b53;
    }
    .hero h1 { color: #f8fafc; margin: 0; font-size: 2.1rem; font-weight: 700; }
    .hero p { color: #9fb3c8; margin: 0.4rem 0 0; font-size: 0.98rem; }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        background: #1e3a5f;
        color: #62b0e8;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_project_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load preprocessed market data and lag features."""
    if not DATA_PATH.exists():
        raise FileNotFoundError("price_data.csv not found in the workspace root.")
    data = load_data(DATA_PATH, verbose=False)
    features, target = build_features(data)
    return data, features, target


@st.cache_resource
def load_project_models() -> tuple[dict, dict, list[str]]:
    """Load model artifacts, schema, and metrics."""
    required = [
        MODEL_DIR / "RF.joblib",
        MODEL_DIR / "metrics.json",
        MODEL_DIR / "feature_columns.json",
    ]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts: {', '.join(missing)}. Run 'python run_forecast.py' first."
        )

    # Load RF
    rf_model = joblib.load(MODEL_DIR / "RF.joblib")

    # Load XGB via native .ubj format if available, fallback to joblib
    xgb_model = XGBRegressor()
    if (MODEL_DIR / "XGB.ubj").exists():
        xgb_model.load_model(MODEL_DIR / "XGB.ubj")
    elif (MODEL_DIR / "XGB.joblib").exists():
        xgb_model = joblib.load(MODEL_DIR / "XGB.joblib")
    else:
        raise FileNotFoundError("Missing XGBoost model artifact (XGB.ubj or XGB.joblib).")

    models = {"RF": rf_model, "XGB": xgb_model}
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    feature_columns = json.loads((MODEL_DIR / "feature_columns.json").read_text(encoding="utf-8"))

    return models, metrics, feature_columns


st.markdown(
    """
    <div class="hero">
        <h1>⚡ IEX RTM Price Forecasting</h1>
        <p>
            <span class="badge">Bagging vs Boosting</span>
            <span class="badge">Indian Energy Exchange (15-min blocks)</span>
            <span class="badge">Chronological & Walk-Forward Validation</span>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load data and artifacts
try:
    data, features, target = load_project_data()
    models, metrics, feature_columns = load_project_models()
except FileNotFoundError as error:
    st.error(f"⚠️ {error}")
    st.stop()
except Exception as error:
    st.error(f"⚠️ Project data could not be loaded: {error}")
    st.stop()

# Schema consistency check
if list(features.columns) != feature_columns:
    st.error("⚠️ Feature schema changed. Please run 'python run_forecast.py' to update saved artifacts.")
    st.stop()

# Align usable dates
usable_dates = data.loc[target.index, ["Date", "TimeblockId"]].copy()
usable_dates["Timestamp"] = usable_dates["Date"] + pd.to_timedelta(
    (usable_dates["TimeblockId"] - 1) * 15, unit="m"
)

# Option A: Read-only Data Viewer
with st.expander("📂 View Input Data", expanded=False):
    st.caption("Inspect the historical 15-minute IEX market dataset used for feature construction.")
    st.dataframe(data, width="stretch", height=320)
    st.download_button(
        "📥 Download Raw Dataset (CSV)",
        data.to_csv(index=False),
        "price_data.csv",
        "text/csv",
        key="download_raw_csv",
    )

# Sidebar Controls with bounded dates
min_historical_date = data["Date"].min().date()
max_historical_date = data["Date"].max().date()

with st.sidebar:
    st.header("⚙️ Forecast Replay Controls")
    model_choice = st.selectbox(
        "Model",
        ["XGB", "RF", "Baseline"],
        format_func=lambda v: {
            "XGB": "XGBoost (Boosting)",
            "RF": "Random Forest (Bagging)",
            "Baseline": "Naive Baseline (Previous-Day Same-Block)",
        }[v],
        help="Select the forecasting model to inspect.",
    )

    selected_date = st.date_input(
        "Historical Date",
        value=max_historical_date,
        min_value=min_historical_date,
        max_value=max_historical_date,
        help="Select a date available in the historical dataset.",
    )

    available_blocks = (
        usable_dates.loc[usable_dates["Date"].dt.date == selected_date, "TimeblockId"]
        .astype(int)
        .tolist()
    )

    if not available_blocks:
        st.warning(
            "⚠️ No usable feature row exists for this date (it may fall within the first 7 days, "
            "which are reserved for lag-feature warm-up)."
        )
        selected_block = None
    else:
        selected_block = st.selectbox(
            "15-Minute Time Block (1-96)",
            available_blocks,
            index=min(47, len(available_blocks) - 1),
        )

    st.caption(
        "ℹ️ **Historical Replay**: Reconstructs single-block inference using historical "
        "and Day-Ahead market signals available at gate closure."
    )

# 5 Main Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Market Overview",
        "📈 Forecast Lab",
        "🏆 Model Performance",
        "🔎 Market Drivers",
        "⚠️ Spike & Error Analysis",
    ]
)

# ---------------------------------------------------------
# TAB 1: MARKET OVERVIEW
# ---------------------------------------------------------
with tab1:
    with st.container(border=True):
        st.subheader("IEX Real-Time Market (RTM) Key Metrics")
        kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
        latest_price = data["RTM_Price"].iloc[-1]
        avg_price = data["RTM_Price"].mean()
        peak_price = data["RTM_Price"].max()
        avg_demand = data["Demand"].mean()
        avg_dam = data["DAM_Price"].mean()

        kpi1.metric("Latest RTM Price", f"₹ {latest_price:,.2f} / MWh")
        kpi2.metric("Mean RTM Price", f"₹ {avg_price:,.2f} / MWh")
        kpi3.metric("Peak RTM Price", f"₹ {peak_price:,.2f} / MWh")
        kpi4.metric("Mean Grid Demand", f"{avg_demand:,.0f} MW")
        kpi5.metric("Mean DAM Price", f"₹ {avg_dam:,.2f} / MWh")

    col_ts, col_rel = st.columns([3, 2])
    with col_ts:
        with st.container(border=True):
            st.subheader("Historical Price Timeline (RTM vs DAM)")
            full_ts = data.copy()
            full_ts["Timestamp"] = full_ts["Date"] + pd.to_timedelta((full_ts["TimeblockId"] - 1) * 15, unit="m")
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(x=full_ts["Timestamp"], y=full_ts["RTM_Price"], name="RTM Price", line=dict(color="#2f80ed", width=1.5)))
            fig_ts.add_trace(go.Scatter(x=full_ts["Timestamp"], y=full_ts["DAM_Price"], name="DAM Price", line=dict(color="#f59e0b", width=1.2, dash="dot")))
            fig_ts.update_layout(
                height=380,
                template="plotly_dark",
                hovermode="x unified",
                xaxis_title="Time",
                yaxis_title="Price (₹ / MWh)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=30, b=20),
            )
            st.plotly_chart(fig_ts, width="stretch")

    with col_rel:
        with st.container(border=True):
            st.subheader("Demand vs RTM Price")
            fig_scatter = px.scatter(
                data.sample(min(2000, len(data)), random_state=42),
                x="Demand",
                y="RTM_Price",
                color="DAM_Price",
                color_continuous_scale="Viridis",
                labels={"Demand": "Demand (MW)", "RTM_Price": "RTM Price (₹/MWh)", "DAM_Price": "DAM (₹/MWh)"},
                template="plotly_dark",
            )
            fig_scatter.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_scatter, width="stretch")

# ---------------------------------------------------------
# TAB 2: FORECAST LAB
# ---------------------------------------------------------
with tab2:
    selected_matches = (
        usable_dates[
            (usable_dates["Date"].dt.date == selected_date)
            & (usable_dates["TimeblockId"] == selected_block)
        ]
        if selected_block is not None
        else pd.DataFrame()
    )

    if selected_matches.empty:
        st.warning("Please select a valid historical date and 15-minute time block in the sidebar.")
    else:
        row_idx = selected_matches.index[0]
        actual_val = float(target.loc[row_idx])
        timestamp_val = selected_matches.loc[row_idx, "Timestamp"]

        # Predict selected block
        if model_choice == "Baseline":
            pred_val = float(features.loc[row_idx, "RTM_Price_PD"])
            model_name = "Naive Baseline (Previous-Day Same-Block)"
        else:
            model_obj = models[model_choice]
            pred_val = float(model_obj.predict(features.loc[[row_idx], feature_columns])[0])
            model_name = "XGBoost" if model_choice == "XGB" else "Random Forest"

        diff_val = pred_val - actual_val
        abs_err = abs(diff_val)
        pct_err = (abs_err / max(actual_val, 1e-6)) * 100

        with st.container(border=True):
            st.subheader("🎯 Single-Block Forecast Replay")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Predicted RTM Price", f"₹ {pred_val:,.2f} / MWh")
            c2.metric("Actual RTM Price", f"₹ {actual_val:,.2f} / MWh")
            c3.metric("Error (Pred - Actual)", f"₹ {diff_val:+,.2f} / MWh")
            c4.metric("Absolute % Error", f"{pct_err:.2f}%")
            st.caption(f"**Model**: {model_name} | **Timestamp**: {timestamp_val:%d %b %Y, %H:%M} (Block {selected_block})")

    # Full 96-block daily curve for the selected date
    day_indices = usable_dates[usable_dates["Date"].dt.date == selected_date].index
    if len(day_indices) > 0:
        day_features = features.loc[day_indices, feature_columns]
        day_actual = target.loc[day_indices].to_numpy()
        day_time = usable_dates.loc[day_indices, "Timestamp"]

        if model_choice == "Baseline":
            day_pred = features.loc[day_indices, "RTM_Price_PD"].to_numpy()
        else:
            day_pred = models[model_choice].predict(day_features)

        with st.container(border=True):
            st.subheader(f"Intraday 96-Block Profile ({selected_date:%d %B %Y})")
            fig_day = go.Figure()
            fig_day.add_trace(go.Scatter(x=day_time, y=day_actual, name="Actual Price", mode="lines+markers", line=dict(color="#10b981", width=2)))
            fig_day.add_trace(go.Scatter(x=day_time, y=day_pred, name=f"Predicted ({model_choice})", mode="lines+markers", line=dict(color="#3b82f6", width=2, dash="dash")))
            fig_day.update_layout(
                height=400,
                template="plotly_dark",
                hovermode="x unified",
                xaxis_title="Time of Day (15-min intervals)",
                yaxis_title="RTM Price (₹ / MWh)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=20, r=20, t=30, b=20),
            )
            st.plotly_chart(fig_day, width="stretch")

            day_mae = float(np.mean(np.abs(day_actual - day_pred)))
            day_rmse = float(np.sqrt(np.mean((day_actual - day_pred) ** 2)))
            st.caption(f"📊 **Day Performance ({selected_date})**: MAE = ₹ {day_mae:.2f} / MWh | RMSE = ₹ {day_rmse:.2f} / MWh")

# ---------------------------------------------------------
# TAB 3: MODEL PERFORMANCE & BENCHMARKS
# ---------------------------------------------------------
with tab3:
    with st.container(border=True):
        st.subheader("Model Evaluation on Chronological Holdout (Final 96 Blocks / Jan 19, 2021)")
        st.caption("Standard holdout evaluation comparing Bagging (RF) and Boosting (XGB) against the Naive Persistence Baseline.")

        perf_rows = []
        for m_key, m_name in [
            ("Baseline", "Naive Baseline (Previous-Day Same-Block)"),
            ("RF", "Random Forest (Bagging)"),
            ("XGB", "XGBoost (Boosting)"),
        ]:
            if m_key in metrics:
                row = {
                    "Model": m_name,
                    "MAE (₹/MWh)": metrics[m_key]["MAE"],
                    "RMSE (₹/MWh)": metrics[m_key]["RMSE"],
                    "MAPE (%)": metrics[m_key]["MAPE"],
                    "R² Score": metrics[m_key]["R2"],
                }
                perf_rows.append(row)

        perf_df = pd.DataFrame(perf_rows)
        st.dataframe(
            perf_df.style.format({
                "MAE (₹/MWh)": "₹ {:.2f}",
                "RMSE (₹/MWh)": "₹ {:.2f}",
                "MAPE (%)": "{:.2f}%",
                "R² Score": "{:.3f}",
            }),
            width="stretch",
            hide_index=True,
        )

    # Multi-day Walk-Forward Summary & Distribution Table
    if "daily" in metrics and len(metrics["daily"]) > 0:
        with st.container(border=True):
            st.subheader(f"Multi-Day Walk-Forward Evaluation ({len(metrics['daily'])} Test Days)")
            st.caption("Rolling out-of-sample backtest across consecutive days with varied market volatility.")

            daily_df = []
            for d in metrics["daily"]:
                daily_df.append({
                    "Date": d["date"],
                    "Baseline MAE (₹)": d["Baseline"]["MAE"],
                    "RF MAE (₹)": d["RF"]["MAE"],
                    "XGBoost MAE (₹)": d["XGB"]["MAE"],
                    "XGBoost R²": d["XGB"]["R2"],
                })
            df_daily_table = pd.DataFrame(daily_df)

            st.dataframe(
                df_daily_table.style.format({
                    "Baseline MAE (₹)": "₹ {:.2f}",
                    "RF MAE (₹)": "₹ {:.2f}",
                    "XGBoost MAE (₹)": "₹ {:.2f}",
                    "XGBoost R²": "{:.3f}",
                }),
                width="stretch",
                hide_index=True,
            )

            # Summary stats
            if "walk_forward_summary" in metrics:
                wf_sum = metrics["walk_forward_summary"]
                st.markdown(
                    f"**Walk-Forward Averages Across {len(metrics['daily'])} Days:** "
                    f"Baseline MAE = **₹ {wf_sum['Baseline']['mean_mae']:.2f}** | "
                    f"RF MAE = **₹ {wf_sum['RF']['mean_mae']:.2f}** | "
                    f"XGBoost MAE = **₹ {wf_sum['XGB']['mean_mae']:.2f}** (Mean $R^2 = {wf_sum['XGB']['mean_r2']:.3f}$)"
                )

    # Holdout Visuals & Residuals
    col_f1, col_f2 = st.columns(2)
    test_actual = target.iloc[-96:].to_numpy()
    test_pred_xgb = models["XGB"].predict(features.iloc[-96:][feature_columns])
    test_pred_rf = models["RF"].predict(features.iloc[-96:][feature_columns])
    test_time = usable_dates.iloc[-96:]["Timestamp"]

    with col_f1:
        with st.container(border=True):
            st.subheader("Holdout Predictions (Final 96 Blocks)")
            fig_test = go.Figure()
            fig_test.add_trace(go.Scatter(x=test_time, y=test_actual, name="Actual", line=dict(color="#10b981", width=2)))
            fig_test.add_trace(go.Scatter(x=test_time, y=test_pred_xgb, name="XGBoost", line=dict(color="#3b82f6", width=1.5, dash="dash")))
            fig_test.add_trace(go.Scatter(x=test_time, y=test_pred_rf, name="Random Forest", line=dict(color="#f59e0b", width=1.5, dash="dot")))
            fig_test.update_layout(height=350, template="plotly_dark", hovermode="x unified", xaxis_title="Time", yaxis_title="Price (₹ / MWh)", margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_test, width="stretch")

    with col_f2:
        with st.container(border=True):
            st.subheader("Residual Error Distribution")
            res_df = pd.DataFrame({
                "XGBoost Residual": test_actual - test_pred_xgb,
                "Random Forest Residual": test_actual - test_pred_rf,
            })
            fig_res = go.Figure()
            fig_res.add_trace(go.Histogram(x=res_df["XGBoost Residual"], name="XGBoost", opacity=0.7, marker_color="#3b82f6"))
            fig_res.add_trace(go.Histogram(x=res_df["Random Forest Residual"], name="Random Forest", opacity=0.7, marker_color="#f59e0b"))
            fig_res.update_layout(barmode="overlay", height=350, template="plotly_dark", xaxis_title="Residual Error (Actual - Pred)", yaxis_title="Count", margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_res, width="stretch")

# ---------------------------------------------------------
# TAB 4: MARKET DRIVERS & FEATURE IMPORTANCE
# ---------------------------------------------------------
with tab4:
    col_feat, col_hourly = st.columns([3, 2])
    with col_feat:
        with st.container(border=True):
            st.subheader("Model Feature Importance (Top 20)")
            st.caption("Shows relative predictive weight assigned by tree splits. *Note: Indicates predictive reliance, not direct physical causality.*")
            active_model = models["XGB" if model_choice in ("XGB", "Baseline") else "RF"]
            imp_series = pd.Series(active_model.feature_importances_, index=feature_columns).nlargest(20).sort_values()
            fig_imp = go.Figure(go.Bar(x=imp_series.values, y=imp_series.index, orientation="h", marker_color="#3b82f6"))
            fig_imp.update_layout(height=480, template="plotly_dark", xaxis_title="Relative Importance Score", margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_imp, width="stretch")

    with col_hourly:
        with st.container(border=True):
            st.subheader("Diurnal Price Pattern (By Hour)")
            st.caption("Average RTM price profile across the 24 hours of the day.")
            hourly = data.groupby((data["TimeblockId"] - 1) // 4)["RTM_Price"].agg(["mean", "std"]).reset_index()
            hourly.columns = ["Hour", "Mean Price", "Std"]
            fig_hour = go.Figure()
            fig_hour.add_trace(go.Scatter(x=hourly["Hour"], y=hourly["Mean Price"], name="Mean RTM Price", line=dict(color="#10b981", width=2.5)))
            fig_hour.update_layout(height=480, template="plotly_dark", xaxis_title="Hour of Day (0-23)", yaxis_title="Average Price (₹ / MWh)", margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_hour, width="stretch")

    with st.container(border=True):
        st.subheader("DAM vs RTM Spread Distribution")
        st.caption("Examines the arbitrage spread $(RTM - DAM)$. A positive spread indicates real-time scarcity premiums.")
        spread_data = data["RTM_Price"] - data["DAM_Price"]
        fig_spread = px.histogram(spread_data, nbins=60, labels={"value": "Price Spread (RTM - DAM) ₹ / MWh"}, template="plotly_dark", color_discrete_sequence=["#8b5cf6"])
        fig_spread.update_layout(height=280, yaxis_title="Frequency", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_spread, width="stretch")

# ---------------------------------------------------------
# TAB 5: PRICE SPIKE & ERROR ANALYSIS
# ---------------------------------------------------------
with tab5:
    spike_threshold = float(np.percentile(data["RTM_Price"], 95))
    with st.container(border=True):
        st.subheader("⚡ Price Spike Analysis (95th Percentile Rule)")
        st.caption(f"Prices exceeding the 95th percentile (₹ {spike_threshold:,.2f} / MWh) represent extreme scarcity regimes.")

        test_df_eval = pd.DataFrame({
            "Timestamp": test_time,
            "Actual": test_actual,
            "Predicted_XGB": test_pred_xgb,
            "Predicted_RF": test_pred_rf,
            "Predicted_Baseline": features.iloc[-96:]["RTM_Price_PD"].to_numpy(),
        })
        test_df_eval["IsSpike"] = test_df_eval["Actual"] >= spike_threshold

        spikes_count = int(test_df_eval["IsSpike"].sum())
        sp_c1, sp_c2, sp_c3, sp_c4 = st.columns(4)
        sp_c1.metric("Spike Threshold (95th %ile)", f"₹ {spike_threshold:,.2f}")
        sp_c2.metric("Spikes in Test Period", f"{spikes_count} / 96 blocks")

        if spikes_count > 0:
            spike_mae_xgb = mean_absolute_error(test_df_eval.loc[test_df_eval["IsSpike"], "Actual"], test_df_eval.loc[test_df_eval["IsSpike"], "Predicted_XGB"])
            norm_mae_xgb = mean_absolute_error(test_df_eval.loc[~test_df_eval["IsSpike"], "Actual"], test_df_eval.loc[~test_df_eval["IsSpike"], "Predicted_XGB"])
            sp_c3.metric("XGBoost MAE During Spikes", f"₹ {spike_mae_xgb:,.2f}")
            sp_c4.metric("XGBoost MAE Normal Periods", f"₹ {norm_mae_xgb:,.2f}")
        else:
            sp_c3.metric("Test Period Max Price", f"₹ {test_actual.max():,.2f}")
            sp_c4.metric("Test Set Spike Regime", "Normal / Moderate")

    # 2. Where Does the Model Fail?
    with st.container(border=True):
        st.subheader("🔍 Where Does the Model Fail? (Top 10 Prediction Errors)")
        st.caption("Transparent inspection of the largest absolute estimation errors on the holdout test set.")

        test_df_eval["Abs_Error_XGB"] = (test_df_eval["Actual"] - test_df_eval["Predicted_XGB"]).abs()
        test_df_eval["Pct_Error_XGB"] = (test_df_eval["Abs_Error_XGB"] / test_df_eval["Actual"]) * 100

        top_errors = (
            test_df_eval[["Timestamp", "Actual", "Predicted_XGB", "Abs_Error_XGB", "Pct_Error_XGB"]]
            .nlargest(10, "Abs_Error_XGB")
            .rename(
                columns={
                    "Predicted_XGB": "Predicted (XGB)",
                    "Abs_Error_XGB": "Absolute Error (₹)",
                    "Pct_Error_XGB": "Relative Error (%)",
                }
            )
        )
        st.dataframe(
            top_errors.style.format({
                "Timestamp": lambda t: f"{t:%d %b %Y %H:%M}",
                "Actual": "₹ {:.2f}",
                "Predicted (XGB)": "₹ {:.2f}",
                "Absolute Error (₹)": "₹ {:.2f}",
                "Relative Error (%)": "{:.2f}%",
            }),
            width="stretch",
            hide_index=True,
        )

# Honest Demo Context Footer
with st.container(border=True):
    st.subheader("💡 Why This Matters (Educational Backtest)")
    st.markdown(
        """
        - **Model Comparison**: See how closely Bagging (Random Forest) and Boosting (XGBoost) reconstruct historical 15-minute RTM electricity prices.
        - **Exogenous Signals**: Evaluate the predictive value of cleared Day-Ahead Market (DAM) prices, bids, and temporal features against a naive baseline.
        - **Failure Modes**: Inspect where models succeed and struggle during high-volatility price spike regimes.
        """
    )
