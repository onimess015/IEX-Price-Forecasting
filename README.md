# ⚡ IEX RTM Price Forecasting: Bagging vs. Boosting Benchmark

An end-to-end machine learning pipeline and interactive analytics dashboard that forecasts Indian Energy Exchange (IEX) Real-Time Market (RTM) electricity prices for 15-minute time blocks.

> 🎯 **Executive Summary**: This project benchmarks **Bagging (Random Forest)** and **Boosting (XGBoost)** regressors against a **Naive Persistence Baseline** on historical 15-minute IEX electricity market records (prices, day-ahead cleared variables, bids, demand, and calendar signals). It features deterministic time-series preprocessing, rigorous chronological and walk-forward validation, price spike diagnostics, and an interactive Streamlit dashboard.

---

## 🧭 System Architecture & Data Flow

```mermaid
flowchart TD
    A["Historical IEX Data (10,656 rows / 111 days)"] --> B["Deterministic Preprocessing<br/>(Chronological Forward Fill, No Future Leakage)"]
    B --> C["Feature Engineering<br/>(Lags: PD, SDLW | Exogenous DAM | Calendar Dummies)"]
    C --> D["Benchmarking & Evaluation"]
    D --> E1["Naive Baseline (Previous-Day Same-Block)"]
    D --> E2["Random Forest Regressor (Bagging)"]
    D --> E3["XGBoost Regressor (Boosting)"]
    E1 & E2 & E3 --> F["Model Evaluation<br/>(Holdout Final 96 Blocks + 7-Day Walk-Forward)"]
    F --> G["Artifact Export<br/>(RF.joblib, XGB.joblib, metrics.json, Forecast CSVs)"]
    G --> H["Interactive Streamlit Dashboard (5 Analysis Modules)"]
```

---

## 🔬 Methodology & Feature Availability Audit

In the Indian electricity market:
- **Day-Ahead Market (DAM)** is cleared on Day $D-1$ (~14:00) for all 96 blocks of Day $D$. Therefore, Day $D$ DAM prices and bids are **strictly exogenous and known before RTM trading on Day $D$**.
- **Real-Time Market (RTM)** is cleared in 15-minute gate sessions. Same-period RTM prices/bids are not known ahead of time; only historical lags ($D-1$ and $D-7$) are used.

### Feature Availability Matrix
| Feature | Source | Horizon | Availability at RTM Gate | Data Leakage Risk? |
| :--- | :--- | :--- | :--- | :--- |
| `DAM_Price` | Day-Ahead Market | Day $D$, Block $T$ | Available (Cleared Day $D-1$) | ❌ No |
| `DAM_Purchase_Bid` | Day-Ahead Market | Day $D$, Block $T$ | Available (Cleared Day $D-1$) | ❌ No |
| `DAM_Selling_Bid` | Day-Ahead Market | Day $D$, Block $T$ | Available (Cleared Day $D-1$) | ❌ No |
| `RTM_Price_PD` | Real-Time Market | Day $D-1$, Block $T$ | Historical (24h prior) | ❌ No |
| `RTM_Price_SDLW` | Real-Time Market | Day $D-7$, Block $T$ | Historical (7 days prior) | ❌ No |
| `RTM_Purchase_Bid_PD / SDLW` | Real-Time Market | Day $D-1$ / $D-7$ | Historical | ❌ No |
| `RTM_Selling_Bid_PD / SDLW` | Real-Time Market | Day $D-1$ / $D-7$ | Historical | ❌ No |
| `Demand_PD / SDLW` | Grid Demand | Day $D-1$ / $D-7$ | Historical | ❌ No |
| `TimeblockId_1..96` | Calendar | Day $D$, Block $T$ | Deterministic 15-min index | ❌ No |
| `HolidayId_0..2` | Calendar | Day $D$ | Deterministic (Weekday/Weekend/Holiday) | ❌ No |

---

## 🏆 Benchmark & Evaluation Results

### 1. Chronological Holdout Test (Final 96 Blocks / Jan 19, 2021)
Evaluates performance on the standard holdout day:

| Model | MAE (₹/MWh) | RMSE (₹/MWh) | MAPE (%) | $R^2$ Score |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Baseline (Previous-Day Same-Block)** | **₹ 431.57** | **₹ 655.42** | **10.98%** | **0.801** |
| **XGBoost (Boosting)** | ₹ 621.88 | ₹ 922.27 | 13.72% | 0.605 |
| **Random Forest (Bagging)** | ₹ 648.73 | ₹ 907.01 | 14.31% | 0.618 |

> *Observation*: On quiet, repetitive market days where Day $D$ mirrors Day $D-1$, persistence baselines perform strongly. Multi-day walk-forward testing is necessary to evaluate regime shifts and volatility.

### 2. Multi-Day Walk-Forward Validation (7 Out-of-Sample Days)
Rolling evaluation across 672 chronological 15-minute blocks (7 consecutive test days):

| Model | Mean MAE (₹/MWh) | Mean RMSE (₹/MWh) | Mean $R^2$ Score | Outperformed Baseline Days |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Baseline (PD)** | ₹ 503.65 | ₹ 732.92 | 0.326 | — |
| **Random Forest (Bagging)** | ₹ 461.37 | ₹ 648.90 | 0.503 | 6 / 7 Days |
| **XGBoost (Boosting)** | **₹ 448.93** | **₹ 638.99** | **0.521** | **6 / 7 Days** |

> *Key Takeaway*: Across multi-day market dynamics (including high-volatility price spike periods), **XGBoost achieves an ~11% lower error and significantly higher explanatory power ($R^2 = 0.521$ vs $0.326$) than the naive heuristic**.

---

## 🖥️ Streamlit Dashboard Modules

Launch the interactive application:
```powershell
python -m streamlit run streamlit_app.py
```

The application is structured into 5 core analytical sections:
1. **Market Overview**: High-level market KPIs, interactive price timelines (RTM vs DAM), and Demand vs Price correlation scatter plots.
2. **Forecast Lab**: Single-block historical replay with transparent input inspection, full 96-block intraday curve comparison, and single-day error tracking.
3. **Model Performance**: Multi-model benchmark metrics, 7-day walk-forward comparison, residual error distributions, and holdout actual vs predicted charts.
4. **Market Drivers**: Relative feature importance rankings (native tree attribution), 24-hour diurnal profile curves, and DAM-RTM spread distribution.
5. **Price Spike & Error Analysis**:
   - **95th Percentile Spike Analysis** (quantifies model error on extreme price regimes $\ge ₹ 4,500$ / MWh).
   - **"Where Does the Model Fail?"**: Ranked Top-10 largest prediction errors table.
   - **Data Explorer**: Filterable historical table and CSV export.

---

## 🚀 Quickstart & Reproduction

### 1. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Run Training Pipeline & Validation
```powershell
python run_forecast.py
```
*Optional parameters:*
```powershell
# Custom walk-forward days or training window
python run_forecast.py --walk-forward-days 7 --estimators 200 --train-days 92
```

### 3. Start Dashboard
```powershell
python -m streamlit run streamlit_app.py
```

---

## 📁 Repository Structure

```text
├── run_forecast.py             # Deterministic pipeline, lag engineering, baselines & training
├── streamlit_app.py            # 5-module recruiter-friendly Streamlit dashboard
├── app.py                      # Compatibility entrypoint proxy
├── price_data.csv              # Historical IEX dataset (10,656 rows, 111 complete days)
├── models/
│   ├── RF.joblib               # Serialized Random Forest model
│   ├── XGB.joblib              # Serialized XGBoost model
│   ├── metrics.json            # Evaluated benchmark metrics
│   ├── feature_columns.json    # Exact feature schema definition
│   └── walk_forward_metrics.json # 7-day walk-forward validation logs
├── Forecast_Baseline.csv       # Naive baseline predictions
├── Forecast_RF.csv             # Random Forest predictions
├── Forecast_XGB.csv            # XGBoost predictions
├── requirements.txt            # Dependency requirements
└── README.md                   # Technical documentation
```

---

## ⚠️ Limitations & Technical Honesty

1. **Exogenous Input Availability**: Live real-time forecasting requires streaming Day-Ahead Market clearing feeds and grid demand estimates prior to gate closure.
2. **Extreme Price Spikes**: Unscheduled generation outages or sudden transmission congestion can cause sharp price spikes that historical tree regressors tend to underestimate.
3. **Educational Demo**: This project is built for educational demonstration and market analysis; live commercial trading requires real-time SCADA integration, bidding automation, and risk controls.

