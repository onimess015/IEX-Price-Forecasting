# ⚡ IEX RTM Price Forecasting: Bagging vs. Boosting Benchmark

An end-to-end machine learning pipeline and interactive analytics dashboard that forecasts Indian Energy Exchange (IEX) Real-Time Market (RTM) electricity prices for 15-minute time blocks.

> 🎯 **Executive Summary**: This project benchmarks **Bagging (Random Forest)** and **Boosting (XGBoost)** regressors against a **Naive Persistence Baseline** on historical 15-minute IEX electricity market records (prices, day-ahead cleared variables, bids, demand, and calendar signals). It features deterministic time-series preprocessing, calendar-aligned lag joins, 14-day walk-forward backtesting, price spike diagnostics, and an interactive Streamlit dashboard.

---

## 🧭 System Architecture & Data Flow

```mermaid
flowchart TD
    A["Historical IEX Data (10,656 raw rows / 111 days)"] --> B["Deterministic Preprocessing<br/>(Drop 12 Outage Records, Impute Numeric Columns Forward)"]
    B --> C["Calendar Lag Engineering<br/>(Join on Date - lag_days & TimeblockId: PD, SDLW)"]
    C --> D["Benchmarking & Evaluation"]
    D --> E1["Naive Baseline (Previous-Day Same-Block)"]
    D --> E2["Random Forest Regressor (Bagging)"]
    D --> E3["XGBoost Regressor (Boosting)"]
    E1 & E2 & E3 --> F["Model Evaluation<br/>(Holdout Final 96 Blocks + 14-Day Walk-Forward)"]
    F --> G["Artifact Export<br/>(RF.joblib, XGB.ubj, metrics.json, Forecast CSVs)"]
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
| `HolidayId_0..2` | Calendar (`holidays.json`) | Day $D$ | Deterministic (0=Weekday, 1=Weekend, 2=Gazetted Holiday) | ❌ No |

---

## 🗃️ Data Caveats & Preprocessing Notes

- **Source Gaps**: `price_data.csv` contains 12 missing market records (represented as `"-"` in raw data) spanning 5 dates (`2020-10-06`, `2020-11-01`, `2020-11-08`, `2020-11-19`, `2021-01-14` — always 2 consecutive 15-minute blocks).
- **Handling**: These 12 rows are excluded from training and evaluation rather than synthetically interpolated, yielding 10,644 clean market rows.
- **Calendar-Based Joins**: Lag features (`_PD` and `_SDLW`) are constructed via exact calendar date lookups (`Date - 1 day` / `Date - 7 days` on matching `TimeblockId`). This guarantees that missing rows do not misalign downstream time-of-day features.

---

## 🏆 Benchmark & Evaluation Results

### 1. Chronological Holdout Test (Final 96 Blocks / Jan 19, 2021)
Evaluates single-day performance on the standard final 96-block holdout day:

| Model | MAE (₹/MWh) | RMSE (₹/MWh) | MAPE (%) | $R^2$ Score |
| :--- | :---: | :---: | :---: | :---: |
| **Naive Baseline (Previous-Day Same-Block)** | **₹ 431.57** | **₹ 655.42** | **10.98%** | **0.801** |
| **XGBoost (Boosting)** | ₹ 627.25 | ₹ 921.51 | 13.88% | 0.606 |
| **Random Forest (Bagging)** | ₹ 659.59 | ₹ 922.63 | 14.44% | 0.605 |

> *Observation*: On repetitive, low-volatility days where Day $D$ closely mirrors Day $D-1$, naive persistence performs strongly. Multi-day walk-forward validation is required to test behavior across regime shifts and volatility spikes.

### 2. Multi-Day Walk-Forward Validation (14 Consecutive Test Days / 1,344 Blocks)
Rolling evaluation across 14 consecutive test days (Jan 6, 2021 – Jan 19, 2021):

| Model | Mean MAE (₹/MWh) | Median MAE (₹/MWh) | Mean RMSE (₹/MWh) | Mean $R^2$ Score | Outperformed Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naive Baseline (PD)** | ₹ 458.01 | ₹ 460.97 | ₹ 693.37 | 0.199 | — |
| **Random Forest (Bagging)** | **₹ 397.88** | **₹ 358.73** | **₹ 558.27** | **0.510** | **13 / 14 Days (93%)** |
| **XGBoost (Boosting)** | ₹ 403.83 | ₹ 364.53 | ₹ 570.28 | 0.499 | **12 / 14 Days (86%)** |

> *Key Takeaway*: Across multi-day market conditions, **tree ensembles achieve a 12–13% lower average MAE and more than double the explanatory power ($R^2 \approx 0.51$ vs $0.20$) compared to the naive persistence baseline**.

---

## 🖥️ Streamlit Dashboard Modules

Launch the interactive application:
```powershell
python -m streamlit run streamlit_app.py
```

The application is organized into 5 analytical modules:
1. **Market Overview**: Real-time KPIs, historical price timelines (RTM vs DAM), and Demand vs Price correlation scatter plots.
2. **Forecast Lab**: Single-block historical replay with transparent input inspection, full 96-block intraday curve comparison, and single-day error tracking.
3. **Model Performance**: Benchmark metrics, 14-day walk-forward distribution table, residual error distributions, and holdout actual vs predicted charts.
4. **Market Drivers**: Relative feature importance rankings (native tree attribution), 24-hour diurnal profile curve, and DAM-RTM spread distribution.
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
python -m pip install -r requirements.txt -r requirements-dev.txt
```

### 2. Run Test Suite
```powershell
python -m pytest -v
```

### 3. Run Training Pipeline & Validation
```powershell
python run_forecast.py
```
*Optional CLI options:*
```powershell
# Custom walk-forward days or training window
python run_forecast.py --walk-forward-days 14 --estimators 200 --train-days 92
```

### 4. Start Dashboard
```powershell
python -m streamlit run streamlit_app.py
```

---

## 📁 Repository Structure

```text
├── run_forecast.py             # Deterministic pipeline, calendar lag joins, baselines & training
├── streamlit_app.py            # 5-module recruiter-friendly Streamlit dashboard
├── holidays.json               # Gazetted Indian holiday dates with cited sources
├── price_data.csv              # Historical IEX dataset (10,656 raw rows, 111 days)
├── tests/                      # Automated unit test suite
│   ├── test_build_features.py  # Calendar lag join & gap-tolerance regression tests
│   ├── test_load_data.py       # Dataset cleaning & missing record assertions
│   └── test_reproducibility.py # Model loading & schema validation
├── models/
│   ├── RF.joblib               # Serialized Random Forest model (~37 MB)
│   ├── XGB.ubj                 # Native UBJSON serialized XGBoost model (~800 KB)
│   ├── metrics.json            # Holdout and 14-day walk-forward benchmark metrics
│   └── feature_columns.json    # Exact feature schema definition (110 columns)
├── Forecast_Baseline.csv       # Naive baseline predictions
├── Forecast_RF.csv             # Random Forest predictions
├── Forecast_XGB.csv            # XGBoost predictions
├── requirements.txt            # Pinned runtime dependencies
├── requirements-dev.txt        # Pinned development/testing dependencies
├── CHANGELOG.md                # Detailed log of all resolved issues
└── README.md                   # Technical documentation
```

---

## 📦 Model Artifact Storage Note

The serialized model checkpoints (`models/RF.joblib` ~37 MB and `models/XGB.ubj` ~800 KB) are intentionally checked into the repository to ensure full offline reproducibility without requiring retraining on fresh clones.

---

## ⚠️ Limitations & Technical Honesty

1. **Exogenous Input Availability**: Live real-time forecasting requires streaming Day-Ahead Market clearing feeds and grid demand estimates prior to gate closure.
2. **Extreme Price Spikes**: Unscheduled generation outages or sudden transmission congestion can cause sharp price spikes that historical tree regressors tend to underestimate.
3. **Educational Demo**: This project is built for educational demonstration and market analysis; live commercial trading requires real-time SCADA integration, bidding automation, and risk controls.
