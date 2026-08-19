# ⚡ IEX RTM Price Forecasting

An end-to-end machine learning project that estimates Indian Energy Exchange (IEX) Real Time Market (RTM) electricity prices.

> 🎯 **In simple words:** this project looks at historical electricity prices, market bids, demand, and time patterns, then estimates what the RTM price looked like for a selected 15-minute time block.

IEX is a technology-based power exchange that supports physical electricity delivery and competitive price discovery. This repository is an educational forecasting demo built with historical data; it is not a live trading or bidding system.

The project compares two saved models:

- Random Forest, a bagging model
- XGBoost, a boosting model

It includes a Streamlit dashboard for exploring market data, viewing forecasts, comparing model accuracy, and understanding important model inputs.

## 🧭 Understanding Flow

```mermaid
flowchart LR
	A[Historical IEX RTM data] --> B[Clean missing and text values]
	B --> C[Create time, holiday, previous-day, and previous-week features]
	C --> D[Train Random Forest and XGBoost]
	D --> E[Test on the final 96 time blocks]
	E --> F[Save models and forecast CSV files]
	F --> G[Open Streamlit dashboard]
	G --> H[Compare actual and predicted prices]
```

### 🔍 What Happens At Each Step?

1. **Collect data:** The project starts with historical 15-minute records such as RTM price, day-ahead price, bids, and demand.
2. **Clean data:** Text values are converted to numbers, invalid values are handled, and missing values are filled using nearby historical values.
3. **Build useful inputs:** The pipeline adds weekend/holiday information and looks back one day and one week to capture repeated market patterns.
4. **Train models:** Random Forest and XGBoost learn relationships between these inputs and `RTM_Price`.
5. **Test fairly:** The final 96 time blocks are kept as a chronological test period instead of randomly shuffling time-series rows.
6. **Show results:** The dashboard displays prices, errors, charts, feature importance, and downloadable CSV files.

## 🚀 Open The Dashboard

```powershell
python -m streamlit run streamlit_app.py
```

Then open the local URL shown by Streamlit, usually `http://localhost:8501`.

## 🧪 Run The Forecast Pipeline

The saved models are already included in `models/`. To rebuild them and regenerate forecast files:

```powershell
python run_forecast.py
```

This reads `price_data.csv`, prepares features, trains both models, evaluates them on the last 96 time blocks, saves the models, and writes `Forecast_RF.csv` and `Forecast_XGB.csv`.

## 📦 Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 🗃️ What The Data Contains

`price_data.csv` contains historical 15-minute market records with:

- Date and time block
- Day-ahead market price
- RTM price
- Purchase and selling bids
- Electricity demand

The pipeline adds weekend and holiday information and creates previous-day and previous-week features. It then converts time block and holiday values into numeric model inputs.

### Important Input Terms

| Term             | Easy meaning                                                             |
| ---------------- | ------------------------------------------------------------------------ |
| **RTM Price**    | The electricity price in the Real Time Market for a 15-minute block.     |
| **DAM Price**    | The price from the Day-Ahead Market.                                     |
| **Purchase Bid** | How much electricity buyers are offering to buy.                         |
| **Selling Bid**  | How much electricity sellers are offering to sell.                       |
| **Demand**       | The amount of electricity needed at that time.                           |
| **TimeblockId**  | The 15-minute position within a day, from 1 to 96.                       |
| **MWh**          | Megawatt-hour, the electricity quantity unit used for the price display. |

## 📊 How To Read The Dashboard

- **Actual:** the recorded historical RTM price.
- **Predicted:** the price estimated by the selected model.
- **Difference:** the gap between actual and predicted price. Smaller is better.
- **Price Forecast chart:** when the actual and predicted lines stay close, the model followed the market movement well.
- **Feature Importance:** longer bars show inputs that the model used more heavily when making estimates.

## 🏆 Current Model Results

| Model         |    MAE |   RMSE |    R2 |
| ------------- | -----: | -----: | ----: |
| Random Forest | 655.22 | 914.98 | 0.611 |
| XGBoost       | 600.03 | 871.85 | 0.647 |

Lower MAE and RMSE mean smaller price errors. An R2 value closer to 1 means the model follows price movement more closely. These results describe this project's historical test period and do not guarantee future market performance.

### Metric Meanings

- **MAE:** average size of the price error. Lower is better.
- **RMSE:** error score that penalizes large mistakes more strongly. Lower is better.
- **R2:** how closely the model follows price movement. Closer to 1 is better.
- **MAPE:** average percentage error, also shown by the pipeline output.

## 🗂️ Project Files

```text
streamlit_app.py                              Streamlit dashboard
run_forecast.py                               Training and evaluation pipeline
price_data.csv                                Historical RTM/IEX dataset
LD_Price_Forecast_Bagging_Boosting_Ensembles.ipynb  Original analysis notebook
models/                                       Saved models and metadata
Forecast_RF.csv                               Random Forest predictions
Forecast_XGB.csv                              XGBoost predictions
requirements.txt                              Python dependencies
```

## 💡 Why This Project Matters

This is a sample/demo project built to show how ML-driven price forecasting can support real-time market decisions:

- ⚠️ Anticipate possible price spikes.
- ⏱️ Support better buy/sell timing decisions.
- 📉 Spot relationships between demand, bids, and price.
- 🔎 Compare model estimates with recorded market outcomes.

## ⚠️ Important Note

This is a sample/demo project built to show how machine learning price forecasting can support real-time market decisions. It uses historical data and does not connect to a live IEX feed. A production system would need fresh data, monitoring, access controls, and regular model validation.

## 🌐 Reference

General IEX market context is based on the [Indian Energy Exchange website](https://www.iexindia.com/). The model results and dataset in this repository are local project artifacts and should be evaluated separately from current live market information.
