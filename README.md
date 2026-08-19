# IEX RTM Price Forecasting

An end-to-end machine learning project that estimates Indian Energy Exchange (IEX) Real Time Market (RTM) electricity prices.

The project compares two saved models:

- Random Forest, a bagging model
- XGBoost, a boosting model

It includes a Streamlit dashboard for exploring market data, viewing forecasts, comparing model accuracy, and understanding important model inputs.

## Open The Dashboard

```powershell
python -m streamlit run streamlit_app.py
```

Then open the local URL shown by Streamlit, usually `http://localhost:8501`.

## Run The Forecast Pipeline

The saved models are already included in `models/`. To rebuild them and regenerate forecast files:

```powershell
python run_forecast.py
```

This reads `price_data.csv`, prepares features, trains both models, evaluates them on the last 96 time blocks, saves the models, and writes `Forecast_RF.csv` and `Forecast_XGB.csv`.

## Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## What The Data Contains

`price_data.csv` contains historical 15-minute market records with:

- Date and time block
- Day-ahead market price
- RTM price
- Purchase and selling bids
- Electricity demand

The pipeline adds weekend and holiday information and creates previous-day and previous-week features. It then converts time block and holiday values into numeric model inputs.

## Current Model Results

| Model         |    MAE |   RMSE |    R2 |
| ------------- | -----: | -----: | ----: |
| Random Forest | 655.22 | 914.98 | 0.611 |
| XGBoost       | 600.03 | 871.85 | 0.647 |

Lower MAE and RMSE mean smaller price errors. An R2 value closer to 1 means the model follows price movement more closely. These results describe this project's historical test period and do not guarantee future market performance.

## Project Files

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

## Important Note

This is a sample/demo project built to show how machine learning price forecasting can support real-time market decisions. It uses historical data and does not connect to a live IEX feed. A production system would need fresh data, monitoring, access controls, and regular model validation.
