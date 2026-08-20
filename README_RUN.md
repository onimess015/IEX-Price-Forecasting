# Running the Forecasting Pipeline

The original notebook is preserved as a historical reference. `run_forecast.py` is the production-grade, reproducible command-line pipeline.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run Training & Evaluation

```powershell
python run_forecast.py
```

This performs:
1. Deterministic data cleaning and chronological forward-filling.
2. 96-block time-series lag and exogenous feature construction.
3. Benchmarking against a Naive Persistence Baseline (Previous-Day Same-Block).
4. Model fitting for Random Forest (Bagging) and XGBoost (Boosting).
5. Chronological holdout evaluation (final 96 blocks) and multi-day walk-forward validation.
6. Exporting `Forecast_Baseline.csv`, `Forecast_RF.csv`, `Forecast_XGB.csv`, and model artifacts to `models/`.

### CLI Options

```powershell
# Fast run with fewer estimators and 7-day walk-forward validation
python run_forecast.py --estimators 100 --train-days 92 --test-blocks 96 --walk-forward-days 7
```

## Run Dashboard

```powershell
python -m streamlit run streamlit_app.py
```
