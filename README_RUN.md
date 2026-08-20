# Running the Forecasting Pipeline

The original notebook `LD_Price_Forecast_Bagging_Boosting_Ensembles.ipynb` is preserved for historical reference. `run_forecast.py` is the canonical, tested production training pipeline.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
```

## Run Automated Test Suite

```powershell
python -m pytest -v
```

This verifies:
1. Calendar lag joins correctly handle data outages and missing market blocks without positional shift corruption.
2. `load_data()` accurately extracts 10,644 clean records and logs the 12 missing raw entries.
3. Serialized models and schemas load cleanly without warnings.

## Run Training & Validation

```powershell
python run_forecast.py
```

This executes:
1. Deterministic data cleaning and chronological forward-filling.
2. Calendar-based lag engineering (`Date - 1 day` and `Date - 7 days` joins on matching `TimeblockId`).
3. Benchmarking against a Naive Persistence Baseline (Previous-Day Same-Block).
4. Model fitting for Random Forest (Bagging) and XGBoost (Boosting).
5. Chronological holdout evaluation (final 96 blocks) and a 14-day rolling walk-forward backtest.
6. Exporting `Forecast_Baseline.csv`, `Forecast_RF.csv`, `Forecast_XGB.csv`, and model artifacts to `models/`.

### CLI Options

```powershell
# Custom walk-forward evaluation window and estimators
python run_forecast.py --walk-forward-days 14 --estimators 200 --train-days 92
```

## Run Dashboard

```powershell
python -m streamlit run streamlit_app.py
```
