# Running the improved pipeline

The original notebook is preserved unchanged. `run_forecast.py` is a corrected, reproducible command-line version of the same RTM forecasting workflow.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The current workspace already has compatible packages installed, so setup can be skipped there.

## Run

```powershell
python run_forecast.py
```

This reads `price_data.csv`, trains deterministic Random Forest and XGBoost regressors, prints MAE/RMSE/MAPE/R2, and writes `Forecast_RF.csv` and `Forecast_XGB.csv`.

Useful options:

```powershell
python run_forecast.py --estimators 50 --train-days 30 --test-blocks 96
```

The pipeline fixes the original notebook's hard-coded input path, undefined evaluation call, unsafe percentage-error calculation, brittle positional feature construction, and missing reproducibility settings.
