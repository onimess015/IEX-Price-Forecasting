# Changelog

All notable changes to the IEX RTM Price Forecasting project are documented in this file.

## [2.0.0] - 2026-08-20

- **Issue 1 [CRITICAL]**: Replaced positional row shifting with calendar-date join (`_lag_by_calendar`) to eliminate 529 previous-day and 3,046 previous-week lag corruptions caused by missing market blocks in `run_forecast.py`.
- **Issue 2 [CRITICAL]**: Added explicit logging and inspectable `return_dropped` parameter in `load_data()` for the 12 missing market records across 5 outage dates in `run_forecast.py`, and added a Data Caveats section in `README.md`.
- **Issue 3 [CRITICAL]**: Pinned exact dependency versions in `requirements.txt` and switched XGBoost serialization to the native UBJSON format (`XGB.ubj`) to eliminate pickle incompatibility warnings and guarantee reproducibility in `run_forecast.py` and `streamlit_app.py`.
- **Issue 4 [MAJOR]**: Expanded single-day evaluation into a 14-day rolling walk-forward backtest reporting mean/median/std metrics across volatility regimes in `run_forecast.py`, `models/metrics.json`, and `streamlit_app.py`.
- **Issue 5 [MAJOR]**: Bounded sidebar historical date picker with `min_value`/`max_value` and added user-facing warning for the first 7 warm-up days in `streamlit_app.py`.
- **Issue 6 [MAJOR]**: Removed stale, undocumented duplicate dashboard file `app.py` to establish `streamlit_app.py` as the single canonical entrypoint.
- **Issue 7 [MAJOR]**: Replaced inactive editable table with a clean, read-only data viewer and original CSV export button in `streamlit_app.py` (Option A).
- **Issue 8 [MINOR]**: Extracted gazetted Indian holidays to `holidays.json` with cited Government of India sources, fixed the historical Good Friday mislabeling, and documented `HolidayId` encoding in `run_forecast.py`.
- **Issue 9 [MINOR]**: Repaired exploratory notebook `LD_Price_Forecast_Bagging_Boosting_Ensembles.ipynb` by fixing undefined evaluation functions (`evalute_xgb` / `evaluate_rf` -> `evaluate_model`), updating deprecated `sns.distplot` to `sns.histplot(kde=True)`, and adding an exploratory notice cell.
- **Issue 10 [MINOR]**: Reworded promotional copy in `README.md` and `streamlit_app.py` to accurately describe the project as an educational historical backtest rather than a live trading system.
- **Issue 11 [MINOR]**: Added Mean Absolute Percentage Error (MAPE) to the Streamlit Model Performance benchmark and walk-forward distribution tables in `streamlit_app.py`.
- **Issue 12 [MINOR]**: Documented repository binary asset hygiene and model checkpoint storage rationale in `README.md`.
