"""Train and evaluate Random Forest and XGBoost models for IEX RTM price forecasting."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


NUMERIC_COLUMNS = [
    "DAM_Price",
    "RTM_Price",
    "RTM_Purchase_Bid",
    "RTM_Selling_Bid",
    "DAM_Purchase_Bid",
    "DAM_Selling_Bid",
    "Demand",
]

DEFAULT_HOLIDAYS_PATH = Path(__file__).with_name("holidays.json")


def load_holidays(config_path: Path = DEFAULT_HOLIDAYS_PATH) -> set[str]:
    """Load gazetted holiday dates from JSON configuration."""
    if config_path.exists():
        try:
            data = json.loads(config_path.read_text(encoding="utf-8"))
            return set(data.get("holidays", {}).keys())
        except Exception as err:
            logging.warning("Could not read %s: %s. Using default holidays.", config_path, err)
    return {"2020-10-02", "2020-10-25", "2020-11-14", "2020-12-25", "2020-12-31"}


def load_data(
    path: Path,
    verbose: bool = True,
    return_dropped: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Load and clean market price data deterministically.
    
    Drops 12 missing market records with explicit logging and encodes calendar signals:
      - HolidayId 0: Weekday (Mon-Fri)
      - HolidayId 1: Weekend (Sat-Sun)
      - HolidayId 2: Gazetted Holiday (from holidays.json)
    """
    data = pd.read_csv(path)
    required = {"Date", "TimeblockId", *NUMERIC_COLUMNS}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    data["Date"] = pd.to_datetime(data["Date"], format="%d-%m-%Y", errors="coerce")
    data["TimeblockId"] = pd.to_numeric(data["TimeblockId"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # Sort strictly chronologically by Date and 15-minute TimeblockId (1-96)
    data = data.sort_values(["Date", "TimeblockId"]).reset_index(drop=True)

    # Detect and log missing RTM records (e.g. '-')
    missing_mask = data["RTM_Price"].isna() | data["Date"].isna() | data["TimeblockId"].isna()
    dropped_rows = data[missing_mask].copy()

    if verbose and len(dropped_rows) > 0:
        gap_dates = dropped_rows["Date"].dt.strftime("%Y-%m-%d").unique().tolist()
        print(f"[DATA CAVEAT] Dropping {len(dropped_rows)} raw rows with missing RTM_Price across {len(gap_dates)} dates: {', '.join(gap_dates)}")
        for _, row in dropped_rows.iterrows():
            date_str = f"{row['Date']:%Y-%m-%d}" if pd.notna(row["Date"]) else "Invalid-Date"
            print(f"  - Date: {date_str}, TimeblockId: {row['TimeblockId']}")

    # Drop missing RTM rows (real market provider gaps)
    data = data[~missing_mask].reset_index(drop=True)

    # Impute any remaining numeric columns (e.g. DAM bids) forward in time
    data[NUMERIC_COLUMNS] = data[NUMERIC_COLUMNS].ffill()
    if data[NUMERIC_COLUMNS].isna().any().any():
        data[NUMERIC_COLUMNS] = data[NUMERIC_COLUMNS].bfill()

    # Calendar encoding: 0 = Weekday, 1 = Weekend, 2 = Gazetted Holiday
    holidays = load_holidays()
    data["HolidayId"] = data["Date"].dt.dayofweek.ge(5).astype(int)
    data.loc[data["Date"].dt.strftime("%Y-%m-%d").isin(holidays), "HolidayId"] = 2

    if return_dropped:
        return data, dropped_rows
    return data


def _lag_by_calendar(df: pd.DataFrame, value_columns: list[str], days: int, suffix: str) -> pd.DataFrame:
    """Look up value_columns at (Date - `days`, same TimeblockId) for every row.
    
    Correct regardless of gaps/missing rows, because it joins on the actual
    calendar date instead of row position.
    """
    lookup = df[["Date", "TimeblockId", *value_columns]].copy()
    lookup["Date"] = lookup["Date"] + pd.Timedelta(days=days)  # re-key to the day this row will serve
    lookup = lookup.rename(columns={col: f"{col}{suffix}" for col in value_columns})
    return df[["Date", "TimeblockId"]].merge(
        lookup, on=["Date", "TimeblockId"], how="left"
    )[[f"{col}{suffix}" for col in value_columns]]


def build_features(data: pd.DataFrame, lag_days: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    """Construct time-series lag features via calendar joins and exogenous DAM features."""
    lag_cols = ["RTM_Price", "RTM_Purchase_Bid", "RTM_Selling_Bid", "Demand"]

    pd_lagged = _lag_by_calendar(data, lag_cols, days=1, suffix="_PD")
    sdlw_lagged = _lag_by_calendar(data, lag_cols, days=lag_days, suffix="_SDLW")

    features = data[["TimeblockId", "HolidayId", "DAM_Price", "DAM_Purchase_Bid", "DAM_Selling_Bid"]].copy()
    features = pd.concat([features.reset_index(drop=True), pd_lagged.reset_index(drop=True), sdlw_lagged.reset_index(drop=True)], axis=1)

    target = data["RTM_Price"].rename("RTM_Price_SD")
    features = pd.get_dummies(features, columns=["TimeblockId", "HolidayId"], dtype=float)

    # Align dummy columns to full 1..96 and 0..2 schema defensively
    for b in range(1, 97):
        col_name = f"TimeblockId_{b}"
        if col_name not in features.columns:
            features[col_name] = 0.0
    for h in (0, 1, 2):
        col_name = f"HolidayId_{h}"
        if col_name not in features.columns:
            features[col_name] = 0.0

    combined = pd.concat([features, target.reset_index(drop=True)], axis=1).dropna()
    return combined.drop(columns="RTM_Price_SD"), combined["RTM_Price_SD"]


def safe_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Calculate Mean Absolute Percentage Error avoiding division by zero."""
    denominator = np.where(np.abs(actual) < 1e-8, 1.0, np.abs(actual))
    return float(np.mean(np.abs(actual - predicted) / denominator) * 100)


def report_metrics(name: str, actual: np.ndarray, predicted: np.ndarray, verbose: bool = True) -> dict[str, float]:
    """Compute evaluation metrics."""
    metrics = {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": safe_mape(actual, predicted),
        "R2": float(r2_score(actual, predicted)),
    }
    if verbose:
        print(
            f"{name:<20}: MAE={metrics['MAE']:>7.2f}, RMSE={metrics['RMSE']:>7.2f}, "
            f"MAPE={metrics['MAPE']:>6.2f}%, R2={metrics['R2']:>6.3f}"
        )
    return metrics


def run_walk_forward_validation(
    data: pd.DataFrame,
    features: pd.DataFrame,
    target: pd.Series,
    n_days: int = 14,
    train_days: int = 92,
) -> tuple[list[dict], dict[str, dict[str, float]]]:
    """Perform day-by-day walk-forward validation over the last n_days."""
    unique_dates = data.loc[target.index, "Date"].dt.date.drop_duplicates().tolist()
    eval_dates = unique_dates[-n_days:]
    print(f"\n--- Walk-Forward Validation ({len(eval_dates)} Test Days) ---")

    daily_records: list[dict] = []
    models_wf_scores: dict[str, list[dict]] = {"Baseline": [], "RF": [], "XGB": []}

    for current_date in eval_dates:
        date_str = str(current_date)
        test_mask = data.loc[target.index, "Date"].dt.date == current_date
        test_indices = target.index[test_mask]

        train_mask = (data.loc[target.index, "Date"].dt.date < current_date) & (
            data.loc[target.index, "Date"].dt.date >= (current_date - pd.Timedelta(days=train_days))
        )
        train_indices = target.index[train_mask]

        X_tr, y_tr = features.loc[train_indices], target.loc[train_indices]
        X_te, y_te = features.loc[test_indices], target.loc[test_indices]
        actual = y_te.to_numpy()

        # 1. Baseline
        pred_base = X_te["RTM_Price_PD"].to_numpy()
        m_base = report_metrics(f"{date_str} Baseline", actual, pred_base, verbose=False)

        # 2. RF
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_tr, y_tr)
        pred_rf = rf.predict(X_te)
        m_rf = report_metrics(f"{date_str} RF", actual, pred_rf, verbose=False)

        # 3. XGB
        xgb = XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
        )
        xgb.fit(X_tr, y_tr)
        pred_xgb = xgb.predict(X_te)
        m_xgb = report_metrics(f"{date_str} XGB", actual, pred_xgb, verbose=False)

        daily_records.append({
            "date": date_str,
            "blocks": len(actual),
            "Baseline": m_base,
            "RF": m_rf,
            "XGB": m_xgb,
        })
        models_wf_scores["Baseline"].append(m_base)
        models_wf_scores["RF"].append(m_rf)
        models_wf_scores["XGB"].append(m_xgb)

        print(f"Date: {date_str} | Base MAE={m_base['MAE']:>6.2f} | RF MAE={m_rf['MAE']:>6.2f} | XGB MAE={m_xgb['MAE']:>6.2f} | XGB R2={m_xgb['R2']:>5.3f}")

    print("-" * 65)
    summary: dict[str, dict[str, float]] = {}
    for m_key in ("Baseline", "RF", "XGB"):
        maes = [m["MAE"] for m in models_wf_scores[m_key]]
        rmses = [m["RMSE"] for m in models_wf_scores[m_key]]
        r2s = [m["R2"] for m in models_wf_scores[m_key]]
        mapes = [m["MAPE"] for m in models_wf_scores[m_key]]
        summary[m_key] = {
            "mean_mae": float(np.mean(maes)),
            "median_mae": float(np.median(maes)),
            "std_mae": float(np.std(maes)),
            "mean_rmse": float(np.mean(rmses)),
            "mean_mape": float(np.mean(mapes)),
            "mean_r2": float(np.mean(r2s)),
            "median_r2": float(np.median(r2s)),
        }
        print(f"Avg {m_key:<10}: MAE={summary[m_key]['mean_mae']:>7.2f} (Median: {summary[m_key]['median_mae']:>7.2f}), RMSE={summary[m_key]['mean_rmse']:>7.2f}, R2={summary[m_key]['mean_r2']:>6.3f}")

    return daily_records, summary


def train_and_export(
    data_path: Path,
    output_dir: Path,
    test_blocks: int = 96,
    train_days: int = 92,
    estimators: int = 200,
    walk_forward_days: int = 14,
) -> None:
    """Train models, evaluate on holdout and walk-forward, and export all artifacts."""
    data = load_data(data_path, verbose=True)
    features, target = build_features(data)
    if len(features) <= test_blocks:
        raise ValueError("test_blocks must be smaller than the number of usable rows")

    split = len(features) - test_blocks
    train_start = max(0, split - train_days * 96)
    X_train, X_test = features.iloc[train_start:split], features.iloc[split:]
    y_train, y_test = target.iloc[train_start:split], target.iloc[split:]
    y_test_arr = y_test.to_numpy()

    print(f"\nTotal usable rows after calendar lag join: {len(features)}, Features: {features.shape[1]}")
    print(f"Train rows: {len(X_train)} (~{len(X_train)//96} days), Test rows: {len(X_test)} (Holdout Final Day)\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload: dict[str, object] = {}
    holdout_metrics: dict[str, dict[str, float]] = {}

    # 1. Naive Baseline (Previous-Day Same-Block)
    pred_baseline = X_test["RTM_Price_PD"].to_numpy()
    holdout_metrics["Baseline"] = report_metrics("Naive Baseline (PD)", y_test_arr, pred_baseline)
    baseline_df = pd.DataFrame(
        {
            "Actual RTM Price": y_test_arr,
            "Predicted RTM Price": pred_baseline,
            "Difference": y_test_arr - pred_baseline,
        }
    )
    baseline_df.to_csv(output_dir / "Forecast_Baseline.csv", index=False)

    # 2. Machine Learning Models
    models = {
        "RF": RandomForestRegressor(
            n_estimators=estimators,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "XGB": XGBRegressor(
            n_estimators=estimators,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1,
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        holdout_metrics[name] = report_metrics(name, y_test_arr, predictions)

        # Save artifacts: RF as joblib, XGB as native .ubj format
        if name == "XGB":
            model.save_model(model_dir / "XGB.ubj")
            # Also save .joblib for legacy fallbacks if needed
            joblib.dump(model, model_dir / "XGB.joblib")
        else:
            joblib.dump(model, model_dir / f"{name}.joblib")

        result = pd.DataFrame(
            {
                "Actual RTM Price": y_test_arr,
                "Predicted RTM Price": predictions,
                "Difference": y_test_arr - predictions,
            }
        )
        result.to_csv(output_dir / f"Forecast_{name}.csv", index=False)

    # Top-level backward compatibility + structured breakdown
    metrics_payload.update(holdout_metrics)
    metrics_payload["holdout_test"] = holdout_metrics

    # Multi-day walk-forward validation
    if walk_forward_days > 0:
        daily_records, wf_summary = run_walk_forward_validation(
            data, features, target, n_days=walk_forward_days, train_days=train_days
        )
        metrics_payload["daily"] = daily_records
        metrics_payload["walk_forward_summary"] = wf_summary

    # Save feature schema and metrics JSON
    (model_dir / "feature_columns.json").write_text(
        json.dumps(features.columns.tolist(), indent=2), encoding="utf-8"
    )
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    print("\n[SUCCESS] Model artifacts and forecast CSV files saved successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("price_data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--test-blocks", type=int, default=96)
    parser.add_argument("--train-days", type=int, default=92)
    parser.add_argument("--estimators", type=int, default=200)
    parser.add_argument("--walk-forward-days", type=int, default=14)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    train_and_export(
        data_path=arguments.data,
        output_dir=arguments.output_dir,
        test_blocks=arguments.test_blocks,
        train_days=arguments.train_days,
        estimators=arguments.estimators,
        walk_forward_days=arguments.walk_forward_days,
    )
