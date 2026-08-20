"""Train and evaluate Random Forest and XGBoost models for IEX RTM price forecasting."""

from __future__ import annotations

import argparse
import json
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

HOLIDAYS = {
    "2020-10-02",  # Gandhi Jayanti
    "2020-10-25",  # Dussehra
    "2020-11-14",  # Diwali
    "2020-12-25",  # Christmas
    "2020-12-31",  # New Year's Eve
}


def load_data(path: Path) -> pd.DataFrame:
    """Load and clean market price data deterministically without future lookahead."""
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

    # Impute missing values chronologically using forward-fill only (never use future data)
    data[NUMERIC_COLUMNS] = data[NUMERIC_COLUMNS].ffill()
    # If the very first rows were NaN, fill with next available (only at beginning of history)
    if data[NUMERIC_COLUMNS].isna().any().any():
        data[NUMERIC_COLUMNS] = data[NUMERIC_COLUMNS].bfill()

    # Calendar features: 0 = Weekday, 1 = Weekend, 2 = Gazetted Holiday
    data["HolidayId"] = data["Date"].dt.dayofweek.ge(5).astype(int)
    data.loc[data["Date"].dt.strftime("%Y-%m-%d").isin(HOLIDAYS), "HolidayId"] = 2
    return data


def build_features(data: pd.DataFrame, lag_days: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    """Construct time-series lag and exogenous features aligned to 96-block days."""
    features = data[["TimeblockId", "HolidayId"]].copy()

    # Exogenous Day-Ahead Market features (cleared and published on Day D-1, available before RTM)
    features["DAM_Price"] = data["DAM_Price"]
    features["DAM_Purchase_Bid"] = data["DAM_Purchase_Bid"]
    features["DAM_Selling_Bid"] = data["DAM_Selling_Bid"]

    # Historical lag features (96 blocks = 1 day, 96 * lag_days = 1 week)
    for column in ("RTM_Price", "RTM_Purchase_Bid", "RTM_Selling_Bid", "Demand"):
        features[f"{column}_PD"] = data[column].shift(96)
        features[f"{column}_SDLW"] = data[column].shift(96 * lag_days)

    target = data["RTM_Price"].rename("RTM_Price_SD")
    features = pd.get_dummies(features, columns=["TimeblockId", "HolidayId"], dtype=float)

    # Combine and drop rows where lag features are undefined (first lag_days days)
    combined = pd.concat([features, target], axis=1).dropna()
    return combined.drop(columns="RTM_Price_SD"), combined["RTM_Price_SD"]


def safe_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Calculate Mean Absolute Percentage Error avoiding division by zero."""
    denominator = np.where(np.abs(actual) < 1e-8, 1.0, np.abs(actual))
    return float(np.mean(np.abs(actual - predicted) / denominator) * 100)


def report_metrics(name: str, actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute and print evaluation metrics."""
    metrics = {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": safe_mape(actual, predicted),
        "R2": float(r2_score(actual, predicted)),
    }
    print(
        f"{name:<20}: MAE={metrics['MAE']:>7.2f}, RMSE={metrics['RMSE']:>7.2f}, "
        f"MAPE={metrics['MAPE']:>6.2f}%, R2={metrics['R2']:>6.3f}"
    )
    return metrics


def run_walk_forward_validation(
    features: pd.DataFrame,
    target: pd.Series,
    n_days: int = 7,
    train_days: int = 92,
) -> dict[str, list[dict]]:
    """Perform day-by-day walk-forward validation over the last n_days."""
    wf_results: dict[str, list[dict]] = {"Baseline": [], "RF": [], "XGB": []}
    print(f"\n--- Walk-Forward Validation ({n_days} Test Days) ---")

    for d in range(n_days, 0, -1):
        test_start = len(features) - d * 96
        test_end = test_start + 96
        train_end = test_start
        train_start = max(0, train_end - train_days * 96)

        X_tr, y_tr = features.iloc[train_start:train_end], target.iloc[train_start:train_end]
        X_te, y_te = features.iloc[test_start:test_end], target.iloc[test_start:test_end]
        actual = y_te.to_numpy()

        # Baseline
        pred_base = X_te["RTM_Price_PD"].to_numpy()
        m_base = report_metrics(f"Day -{d} Baseline", actual, pred_base)
        wf_results["Baseline"].append(m_base)

        # Random Forest
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(X_tr, y_tr)
        pred_rf = rf.predict(X_te)
        m_rf = report_metrics(f"Day -{d} RF", actual, pred_rf)
        wf_results["RF"].append(m_rf)

        # XGBoost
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
        m_xgb = report_metrics(f"Day -{d} XGB", actual, pred_xgb)
        wf_results["XGB"].append(m_xgb)

    print("-" * 50)
    for model_key in ("Baseline", "RF", "XGB"):
        avg_mae = np.mean([m["MAE"] for m in wf_results[model_key]])
        avg_rmse = np.mean([m["RMSE"] for m in wf_results[model_key]])
        avg_r2 = np.mean([m["R2"] for m in wf_results[model_key]])
        print(f"Avg {model_key:<10}: MAE={avg_mae:>7.2f}, RMSE={avg_rmse:>7.2f}, R2={avg_r2:>6.3f}")
    return wf_results


def train_and_export(
    data_path: Path,
    output_dir: Path,
    test_blocks: int = 96,
    train_days: int = 92,
    estimators: int = 200,
    walk_forward_days: int = 0,
) -> None:
    """Train models, evaluate against baseline, and export all artifacts."""
    data = load_data(data_path)
    features, target = build_features(data)
    if len(features) <= test_blocks:
        raise ValueError("test_blocks must be smaller than the number of usable rows")

    split = len(features) - test_blocks
    train_start = max(0, split - train_days * 96)
    X_train, X_test = features.iloc[train_start:split], features.iloc[split:]
    y_train, y_test = target.iloc[train_start:split], target.iloc[split:]
    y_test_arr = y_test.to_numpy()

    print(f"Total dataset rows: {len(data)}, Usable after lags: {len(features)}, Features: {features.shape[1]}")
    print(f"Train rows: {len(X_train)} ({len(X_train)//96} days), Test rows: {len(X_test)} ({len(X_test)//96} day(s))\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, dict[str, float]] = {}

    # 1. Naive Baseline (Previous-Day Same-Block)
    pred_baseline = X_test["RTM_Price_PD"].to_numpy()
    metrics["Baseline"] = report_metrics("Naive Baseline (PD)", y_test_arr, pred_baseline)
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
        metrics[name] = report_metrics(name, y_test_arr, predictions)
        joblib.dump(model, model_dir / f"{name}.joblib")
        result = pd.DataFrame(
            {
                "Actual RTM Price": y_test_arr,
                "Predicted RTM Price": predictions,
                "Difference": y_test_arr - predictions,
            }
        )
        result.to_csv(output_dir / f"Forecast_{name}.csv", index=False)

    # Save feature schema and metrics
    (model_dir / "feature_columns.json").write_text(
        json.dumps(features.columns.tolist(), indent=2), encoding="utf-8"
    )
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    # Optional walk-forward validation
    if walk_forward_days > 0:
        wf_results = run_walk_forward_validation(
            features, target, n_days=walk_forward_days, train_days=train_days
        )
        (model_dir / "walk_forward_metrics.json").write_text(
            json.dumps(wf_results, indent=2), encoding="utf-8"
        )

    print("\n[SUCCESS] Model artifacts and forecast CSV files saved successfully.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("price_data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--test-blocks", type=int, default=96)
    parser.add_argument("--train-days", type=int, default=92)
    parser.add_argument("--estimators", type=int, default=200)
    parser.add_argument("--walk-forward-days", type=int, default=7)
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

