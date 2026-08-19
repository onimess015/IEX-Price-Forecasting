"""Train Random Forest and XGBoost models for RTM price forecasting."""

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
    "2020-10-02",
    "2020-10-25",
    "2020-11-14",
    "2020-12-25",
    "2020-12-31",
}


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"Date", "TimeblockId", *NUMERIC_COLUMNS}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    data["Date"] = pd.to_datetime(data["Date"], format="%d-%m-%Y", errors="coerce")
    data["TimeblockId"] = pd.to_numeric(data["TimeblockId"], errors="coerce")
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.sort_values(["Date", "TimeblockId"]).reset_index(drop=True)
    data = data.dropna(subset=["Date", "TimeblockId", "RTM_Price"])
    data[NUMERIC_COLUMNS] = data[NUMERIC_COLUMNS].ffill().bfill()
    if data[NUMERIC_COLUMNS].isna().any().any():
        raise ValueError("Numeric columns still contain missing values after cleaning")

    data["HolidayId"] = data["Date"].dt.dayofweek.ge(5).astype(int)
    data.loc[data["Date"].dt.strftime("%Y-%m-%d").isin(HOLIDAYS), "HolidayId"] = 2
    return data


def build_features(data: pd.DataFrame, lag_days: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    features = data[["TimeblockId", "HolidayId"]].copy()
    features["DAM_Price"] = data["DAM_Price"]
    features["DAM_Purchase_Bid"] = data["DAM_Purchase_Bid"]
    features["DAM_Selling_Bid"] = data["DAM_Selling_Bid"]
    for column in ("RTM_Price", "RTM_Purchase_Bid", "RTM_Selling_Bid", "Demand"):
        features[f"{column}_PD"] = data[column].shift(96)
        features[f"{column}_SDLW"] = data[column].shift(96 * lag_days)

    target = data["RTM_Price"].rename("RTM_Price_SD")
    features = pd.get_dummies(features, columns=["TimeblockId", "HolidayId"], dtype=float)
    combined = pd.concat([features, target], axis=1).dropna()
    return combined.drop(columns="RTM_Price_SD"), combined["RTM_Price_SD"]


def safe_mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.where(np.abs(actual) < 1e-8, 1.0, np.abs(actual))
    return float(np.mean(np.abs(actual - predicted) / denominator) * 100)


def report_metrics(name: str, actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    metrics = {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": safe_mape(actual, predicted),
        "R2": float(r2_score(actual, predicted)),
    }
    print(
        f"{name}: MAE={metrics['MAE']:.3f}, RMSE={metrics['RMSE']:.3f}, "
        f"MAPE={metrics['MAPE']:.2f}%, R2={metrics['R2']:.3f}"
    )
    return metrics


def train_and_export(
    data_path: Path,
    output_dir: Path,
    test_blocks: int,
    train_days: int,
    estimators: int,
) -> None:
    data = load_data(data_path)
    features, target = build_features(data)
    if len(features) <= test_blocks:
        raise ValueError("test_blocks must be smaller than the number of usable rows")

    split = len(features) - test_blocks
    train_start = max(0, split - train_days * 96)
    X_train, X_test = features.iloc[train_start:split], features.iloc[split:]
    y_train, y_test = target.iloc[train_start:split], target.iloc[split:]
    print(f"Rows: {len(data)}, usable rows: {len(features)}, features: {features.shape[1]}")
    print(f"Train rows: {len(X_train)}, test rows: {len(X_test)}")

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

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        metrics[name] = report_metrics(name, y_test.to_numpy(), predictions)
        joblib.dump(model, model_dir / f"{name}.joblib")
        result = pd.DataFrame(
            {
                "Actual RTM Price": y_test.to_numpy(),
                "Predicted RTM Price": predictions,
                "Difference": y_test.to_numpy() - predictions,
            }
        )
        result.to_csv(output_dir / f"Forecast_{name}.csv", index=False)

    (model_dir / "feature_columns.json").write_text(
        json.dumps(features.columns.tolist(), indent=2), encoding="utf-8"
    )
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("price_data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent)
    parser.add_argument("--test-blocks", type=int, default=96)
    parser.add_argument("--train-days", type=int, default=92)
    parser.add_argument("--estimators", type=int, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    train_and_export(
        data_path=arguments.data,
        output_dir=arguments.output_dir,
        test_blocks=arguments.test_blocks,
        train_days=arguments.train_days,
        estimators=arguments.estimators,
    )
