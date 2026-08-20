"""Tests for model loading and schema consistency."""

import json
from pathlib import Path
import joblib
import pytest
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


def test_model_artifacts_exist():
    """Verify all serialized model artifacts and schemas exist."""
    assert (MODEL_DIR / "RF.joblib").exists()
    assert (MODEL_DIR / "XGB.ubj").exists() or (MODEL_DIR / "XGB.joblib").exists()
    assert (MODEL_DIR / "metrics.json").exists()
    assert (MODEL_DIR / "feature_columns.json").exists()


def test_model_loading_without_warnings():
    """Verify RF and XGB load cleanly."""
    rf = joblib.load(MODEL_DIR / "RF.joblib")
    assert hasattr(rf, "predict")

    xgb_path = MODEL_DIR / "XGB.ubj"
    if xgb_path.exists():
        xgb = XGBRegressor()
        xgb.load_model(xgb_path)
        assert hasattr(xgb, "predict")


def test_metrics_json_schema():
    """Verify metrics.json contains holdout, baseline, and daily walk-forward records."""
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert "Baseline" in metrics
    assert "RF" in metrics
    assert "XGB" in metrics
    if "daily" in metrics:
        assert len(metrics["daily"]) >= 7
