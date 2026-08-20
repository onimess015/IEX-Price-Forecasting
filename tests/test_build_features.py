"""Tests for calendar-based lag feature engineering vs positional shift."""

import numpy as np
import pandas as pd
import pytest

from run_forecast import _lag_by_calendar, build_features


def create_synthetic_data_with_gaps() -> pd.DataFrame:
    """Create a 10-day synthetic dataset with a 2-block gap on Day 3 (Block 5 and 6)."""
    dates = pd.date_range("2020-10-01", periods=10, freq="D")
    records = []
    for d in dates:
        for b in range(1, 97):
            # Create a 2-block outage on 2020-10-03 blocks 5 and 6
            if d == pd.Timestamp("2020-10-03") and b in (5, 6):
                continue
            records.append({
                "Date": d,
                "TimeblockId": b,
                "DAM_Price": float(2000 + b * 10),
                "DAM_Purchase_Bid": float(5000 + b),
                "DAM_Selling_Bid": float(4800 + b),
                "RTM_Price": float((d.day * 1000) + (b * 10)),
                "RTM_Purchase_Bid": float(5000 + b * 2),
                "RTM_Selling_Bid": float(4800 + b * 2),
                "Demand": int(100000 + b * 100),
                "HolidayId": 0,
            })
    return pd.DataFrame(records)


def test_calendar_lag_accuracy_with_gaps():
    """Verify that _lag_by_calendar correctly fetches previous-week same-block regardless of row deletions."""
    df = create_synthetic_data_with_gaps()

    # Calculate 7-day lag using calendar join
    calendar_sdlw = _lag_by_calendar(df, ["RTM_Price"], days=7, suffix="_SDLW")

    # On Day 9 (2020-10-09), block 10 should fetch Day 2 (2020-10-02) block 10
    day9_block10_idx = df[(df["Date"] == "2020-10-09") & (df["TimeblockId"] == 10)].index[0]
    expected_val = (2 * 1000) + (10 * 10)  # Day 2 block 10 price = 2100
    assert calendar_sdlw.loc[day9_block10_idx, "RTM_Price_SDLW"] == expected_val

    # Positional shift(96 * 7 = 672) shifts across the 2 dropped rows of Day 3,
    # so it fetches Day 2 block 8 (2080) instead of block 10 (2100)!
    positional_shift_val = df["RTM_Price"].shift(96 * 7).loc[day9_block10_idx]
    assert positional_shift_val == 2080.0
    assert calendar_sdlw.loc[day9_block10_idx, "RTM_Price_SDLW"] != positional_shift_val


def test_build_features_output_shape():
    """Verify that build_features handles synthetic data cleanly."""
    df = create_synthetic_data_with_gaps()
    features, target = build_features(df, lag_days=7)
    assert len(features) == len(target)
    assert "RTM_Price_PD" in features.columns
    assert "RTM_Price_SDLW" in features.columns
    assert not features.isna().any().any()
    assert not target.isna().any()
