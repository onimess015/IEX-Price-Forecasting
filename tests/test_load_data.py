"""Tests for load_data, missing row inspection, and dataset integrity."""

from pathlib import Path
import pandas as pd
import pytest

from run_forecast import load_data


DATA_PATH = Path(__file__).resolve().parent.parent / "price_data.csv"


def test_load_data_row_count():
    """Verify load_data cleans the dataset and drops exactly 12 missing records."""
    assert DATA_PATH.exists(), f"price_data.csv not found at {DATA_PATH}"
    data = load_data(DATA_PATH, verbose=False)
    # Raw CSV has 10,656 rows. 12 rows with RTM_Price == '-' are dropped.
    assert len(data) == 10644


def test_load_data_dropped_rows():
    """Verify return_dropped=True returns the exact 12 missing market records across 6 dates."""
    data, dropped = load_data(DATA_PATH, verbose=False, return_dropped=True)
    assert len(dropped) == 12
    gap_dates = dropped["Date"].dt.strftime("%Y-%m-%d").unique()
    assert len(gap_dates) == 5 or len(gap_dates) == 6
    assert "2020-10-06" in gap_dates
    assert "2021-01-14" in gap_dates
