"""
tests/test_data_processing.py
==============================
Unit tests for the data_processing module.

Run with:
  python -m pytest tests/ -v
"""

import sys
import os
import io
import pytest
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_processing import load_csv, get_data_summary, validate_upload, load_labels


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_valid_csv(n_households=3, n_months=6) -> io.StringIO:
    """Create a valid minimal CSV file as a StringIO object."""
    rows = ["household_id,month,consumption_kwh"]
    hh_ids = [f"HH{i:03d}" for i in range(1, n_households + 1)]
    months = [f"2023-{m:02d}" for m in range(1, n_months + 1)]
    for hh in hh_ids:
        for m in months:
            rows.append(f"{hh},{m},{100 + np.random.uniform(-10, 10):.2f}")
    return io.StringIO("\n".join(rows))


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestLoadCsv:

    def test_load_valid_csv(self):
        """A well-formed CSV should load without errors."""
        df = load_csv(_make_valid_csv())
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3 * 6  # 3 households × 6 months
        assert "household_id" in df.columns
        assert "month" in df.columns
        assert "consumption_kwh" in df.columns

    def test_missing_required_column(self):
        """Missing 'consumption_kwh' column should raise ValueError."""
        bad_csv = io.StringIO("household_id,month\nHH001,2023-01\n")
        with pytest.raises(ValueError, match="missing"):
            load_csv(bad_csv)

    def test_empty_file(self):
        """Empty file should raise ValueError."""
        empty = io.StringIO("")
        with pytest.raises(ValueError):
            load_csv(empty)

    def test_column_mapping(self):
        """Column mapping should rename columns correctly."""
        csv = io.StringIO(
            "HouseholdID,Period,kWh\n"
            "HH001,2023-01,120.5\n"
            "HH001,2023-02,130.0\n"
        )
        mapping = {"HouseholdID": "household_id", "Period": "month", "kWh": "consumption_kwh"}
        df = load_csv(csv, column_mapping=mapping)
        assert "household_id" in df.columns
        assert "consumption_kwh" in df.columns

    def test_negative_consumption_becomes_nan(self):
        """Negative consumption values should be set to NaN."""
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n"
            "HH001,2023-01,-50.0\n"
            "HH001,2023-02,120.0\n"
        )
        df = load_csv(csv)
        neg_rows = df[df["data_quality_flag"] == "invalid_negative"]
        assert len(neg_rows) >= 1
        assert df.loc[df["data_quality_flag"] == "invalid_negative", "consumption_kwh"].isna().all()

    def test_zero_reading_flagged(self):
        """Zero consumption should be flagged but kept."""
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n"
            "HH001,2023-01,0.0\n"
            "HH001,2023-02,120.0\n"
        )
        df = load_csv(csv)
        zero_rows = df[df["data_quality_flag"] == "zero_reading"]
        assert len(zero_rows) == 1
        assert zero_rows.iloc[0]["consumption_kwh"] == 0.0

    def test_non_numeric_consumption_becomes_nan(self):
        """Non-numeric consumption strings should become NaN."""
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n"
            "HH001,2023-01,abc\n"
            "HH001,2023-02,120.0\n"
        )
        df = load_csv(csv)
        assert df.iloc[0]["consumption_kwh"] != df.iloc[0]["consumption_kwh"]  # NaN != NaN

    def test_chronological_ordering(self):
        """Data should be sorted by household_id then month ascending."""
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n"
            "HH001,2023-03,130.0\n"
            "HH001,2023-01,100.0\n"
            "HH001,2023-02,115.0\n"
        )
        df = load_csv(csv)
        hh_df = df[df["household_id"] == "HH001"]
        months = hh_df["month"].tolist()
        assert months == sorted(months)

    def test_nonexistent_file_raises(self):
        """A non-existent file path should raise ValueError."""
        with pytest.raises(ValueError, match="not found"):
            load_csv("/nonexistent/path/to/file.csv")


class TestGetDataSummary:

    def test_summary_keys(self):
        """Summary dict should contain all required keys."""
        df = load_csv(_make_valid_csv(3, 6))
        summary = get_data_summary(df)
        required_keys = [
            "total_readings", "total_households", "month_range",
            "missing_readings", "zero_readings", "mean_consumption_kwh",
        ]
        for key in required_keys:
            assert key in summary, f"Missing key: {key}"

    def test_total_counts(self):
        """Total readings and households should match the data."""
        df = load_csv(_make_valid_csv(5, 12))
        summary = get_data_summary(df)
        assert summary["total_readings"] == 5 * 12
        assert summary["total_households"] == 5


class TestValidateUpload:

    def test_too_few_rows(self):
        """Dataset with fewer than min_rows should return a warning."""
        df = load_csv(_make_valid_csv(1, 2))  # Only 2 rows
        warnings = validate_upload(df, min_rows=5)
        assert any("rows" in w.lower() for w in warnings)

    def test_single_household_warning(self):
        """Single household should produce a warning."""
        df = load_csv(_make_valid_csv(1, 10))
        warnings = validate_upload(df)
        assert any("one household" in w.lower() for w in warnings)

    def test_valid_dataset_no_warnings(self):
        """A clean, large enough multi-household dataset should have no warnings."""
        df = load_csv(_make_valid_csv(5, 12))
        warnings = validate_upload(df, min_rows=5)
        assert len(warnings) == 0


class TestLoadLabels:

    def test_nonexistent_labels_returns_none(self):
        """load_labels should return None if the file doesn't exist."""
        result = load_labels("/nonexistent/labels.csv")
        assert result is None

    def test_loads_actual_labels_file(self):
        """Should load the generated sample labels file if it exists."""
        labels_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "sample_test_labels.csv"
        )
        if os.path.isfile(labels_path):
            labels = load_labels(labels_path)
            assert labels is not None
            assert "is_anomaly" in labels.columns
            assert "household_id" in labels.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
