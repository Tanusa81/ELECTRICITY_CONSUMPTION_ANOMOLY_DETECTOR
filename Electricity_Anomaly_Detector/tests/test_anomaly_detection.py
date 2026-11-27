"""
tests/test_anomaly_detection.py
================================
Unit tests for feature engineering and anomaly detection modules.

Run with:
  python -m pytest tests/ -v
"""

import sys
import os
import io
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_processing import load_csv
from src.feature_engineering import engineer_features, get_ml_feature_columns, prepare_ml_features
from src.anomaly_detection import (
    apply_rule_based_detector, run_full_detection_pipeline, DEFAULT_CONFIG
)
from src.explanations import generate_explanation
from src.prioritization import compute_priority_score, add_priority_scores
from src.feedback import initialize_database, record_feedback, get_all_feedback, VALID_OUTCOMES


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_df(n_households=3, n_months=12, seed=42) -> pd.DataFrame:
    """Create a clean multi-household dataframe for testing."""
    np.random.seed(seed)
    rows = []
    for hh in [f"HH{i:03d}" for i in range(1, n_households + 1)]:
        baseline = np.random.uniform(100, 300)
        for m in range(1, n_months + 1):
            kwh = baseline * (1 + np.random.normal(0, 0.05))
            rows.append({
                "household_id": hh,
                "month": f"2023-{m:02d}",
                "consumption_kwh": round(max(kwh, 1.0), 2),
            })
    csv_content = pd.DataFrame(rows).to_csv(index=False)
    return load_csv(io.StringIO(csv_content))


# ── Feature Engineering Tests ─────────────────────────────────────────────────

class TestFeatureEngineering:

    def test_features_added(self):
        """engineer_features should add the expected feature columns."""
        df = _make_df(3, 12)
        df_feat = engineer_features(df)
        expected_features = [
            "hist_mean", "hist_median", "hist_std",
            "pct_dev_from_mean", "z_score",
            "is_zero", "is_repeated", "consecutive_repeats",
        ]
        for col in expected_features:
            assert col in df_feat.columns, f"Missing feature: {col}"

    def test_no_data_leakage(self):
        """hist_mean for row i should only use data from rows before i."""
        df = _make_df(1, 10)
        df_feat = engineer_features(df)
        hh_df = df_feat[df_feat["household_id"] == "HH001"].sort_values("month").reset_index(drop=True)

        # For row index 5 (which has 5 prior readings), hist_mean should equal
        # the mean of the FIRST 5 consumption values
        if len(hh_df) > 5 and hh_df.loc[5, "has_sufficient_history"]:
            expected_mean = hh_df.loc[:4, "consumption_kwh"].mean()
            actual_mean = hh_df.loc[5, "hist_mean"]
            assert abs(expected_mean - actual_mean) < 1e-3, \
                f"Data leakage detected! Expected {expected_mean:.4f}, got {actual_mean:.4f}"

    def test_first_row_no_history(self):
        """First row for each household should have hist_count=0."""
        df = _make_df(2, 6)
        df_feat = engineer_features(df)
        for hh in df_feat["household_id"].unique():
            first_row = df_feat[df_feat["household_id"] == hh].sort_values("month").iloc[0]
            assert first_row["hist_count"] == 0

    def test_is_zero_flag(self):
        """is_zero should be 1 for zero consumption, 0 otherwise."""
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n" +
            "\n".join([f"HH001,2023-{m:02d},{100 if m != 5 else 0}" for m in range(1, 13)])
        )
        df = load_csv(csv)
        df_feat = engineer_features(df)
        hh = df_feat[df_feat["household_id"] == "HH001"].sort_values("month").reset_index(drop=True)
        assert hh.iloc[4]["is_zero"] == 1    # Month 5 = zero
        assert hh.iloc[0]["is_zero"] == 0    # Month 1 = normal

    def test_repeated_reading_detected(self):
        """is_repeated should be 1 when two consecutive readings are identical."""
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n" +
            "HH001,2023-01,150.0\n" +
            "HH001,2023-02,150.0\n" +
            "HH001,2023-03,155.0\n"
        )
        df = load_csv(csv)
        df_feat = engineer_features(df)
        hh = df_feat[df_feat["household_id"] == "HH001"].sort_values("month").reset_index(drop=True)
        assert hh.iloc[1]["is_repeated"] == 1   # Row 2 repeats row 1
        assert hh.iloc[2]["is_repeated"] == 0   # Row 3 is different

    def test_ml_feature_columns_no_nan_after_prepare(self):
        """prepare_ml_features should return no NaN values in feature columns."""
        df = _make_df(5, 12)
        df_feat = engineer_features(df)
        df_ml = prepare_ml_features(df_feat)
        feature_cols = get_ml_feature_columns()
        for col in feature_cols:
            assert df_ml[col].isnull().sum() == 0, \
                f"NaN values found in feature column: {col}"


# ── Rule-Based Detector Tests ─────────────────────────────────────────────────

class TestRuleBasedDetector:

    def test_large_drop_flagged(self):
        """A reading far below the household mean should be flagged."""
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n" +
            "\n".join([f"HH001,2023-{m:02d},{200}" for m in range(1, 7)]) +
            "\nHH001,2023-07,20.0\n"   # ~90% drop
        )
        df = load_csv(csv)
        df_feat = engineer_features(df)
        df_results = apply_rule_based_detector(df_feat)
        drop_row = df_results[df_results["month"].astype(str) == "2023-07"]
        assert drop_row.iloc[0]["rule_flag_large_drop"] == 1

    def test_zero_reading_flagged(self):
        """Zero reading should trigger the zero flag."""
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n" +
            "\n".join([f"HH001,2023-{m:02d},{100}" for m in range(1, 6)]) +
            "\nHH001,2023-06,0.0\n"
        )
        df = load_csv(csv)
        df_feat = engineer_features(df)
        df_results = apply_rule_based_detector(df_feat)
        zero_row = df_results[df_results["month"].astype(str) == "2023-06"]
        assert zero_row.iloc[0]["rule_flag_zero"] == 1

    def test_normal_reading_not_flagged(self):
        """Readings within the normal range should not be flagged."""
        # All readings at 200 kWh ± 5%
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n" +
            "\n".join([f"HH001,2023-{m:02d},{200 + (m * 2)}" for m in range(1, 13)])
        )
        df = load_csv(csv)
        df_feat = engineer_features(df)
        df_results = apply_rule_based_detector(df_feat)
        # No row with sufficient history should have rule_anomaly == 1
        with_history = df_results[df_results["has_sufficient_history"]]
        assert with_history["rule_anomaly"].sum() == 0

    def test_rule_reasons_populated(self):
        """Flagged rows should have non-empty rule_reasons."""
        csv = io.StringIO(
            "household_id,month,consumption_kwh\n" +
            "\n".join([f"HH001,2023-{m:02d},{200}" for m in range(1, 8)]) +
            "\nHH001,2023-08,10.0\n"
        )
        df = load_csv(csv)
        df_feat = engineer_features(df)
        df_results = apply_rule_based_detector(df_feat)
        flagged = df_results[df_results["rule_anomaly"] == 1]
        if not flagged.empty:
            assert all(len(r) > 0 for r in flagged["rule_reasons"])


# ── Full Pipeline Test ────────────────────────────────────────────────────────

class TestFullPipeline:

    def test_pipeline_runs_without_error(self):
        """The full pipeline should complete without raising exceptions."""
        df = _make_df(5, 12)
        df_results = run_full_detection_pipeline(df, retrain=True)
        assert "combined_anomaly" in df_results.columns
        assert "detection_method" in df_results.columns
        assert len(df_results) == len(df)

    def test_combined_anomaly_is_binary(self):
        """combined_anomaly should only contain 0 and 1."""
        df = _make_df(3, 12)
        df_results = run_full_detection_pipeline(df, retrain=True)
        assert set(df_results["combined_anomaly"].unique()).issubset({0, 1})


# ── Explanation Tests ─────────────────────────────────────────────────────────

class TestExplanations:

    def test_explanation_has_required_keys(self):
        """generate_explanation should return a dict with all required keys."""
        df = _make_df(3, 12)
        df_results = run_full_detection_pipeline(df, retrain=True)
        flagged = df_results[df_results["combined_anomaly"] == 1]
        if flagged.empty:
            pytest.skip("No flagged rows available for explanation test.")
        row = flagged.iloc[0]
        explanation = generate_explanation(row)
        required_keys = [
            "household_id", "month", "summary",
            "indicators", "possible_explanations", "recommended_action",
            "detection_method",
        ]
        for key in required_keys:
            assert key in explanation, f"Missing key: {key}"

    def test_explanation_summary_is_nonempty(self):
        """Summary text should never be empty."""
        df = _make_df(5, 12)
        df_results = run_full_detection_pipeline(df, retrain=True)
        from src.explanations import explain_all_flagged
        explanations = explain_all_flagged(df_results)
        for e in explanations:
            assert len(e["summary"]) > 0


# ── Priority Tests ────────────────────────────────────────────────────────────

class TestPrioritization:

    def test_zero_reading_gets_high_priority(self):
        """A zero reading should score high due to the zero_reading bonus."""
        from src.prioritization import DEFAULT_WEIGHTS
        row = pd.Series({
            "combined_anomaly": 1,
            "is_zero": 1,
            "consecutive_repeats": 0,
            "pct_dev_from_mean": -95.0,
            "rule_anomaly": 1,
            "if_anomaly": 1,
            "hist_count": 10,
            "months_below_mean": 0,
            "data_quality_flag": "zero_reading",
        })
        result = compute_priority_score(row)
        assert result["score"] >= DEFAULT_WEIGHTS["zero_reading"]
        assert result["category"] in ("High", "Medium", "Low")

    def test_normal_row_gets_zero_priority(self):
        """A non-anomalous row should get 'N/A' priority."""
        df = _make_df(3, 12)
        df_results = run_full_detection_pipeline(df, retrain=True)
        df_priority = add_priority_scores(df_results)
        normal_rows = df_priority[df_priority["combined_anomaly"] == 0]
        if not normal_rows.empty:
            assert (normal_rows["priority_category"] == "N/A").all()


# ── Feedback Tests ────────────────────────────────────────────────────────────

class TestFeedback:

    def test_record_valid_feedback(self):
        """A valid feedback entry should be stored and retrievable."""
        initialize_database()
        record_id = record_feedback(
            household_id="TEST_HH001",
            reading_month="2023-06",
            verified_outcome="normal_usage",
            model_prediction="anomaly",
            reviewer_notes="Test feedback entry",
        )
        assert isinstance(record_id, int)
        assert record_id > 0

    def test_invalid_outcome_raises(self):
        """An unrecognized outcome string should raise ValueError."""
        with pytest.raises(ValueError, match="Invalid outcome"):
            record_feedback(
                household_id="TEST_HH001",
                reading_month="2023-06",
                verified_outcome="made_up_outcome",
            )

    def test_all_valid_outcomes_accepted(self):
        """Every outcome in VALID_OUTCOMES should be accepted without error."""
        for outcome in VALID_OUTCOMES:
            record_id = record_feedback(
                household_id="TEST_COVERAGE",
                reading_month="2024-01",
                verified_outcome=outcome,
            )
            assert record_id > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
