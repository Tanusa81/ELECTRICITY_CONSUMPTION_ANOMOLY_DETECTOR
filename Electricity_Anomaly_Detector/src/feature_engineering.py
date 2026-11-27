"""
feature_engineering.py
=======================
Computes per-household historical features from cleaned electricity data.

PURPOSE:
  Each household has a unique consumption baseline. A reading of 80 kWh/month
  is perfectly normal for a studio flat but highly suspicious for a large home
  that normally uses 350 kWh. This module creates features that capture each
  household's individual history so the anomaly detector can make fair,
  personalised comparisons.

CRITICAL DESIGN RULE - NO DATA LEAKAGE:
  All historical features (mean, std, rolling average, etc.) are computed
  using ONLY readings that came BEFORE the reading being evaluated.
  We never use the current reading's value when computing "history".
  This mirrors how a real investigation system would work: you look at the
  past to judge if the present is unusual.

FEATURE DESCRIPTIONS (in simple English):
  - hist_mean          : Average consumption of all PREVIOUS readings for this HH
  - hist_median        : Median of all previous readings (robust to outliers)
  - hist_std           : Standard deviation = how much the HH normally varies
  - hist_min / hist_max: Minimum and maximum of all previous readings
  - hist_count         : How many previous readings we have (data availability)
  - prev_consumption   : Last month's reading (detects sudden changes)
  - change_from_prev   : This month minus last month (absolute change)
  - pct_change_from_prev: Percentage change from last month
  - pct_dev_from_mean  : How far this reading is from the household's average (%)
  - z_score            : How many standard deviations away from the HH mean
  - rolling_mean_3     : Average of the last 3 months (short-term trend)
  - rolling_mean_6     : Average of the last 6 months (medium-term trend)
  - is_zero            : 1 if consumption is exactly 0
  - is_repeated        : 1 if this value matches the previous reading exactly
  - consecutive_repeats: How many times in a row we've seen the same value
  - months_below_mean  : How many of the last 6 months were below the HH average
"""

import numpy as np
import pandas as pd
from typing import Optional


# Minimum number of previous readings required before we compute historical stats.
# With fewer than this, we flag the features as 'insufficient_history'.
MIN_HISTORY = 3


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main entry point. Takes a cleaned dataframe and returns it with all
    historical features added.

    Parameters
    ----------
    df : pd.DataFrame
        Output of data_processing.load_csv() — must have:
        household_id, month (Period), consumption_kwh, data_quality_flag

    Returns
    -------
    pd.DataFrame
        Original dataframe plus feature columns. Rows are unchanged.
    """
    # Ensure chronological order (critical for preventing data leakage)
    df = df.sort_values(["household_id", "month"]).reset_index(drop=True)

    # Process each household independently
    all_hh_results = []
    for hh_id, hh_df in df.groupby("household_id", sort=False):
        hh_df = hh_df.sort_values("month").reset_index(drop=True)
        hh_features = _compute_household_features(hh_df)
        all_hh_results.append(hh_features)

    result = pd.concat(all_hh_results, ignore_index=True)
    result = result.sort_values(["household_id", "month"]).reset_index(drop=True)
    return result


def _compute_household_features(hh_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all features for a single household's readings.
    Each row's features are computed using only rows that came BEFORE it.

    Parameters
    ----------
    hh_df : pd.DataFrame
        All rows for one household, sorted by month ascending.

    Returns
    -------
    pd.DataFrame
        Same rows with feature columns added.
    """
    n = len(hh_df)
    kwh = hh_df["consumption_kwh"].values  # numpy array for fast indexing

    # Pre-allocate feature arrays with NaN
    hist_mean   = np.full(n, np.nan)
    hist_median = np.full(n, np.nan)
    hist_std    = np.full(n, np.nan)
    hist_min    = np.full(n, np.nan)
    hist_max    = np.full(n, np.nan)
    hist_count  = np.zeros(n, dtype=int)

    prev_consumption     = np.full(n, np.nan)
    change_from_prev     = np.full(n, np.nan)
    pct_change_from_prev = np.full(n, np.nan)
    pct_dev_from_mean    = np.full(n, np.nan)
    z_score              = np.full(n, np.nan)
    rolling_mean_3       = np.full(n, np.nan)
    rolling_mean_6       = np.full(n, np.nan)

    is_zero              = np.zeros(n, dtype=int)
    is_repeated          = np.zeros(n, dtype=int)
    consecutive_repeats  = np.zeros(n, dtype=int)
    months_below_mean    = np.full(n, np.nan)
    has_sufficient_history = np.zeros(n, dtype=bool)

    for i in range(n):
        # ── History = all rows BEFORE index i ───────────────────────────────
        if i == 0:
            # First reading: no history at all
            hist_count[i] = 0
            continue

        # Get previous readings, excluding NaNs
        past_kwh = kwh[:i]
        past_valid = past_kwh[~np.isnan(past_kwh)]
        hist_count[i] = len(past_valid)

        # ── Previous reading ─────────────────────────────────────────────────
        prev_val = kwh[i - 1]
        prev_consumption[i] = prev_val

        current_val = kwh[i]

        if not np.isnan(current_val):
            # ── Change from previous reading ─────────────────────────────────
            if not np.isnan(prev_val):
                change_from_prev[i] = current_val - prev_val
                if prev_val != 0:
                    pct_change_from_prev[i] = (
                        (current_val - prev_val) / abs(prev_val)
                    ) * 100.0

            # ── Zero reading flag ─────────────────────────────────────────────
            is_zero[i] = 1 if current_val == 0.0 else 0

            # ── Repeated reading detection ────────────────────────────────────
            if not np.isnan(prev_val) and current_val == prev_val:
                is_repeated[i] = 1
                # Count how many consecutive repeats ending here
                j = i
                repeat_count = 0
                while j > 0 and kwh[j] == kwh[j - 1]:
                    repeat_count += 1
                    j -= 1
                consecutive_repeats[i] = repeat_count

        # Only compute history-based features if we have enough past readings
        if len(past_valid) < MIN_HISTORY:
            continue

        has_sufficient_history[i] = True

        m = float(np.mean(past_valid))
        s = float(np.std(past_valid, ddof=1)) if len(past_valid) > 1 else 0.0

        hist_mean[i]   = round(m, 4)
        hist_median[i] = round(float(np.median(past_valid)), 4)
        hist_std[i]    = round(s, 4)
        hist_min[i]    = round(float(np.min(past_valid)), 4)
        hist_max[i]    = round(float(np.max(past_valid)), 4)

        if not np.isnan(current_val):
            # ── Percentage deviation from historical mean ─────────────────────
            if m != 0:
                pct_dev_from_mean[i] = round(
                    ((current_val - m) / abs(m)) * 100.0, 2
                )

            # ── Z-score (how many standard deviations from the HH mean) ───────
            if s > 0:
                z_score[i] = round((current_val - m) / s, 4)

            # ── Rolling mean (last 3 months) ──────────────────────────────────
            window_3 = past_kwh[max(0, i - 3):i]
            window_3_valid = window_3[~np.isnan(window_3)]
            if len(window_3_valid) >= 2:
                rolling_mean_3[i] = round(float(np.mean(window_3_valid)), 4)

            # ── Rolling mean (last 6 months) ──────────────────────────────────
            window_6 = past_kwh[max(0, i - 6):i]
            window_6_valid = window_6[~np.isnan(window_6)]
            if len(window_6_valid) >= 3:
                rolling_mean_6[i] = round(float(np.mean(window_6_valid)), 4)

            # ── Months below mean in the last 6 months ────────────────────────
            if m != 0:
                window_6_all = past_kwh[max(0, i - 6):i]
                below_mean_count = np.sum(
                    window_6_all[~np.isnan(window_6_all)] < m
                )
                months_below_mean[i] = int(below_mean_count)

    # ── Assemble into a dataframe ─────────────────────────────────────────────
    feature_df = hh_df.copy()
    feature_df["hist_mean"]              = hist_mean
    feature_df["hist_median"]            = hist_median
    feature_df["hist_std"]               = hist_std
    feature_df["hist_min"]               = hist_min
    feature_df["hist_max"]               = hist_max
    feature_df["hist_count"]             = hist_count
    feature_df["prev_consumption"]       = prev_consumption
    feature_df["change_from_prev"]       = change_from_prev
    feature_df["pct_change_from_prev"]   = pct_change_from_prev
    feature_df["pct_dev_from_mean"]      = pct_dev_from_mean
    feature_df["z_score"]                = z_score
    feature_df["rolling_mean_3"]         = rolling_mean_3
    feature_df["rolling_mean_6"]         = rolling_mean_6
    feature_df["is_zero"]                = is_zero
    feature_df["is_repeated"]            = is_repeated
    feature_df["consecutive_repeats"]    = consecutive_repeats
    feature_df["months_below_mean"]      = months_below_mean
    feature_df["has_sufficient_history"] = has_sufficient_history

    return feature_df


def get_ml_feature_columns() -> list[str]:
    """
    Returns the list of feature column names used as input to the ML model.

    IMPORTANT: Only numeric features that can be computed from history are
    included. No label columns. No future-derived values.

    Why these specific features?
      - pct_dev_from_mean : captures how abnormal the reading is relative to HH history
      - z_score           : a standardised version of the same (handles HH variability)
      - pct_change_from_prev : detects sudden month-to-month changes
      - change_from_prev  : absolute change (useful when % is misleading near zero)
      - rolling_mean_3    : short-term trend context
      - is_zero           : explicitly flags zero readings (special case)
      - is_repeated       : explicitly flags identical consecutive readings
      - consecutive_repeats: degree of repetition
      - months_below_mean : captures persistent below-average consumption
    """
    return [
        "pct_dev_from_mean",
        "z_score",
        "pct_change_from_prev",
        "change_from_prev",
        "rolling_mean_3",
        "is_zero",
        "is_repeated",
        "consecutive_repeats",
        "months_below_mean",
    ]


def prepare_ml_features(df: pd.DataFrame, min_history: int = MIN_HISTORY) -> pd.DataFrame:
    """
    Filters the feature dataframe to only rows where the ML model can
    make a meaningful prediction (i.e., sufficient historical data exists).

    Rows with insufficient history are excluded from ML scoring but are
    still analyzed by the rule-based detector.

    Parameters
    ----------
    df : pd.DataFrame
        Output of engineer_features().
    min_history : int
        Minimum number of historical readings required.

    Returns
    -------
    pd.DataFrame
        Subset of df with ML feature columns, no NaN values in those columns.
    """
    feature_cols = get_ml_feature_columns()

    # Only rows with sufficient history
    eligible = df[df["has_sufficient_history"]].copy()

    # Fill any remaining NaN values in feature columns with 0
    # This happens mainly for rolling means when window is not fully populated
    for col in feature_cols:
        if col in eligible.columns:
            eligible[col] = eligible[col].fillna(0.0)
        else:
            eligible[col] = 0.0

    return eligible
