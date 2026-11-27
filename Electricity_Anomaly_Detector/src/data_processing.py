"""
data_processing.py
==================
Handles loading, validating, and cleaning electricity consumption data.

WHAT THIS MODULE DOES:
  1. Loads a CSV file from disk or from an uploaded Streamlit file object.
  2. Validates that the required columns are present.
  3. Applies a user-supplied column-name mapping (so uploaded files with
     different column names still work).
  4. Parses the 'month' column into a proper datetime.
  5. Cleans bad values (negative consumption, impossible numbers).
  6. Provides a summary of what was loaded.

DESIGN DECISIONS:
  - This module has NO knowledge of anomaly detection or machine learning.
    It only deals with raw data quality.
  - We never execute uploaded files.
  - We never expose absolute local paths in error messages shown to users.
  - All exceptions are caught and re-raised with user-friendly messages.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Union
import io


# ── Column name constants ─────────────────────────────────────────────────────
# These are the column names our system expects internally.
REQUIRED_COLUMNS = ["household_id", "month", "consumption_kwh"]
OPTIONAL_COLUMNS = ["meter_type", "location_type"]

# Maximum consumption we consider plausible for a single household per month.
# 10,000 kWh/month is extremely high but possible for industrial misclassification.
MAX_PLAUSIBLE_KWH = 10_000.0
MIN_PLAUSIBLE_KWH = 0.0      # Zero IS a valid (though unusual) reading


def load_csv(
    source: Union[str, io.BytesIO, io.StringIO],
    column_mapping: Optional[dict] = None
) -> pd.DataFrame:
    """
    Load a CSV from a file path or an uploaded file object.

    Parameters
    ----------
    source : str or file-like object
        Either an absolute path to a CSV file, or a Streamlit UploadedFile
        (which behaves like a BytesIO/StringIO object).
    column_mapping : dict, optional
        Maps column names in the uploaded file to our internal column names.
        Example: {"HouseholdID": "household_id", "kWh": "consumption_kwh"}

    Returns
    -------
    pd.DataFrame
        Cleaned and validated dataframe ready for feature engineering.

    Raises
    ------
    ValueError
        If required columns are missing after applying the mapping, or if
        the file cannot be parsed as a CSV.
    """
    # ── Step 1: Read the raw CSV ──────────────────────────────────────────────
    try:
        if isinstance(source, str):
            # It's a file path — check it exists first
            if not os.path.isfile(source):
                raise ValueError(
                    "The data file was not found. Please check the file path."
                )
            df = pd.read_csv(source, low_memory=False)
        else:
            # It's a file-like object (Streamlit upload)
            df = pd.read_csv(source, low_memory=False)
    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded file appears to be empty.")
    except pd.errors.ParserError as exc:
        raise ValueError(f"Could not parse the file as CSV. Details: {exc}")
    except Exception as exc:
        # Do not expose local file paths in the error message
        raise ValueError(f"Failed to read the data file: {exc}") from exc

    # ── Step 2: Apply column mapping ──────────────────────────────────────────
    if column_mapping:
        # Only rename columns that actually exist in the dataframe
        actual_mapping = {
            old: new
            for old, new in column_mapping.items()
            if old in df.columns
        }
        df = df.rename(columns=actual_mapping)

    # ── Step 3: Validate required columns ────────────────────────────────────
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"The following required columns are missing: {missing}. "
            f"Available columns are: {list(df.columns)}. "
            "Use the column-mapping feature to match your file's column names."
        )

    # ── Step 4: Parse and validate the 'month' column ────────────────────────
    df = _parse_month_column(df)

    # ── Step 5: Validate and clean consumption values ─────────────────────────
    df = _clean_consumption(df)

    # ── Step 6: Clean household IDs ───────────────────────────────────────────
    df["household_id"] = df["household_id"].astype(str).str.strip()
    if df["household_id"].isnull().any():
        raise ValueError("Some rows have missing household IDs. Please check the data.")

    # ── Step 7: Sort chronologically within each household ────────────────────
    df = df.sort_values(["household_id", "month"]).reset_index(drop=True)

    return df


def _parse_month_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse the 'month' column into a pandas Period (Year-Month).
    Accepts formats like '2023-01', '2023-01-01', 'Jan-2023', '01/2023', etc.
    """
    try:
        # Try parsing as datetime first, then convert to period
        df["month"] = pd.to_datetime(df["month"])
        df["month"] = df["month"].dt.to_period("M")
    except Exception:
        try:
            # Try parsing as Period directly
            df["month"] = df["month"].astype(str).apply(
                lambda x: pd.Period(x, freq="M")
            )
        except Exception as exc:
            raise ValueError(
                f"Could not parse the 'month' column. "
                f"Expected formats: '2023-01', '2023-01-01', etc. Error: {exc}"
            ) from exc

    if df["month"].isnull().any():
        n_bad = df["month"].isnull().sum()
        raise ValueError(
            f"{n_bad} row(s) in the 'month' column could not be parsed. "
            "Please check for blank or malformed date values."
        )
    return df


def _clean_consumption(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and clean the consumption_kwh column.

    Rules:
      - Convert to numeric; rows that cannot be converted are flagged.
      - Negative values are invalid (set to NaN and flagged).
      - Values above MAX_PLAUSIBLE_KWH are flagged as suspect but kept.
      - Zero IS a valid reading (unoccupied, supply cut, etc.).
      - NaN values after conversion are kept (not silently dropped) so the
        feature engineering step can handle them explicitly.
    """
    original_len = len(df)

    # Convert to numeric; non-numeric strings become NaN
    df["consumption_kwh"] = pd.to_numeric(df["consumption_kwh"], errors="coerce")

    n_non_numeric = df["consumption_kwh"].isnull().sum()
    if n_non_numeric > 0:
        print(
            f"[data_processing] WARNING: {n_non_numeric}/{original_len} rows "
            "have non-numeric consumption values. These will be treated as "
            "missing readings."
        )

    # Flag negative consumption (physically impossible)
    neg_mask = df["consumption_kwh"] < 0
    if neg_mask.any():
        n_neg = neg_mask.sum()
        print(
            f"[data_processing] WARNING: {n_neg} rows have negative consumption. "
            "These are invalid and will be set to NaN."
        )
        df.loc[neg_mask, "consumption_kwh"] = np.nan

    # Flag implausibly high values — keep them but warn
    high_mask = df["consumption_kwh"] > MAX_PLAUSIBLE_KWH
    if high_mask.any():
        n_high = high_mask.sum()
        print(
            f"[data_processing] INFO: {n_high} rows have consumption > "
            f"{MAX_PLAUSIBLE_KWH} kWh/month. These are kept but may warrant "
            "verification."
        )

    # Add a data-quality flag column (useful for explanations later)
    df["data_quality_flag"] = "ok"
    df.loc[df["consumption_kwh"].isnull(), "data_quality_flag"] = "missing"
    df.loc[neg_mask, "data_quality_flag"] = "invalid_negative"
    df.loc[high_mask, "data_quality_flag"] = "suspect_high"
    df.loc[df["consumption_kwh"] == 0.0, "data_quality_flag"] = "zero_reading"

    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Returns a dictionary of summary statistics about the loaded dataset.
    Used by the Streamlit dashboard to populate the Overview page.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe returned by load_csv().

    Returns
    -------
    dict
        Summary statistics (counts, ranges, quality flags, etc.)
    """
    n_households = df["household_id"].nunique()
    n_readings = len(df)
    n_missing = df["consumption_kwh"].isnull().sum()
    n_zero = (df["consumption_kwh"] == 0.0).sum()

    month_range_start = str(df["month"].min())
    month_range_end = str(df["month"].max())

    quality_counts = df["data_quality_flag"].value_counts().to_dict()

    return {
        "total_readings": n_readings,
        "total_households": n_households,
        "month_range": f"{month_range_start} to {month_range_end}",
        "missing_readings": int(n_missing),
        "zero_readings": int(n_zero),
        "data_quality_breakdown": quality_counts,
        "mean_consumption_kwh": round(df["consumption_kwh"].mean(), 2),
        "median_consumption_kwh": round(df["consumption_kwh"].median(), 2),
        "min_consumption_kwh": round(df["consumption_kwh"].min(), 2),
        "max_consumption_kwh": round(df["consumption_kwh"].max(), 2),
    }


def validate_upload(df: pd.DataFrame, min_rows: int = 5) -> list[str]:
    """
    Additional validation checks for user-uploaded data.
    Returns a list of warning strings (empty list = all OK).

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe returned by load_csv().
    min_rows : int
        Minimum number of rows needed for meaningful analysis.
    """
    warnings = []

    if len(df) < min_rows:
        warnings.append(
            f"The dataset has only {len(df)} rows. "
            f"At least {min_rows} rows are recommended for meaningful analysis."
        )

    if df["household_id"].nunique() == 1:
        warnings.append(
            "Only one household is present. Household-level comparisons will "
            "not be meaningful."
        )

    # Check that each household has at least a few readings
    hh_counts = df.groupby("household_id").size()
    small_hh = hh_counts[hh_counts < 3]
    if len(small_hh) > 0:
        warnings.append(
            f"{len(small_hh)} household(s) have fewer than 3 readings. "
            "Historical feature calculations will be limited for these households."
        )

    return warnings


def load_labels(labels_path: str) -> Optional[pd.DataFrame]:
    """
    Load ground-truth anomaly labels from a separate CSV file.
    Returns None if the file does not exist (normal situation for real-world data).

    IMPORTANT: Labels are ONLY used for evaluation, never as model input features.
    """
    if not os.path.isfile(labels_path):
        return None
    try:
        labels = pd.read_csv(labels_path)
        labels["month"] = labels["month"].astype(str)
        return labels
    except Exception as exc:
        print(f"[data_processing] Could not load labels file: {exc}")
        return None
