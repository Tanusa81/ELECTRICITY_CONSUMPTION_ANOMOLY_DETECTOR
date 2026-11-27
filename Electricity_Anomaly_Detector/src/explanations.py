"""
explanations.py
===============
Generates plain-English explanations for flagged anomalous readings.

PURPOSE:
  When our system flags a reading, we must be able to tell an investigator
  exactly why it was flagged, what the evidence is, and what other innocent
  explanations might exist.

  This module takes a flagged row (a pandas Series) and builds:
    1. A summary sentence
    2. Observed indicators (the specific numbers)
    3. Possible non-fraud explanations
    4. Recommended verification action

IMPORTANT ETHICAL NOTE:
  None of these explanations state or imply that tampering has occurred.
  An anomaly is a statistical observation that warrants investigation.
  The cause must be determined by a human investigator.
"""

import numpy as np
import pandas as pd
from typing import Optional


def generate_explanation(row: pd.Series) -> dict:
    """
    Generate a structured explanation for one flagged reading.

    Parameters
    ----------
    row : pd.Series
        One row from the detection results dataframe. Must contain the
        feature and detection columns produced by our pipeline.

    Returns
    -------
    dict with keys:
      - household_id
      - month
      - current_consumption
      - historical_average
      - historical_median
      - pct_deviation
      - detection_method
      - indicators
      - summary
      - possible_explanations
      - recommended_action
    """
    hh_id = str(row.get("household_id", "Unknown"))
    month = str(row.get("month", "Unknown"))
    current = row.get("consumption_kwh", np.nan)
    hist_mean = row.get("hist_mean", np.nan)
    hist_median = row.get("hist_median", np.nan)
    pct_dev = row.get("pct_dev_from_mean", np.nan)
    detection_method = row.get("detection_method", "Unknown")
    rule_reasons = row.get("rule_reasons", [])
    if isinstance(rule_reasons, str):
        # May be serialized as string in some contexts
        rule_reasons = eval(rule_reasons) if rule_reasons.startswith("[") else []

    # ── Build the list of observed indicators ─────────────────────────────────
    indicators = []

    if not _is_nan(current):
        indicators.append(f"Current consumption: {current:.2f} kWh")

    if not _is_nan(hist_mean):
        indicators.append(f"Household historical average: {hist_mean:.2f} kWh")

    if not _is_nan(hist_median):
        indicators.append(f"Household historical median: {hist_median:.2f} kWh")

    if not _is_nan(pct_dev):
        direction = "below" if pct_dev < 0 else "above"
        indicators.append(
            f"Deviation from average: {abs(pct_dev):.1f}% {direction} this household's norm"
        )

    pct_change = row.get("pct_change_from_prev", np.nan)
    if not _is_nan(pct_change):
        direction = "drop" if pct_change < 0 else "increase"
        indicators.append(
            f"Month-on-month change: {abs(pct_change):.1f}% {direction} from last month"
        )

    prev_val = row.get("prev_consumption", np.nan)
    if not _is_nan(prev_val):
        indicators.append(f"Previous month's reading: {prev_val:.2f} kWh")

    hist_count = row.get("hist_count", 0)
    indicators.append(f"Historical readings available: {int(hist_count)}")

    if row.get("is_zero", 0) == 1:
        indicators.append("⚠️  This reading is exactly zero.")

    consec = row.get("consecutive_repeats", 0)
    if consec >= 2:
        indicators.append(
            f"⚠️  This value has appeared identically for {int(consec)+1} consecutive months."
        )

    if row.get("if_anomaly", np.nan) == 1:
        if_score = row.get("if_score", np.nan)
        score_str = f" (anomaly score: {if_score:.2f})" if not _is_nan(if_score) else ""
        indicators.append(
            f"Isolation Forest flagged this reading as statistically unusual{score_str}."
        )

    # ── Build the summary sentence ─────────────────────────────────────────────
    summary = _build_summary(current, hist_mean, pct_dev, row)

    # ── Possible non-fraud explanations ───────────────────────────────────────
    possible_explanations = _build_possible_explanations(current, pct_dev, row)

    # ── Recommended action ────────────────────────────────────────────────────
    recommended_action = _build_recommended_action(row)

    return {
        "household_id": hh_id,
        "month": month,
        "current_consumption": round(float(current), 2) if not _is_nan(current) else None,
        "historical_average": round(float(hist_mean), 2) if not _is_nan(hist_mean) else None,
        "historical_median": round(float(hist_median), 2) if not _is_nan(hist_median) else None,
        "pct_deviation": round(float(pct_dev), 1) if not _is_nan(pct_dev) else None,
        "detection_method": detection_method,
        "rule_reasons": rule_reasons,
        "indicators": indicators,
        "summary": summary,
        "possible_explanations": possible_explanations,
        "recommended_action": recommended_action,
    }


def _is_nan(val) -> bool:
    """Helper: return True if val is None, NaN, or non-numeric."""
    try:
        return np.isnan(float(val))
    except (TypeError, ValueError):
        return val is None


def _build_summary(current, hist_mean, pct_dev, row: pd.Series) -> str:
    """Build the opening summary sentence."""
    parts = []

    if row.get("is_zero", 0) == 1:
        parts.append(
            "This household recorded zero consumption for this month, "
            "which is unusual for an occupied, connected property."
        )
    elif not _is_nan(pct_dev):
        if pct_dev < -60:
            parts.append(
                f"Consumption is substantially below this household's historical average "
                f"({abs(pct_dev):.0f}% lower than normal). "
                "This is a significant downward deviation."
            )
        elif pct_dev < -30:
            parts.append(
                f"Consumption is moderately below this household's historical average "
                f"({abs(pct_dev):.0f}% lower than normal)."
            )
        elif pct_dev > 150:
            parts.append(
                f"Consumption is far above this household's historical average "
                f"({pct_dev:.0f}% higher than normal). "
                "This is a significant upward spike."
            )
        elif pct_dev > 50:
            parts.append(
                f"Consumption is above this household's historical average "
                f"({pct_dev:.0f}% higher than normal)."
            )

    consec = row.get("consecutive_repeats", 0)
    if consec >= 2:
        parts.append(
            f"The meter has recorded the exact same value for "
            f"{int(consec)+1} consecutive months, which is statistically unlikely "
            "under normal usage variation."
        )

    pct_change = row.get("pct_change_from_prev", np.nan)
    if not _is_nan(pct_change) and abs(pct_change) > 60 and row.get("is_zero", 0) == 0:
        direction = "dropped" if pct_change < 0 else "increased"
        parts.append(
            f"Consumption {direction} by {abs(pct_change):.0f}% compared to last month."
        )

    if not parts:
        parts.append("This reading has been flagged as statistically unusual.")

    parts.append(
        " This reading has been flagged for investigation. "
        "Anomaly detection does not determine the cause — human verification is required."
    )

    return " ".join(parts)


def _build_possible_explanations(current, pct_dev, row: pd.Series) -> list[str]:
    """Build a list of possible innocent explanations."""
    explanations = []

    if row.get("is_zero", 0) == 1:
        explanations.extend([
            "Property may be unoccupied (holiday, relocation, vacancy).",
            "Supply disconnection or pre-payment meter top-up required.",
            "Meter recording or data transmission error.",
            "Data entry error in the billing system.",
            "Legitimate planned outage or maintenance.",
        ])
    elif not _is_nan(pct_dev) and pct_dev < -30:
        explanations.extend([
            "Reduced occupancy (residents away, property partially vacant).",
            "Seasonal reduction in usage (milder weather, fewer appliances).",
            "Energy efficiency improvements installed.",
            "Meter recording or communication fault.",
            "Data transmission or aggregation error.",
            "Change in main appliance usage (EV charging moved elsewhere, etc.).",
        ])
    elif not _is_nan(pct_dev) and pct_dev > 50:
        explanations.extend([
            "New high-consumption appliance added (air conditioner, EV charger, hot tub).",
            "Increased occupancy (additional residents, guests).",
            "Extremely cold or hot weather driving heating or cooling demand.",
            "Change in working-from-home patterns.",
            "Meter malfunction causing over-reporting.",
            "Data entry or aggregation error.",
        ])

    consec = row.get("consecutive_repeats", 0)
    if consec >= 2:
        explanations.extend([
            "Meter may be stuck or failing to update.",
            "Data transmission fault causing repeated values to be recorded.",
            "Billing system may be using an estimated or substituted reading.",
        ])

    # Always add a general note
    if not explanations:
        explanations.append(
            "General statistical deviation; cause cannot be determined without investigation."
        )

    explanations.append(
        "Note: These are possible explanations only. None can be confirmed without on-site verification."
    )
    return explanations


def _build_recommended_action(row: pd.Series) -> str:
    """Build the recommended verification action."""
    if row.get("is_zero", 0) == 1:
        return (
            "Priority verification recommended: Confirm whether the property "
            "is occupied, check for meter faults or data transmission errors, "
            "and review account status."
        )

    pct_dev = row.get("pct_dev_from_mean", np.nan)
    if not _is_nan(pct_dev) and abs(pct_dev) > 60:
        return (
            "Field verification recommended: Review the meter reading directly, "
            "check for meter faults, confirm property occupancy status, "
            "and cross-reference with any customer-reported changes."
        )

    consec = row.get("consecutive_repeats", 0)
    if consec >= 2:
        return (
            "Meter health check recommended: Verify that the meter is functioning "
            "and transmitting live readings. Check if readings are being estimated."
        )

    return (
        "Desk review recommended: Check recent account activity, customer contact "
        "history, and any prior meter inspection records before deciding whether "
        "a site visit is warranted."
    )


def explain_all_flagged(df: pd.DataFrame) -> list[dict]:
    """
    Generate explanations for all flagged rows in the results dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Output of run_full_detection_pipeline() with combined_anomaly column.

    Returns
    -------
    list of explanation dicts (one per flagged row)
    """
    flagged = df[df["combined_anomaly"] == 1].copy()
    explanations = []
    for _, row in flagged.iterrows():
        explanations.append(generate_explanation(row))
    return explanations
