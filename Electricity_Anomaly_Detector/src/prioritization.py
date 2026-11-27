"""
prioritization.py
=================
Computes a transparent investigation priority score for each flagged reading.

PURPOSE:
  Investigators cannot visit every flagged case immediately. This module
  ranks flagged readings by how urgently they need attention based on
  objective, measurable evidence — not guesswork.

SCORING FORMULA (Simple English):
  We add up points from several independent signals:

  1. Deviation severity   : How far is this reading from the household's normal?
                            Larger deviation = more points.
  2. Detection agreement  : Was it flagged by BOTH the rule-based AND Isolation
                            Forest detectors? Agreement = more confidence = more points.
  3. Special indicators   : Zero readings and repeated readings get extra points
                            because they suggest equipment or data issues.
  4. Persistence          : Has this household had several below-average months
                            recently? Persistent patterns are more concerning.
  5. Data quality         : Poor data quality (missing or invalid readings) slightly
                            reduces confidence, lowering the priority score.
  6. History availability : The more historical data we have, the more confident
                            the comparison. Limited history = lower confidence.

CATEGORIES:
  Total score 0–4  : Low Priority     (review at next scheduled cycle)
  Total score 5–8  : Medium Priority  (desk review this month)
  Total score 9+   : High Priority    (field verification recommended soon)

IMPORTANT:
  - This score is NOT the probability of electricity theft.
  - It is a tool to help human investigators allocate their time.
  - Higher priority means more unusual pattern, NOT confirmed wrongdoing.
  - The formula and thresholds are configurable and must be periodically reviewed.
"""

import numpy as np
import pandas as pd


# ── Default scoring weights ──────────────────────────────────────────────────
DEFAULT_WEIGHTS = {
    "deviation_score_max":  5,   # Max points for % deviation from mean
    "detector_agreement":   2,   # Extra points if BOTH detectors agree
    "zero_reading":         3,   # Points for a zero reading
    "repeated_reading":     2,   # Points for repeated consecutive readings
    "persistence_bonus":    2,   # Points if multiple months below average recently
    "insufficient_history": -1,  # Penalty for very limited history
    "data_quality_penalty": -1,  # Penalty for suspect data quality
}

# Priority category thresholds
THRESHOLDS = {
    "high":   9,
    "medium": 5,
}


def compute_priority_score(row: pd.Series, weights: dict = None) -> dict:
    """
    Compute the priority score and category for one flagged reading.

    Parameters
    ----------
    row : pd.Series
        One row from the detection results dataframe.
    weights : dict, optional
        Override the default scoring weights.

    Returns
    -------
    dict:
        score         : int — total priority score
        category      : str — 'High', 'Medium', or 'Low'
        score_details : dict — breakdown of each component
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    score = 0
    details = {}

    # ── 1. Deviation severity ─────────────────────────────────────────────────
    pct_dev = row.get("pct_dev_from_mean", np.nan)
    dev_score = 0
    try:
        pct_dev_f = float(pct_dev)
        if not np.isnan(pct_dev_f):
            abs_dev = abs(pct_dev_f)
            if abs_dev >= 80:
                dev_score = weights["deviation_score_max"]          # Full 5 points
            elif abs_dev >= 60:
                dev_score = int(weights["deviation_score_max"] * 0.8)  # 4 pts
            elif abs_dev >= 40:
                dev_score = int(weights["deviation_score_max"] * 0.6)  # 3 pts
            elif abs_dev >= 20:
                dev_score = int(weights["deviation_score_max"] * 0.4)  # 2 pts
            else:
                dev_score = int(weights["deviation_score_max"] * 0.2)  # 1 pt
    except (TypeError, ValueError):
        pass
    score += dev_score
    details["deviation_score"] = dev_score

    # ── 2. Detector agreement ─────────────────────────────────────────────────
    rule_flag = row.get("rule_anomaly", 0)
    if_flag = row.get("if_anomaly", np.nan)
    agreement_score = 0
    try:
        if int(rule_flag) == 1 and not np.isnan(float(if_flag)) and int(if_flag) == 1:
            agreement_score = weights["detector_agreement"]
    except (TypeError, ValueError):
        pass
    score += agreement_score
    details["detector_agreement_score"] = agreement_score

    # ── 3. Zero reading ───────────────────────────────────────────────────────
    zero_score = 0
    if row.get("is_zero", 0) == 1:
        zero_score = weights["zero_reading"]
    score += zero_score
    details["zero_reading_score"] = zero_score

    # ── 4. Repeated readings ──────────────────────────────────────────────────
    repeat_score = 0
    consec = row.get("consecutive_repeats", 0)
    try:
        if int(consec) >= 2:
            repeat_score = weights["repeated_reading"]
    except (TypeError, ValueError):
        pass
    score += repeat_score
    details["repeated_reading_score"] = repeat_score

    # ── 5. Persistence bonus ──────────────────────────────────────────────────
    persist_score = 0
    months_below = row.get("months_below_mean", np.nan)
    try:
        if not np.isnan(float(months_below)) and float(months_below) >= 3:
            persist_score = weights["persistence_bonus"]
    except (TypeError, ValueError):
        pass
    score += persist_score
    details["persistence_score"] = persist_score

    # ── 6. Insufficient history penalty ───────────────────────────────────────
    hist_count = row.get("hist_count", 0)
    hist_penalty = 0
    try:
        if int(hist_count) < 3:
            hist_penalty = weights["insufficient_history"]
    except (TypeError, ValueError):
        pass
    score += hist_penalty
    details["history_penalty"] = hist_penalty

    # ── 7. Data quality penalty ───────────────────────────────────────────────
    quality_flag = row.get("data_quality_flag", "ok")
    quality_penalty = 0
    if quality_flag in ("missing", "invalid_negative"):
        quality_penalty = weights["data_quality_penalty"]
    score += quality_penalty
    details["data_quality_penalty"] = quality_penalty

    # ── Clamp score to non-negative ────────────────────────────────────────────
    score = max(0, score)

    # ── Assign category ───────────────────────────────────────────────────────
    if score >= THRESHOLDS["high"]:
        category = "High"
        category_color = "#d62728"    # Red
        category_description = (
            "Field verification recommended. This case shows multiple strong "
            "indicators of unusual consumption patterns."
        )
    elif score >= THRESHOLDS["medium"]:
        category = "Medium"
        category_color = "#ff7f0e"    # Orange
        category_description = (
            "Desk review recommended this month. Review account history and "
            "contact records before deciding on a site visit."
        )
    else:
        category = "Low"
        category_color = "#2ca02c"    # Green
        category_description = (
            "Monitor at next scheduled cycle. No immediate action required."
        )

    return {
        "score": score,
        "category": category,
        "category_color": category_color,
        "category_description": category_description,
        "score_details": details,
    }


def add_priority_scores(df: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    """
    Add priority score columns to the full detection results dataframe.
    Only flagged rows (combined_anomaly == 1) receive meaningful scores.

    Parameters
    ----------
    df : pd.DataFrame
        Output of run_full_detection_pipeline().
    weights : dict, optional
        Custom scoring weights.

    Returns
    -------
    pd.DataFrame
        Input df with added columns:
          priority_score      : int
          priority_category   : 'High', 'Medium', 'Low', or 'N/A'
          priority_color      : hex color for display
          priority_description: text description of recommended action
    """
    df = df.copy()

    def _compute_row(row):
        if row.get("combined_anomaly", 0) != 1:
            return pd.Series({
                "priority_score": 0,
                "priority_category": "N/A",
                "priority_color": "#aaaaaa",
                "priority_description": "No anomaly detected.",
            })
        result = compute_priority_score(row, weights)
        return pd.Series({
            "priority_score": result["score"],
            "priority_category": result["category"],
            "priority_color": result["category_color"],
            "priority_description": result["category_description"],
        })

    priority_cols = df.apply(_compute_row, axis=1)
    df = pd.concat([df, priority_cols], axis=1)
    return df


def get_priority_queue(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a sorted dataframe of flagged cases ordered by priority score.
    This is what gets shown in the 'Investigation Priority Queue' dashboard page.

    Parameters
    ----------
    df : pd.DataFrame
        Output of add_priority_scores().

    Returns
    -------
    pd.DataFrame
        Flagged rows sorted by priority (High → Medium → Low), then score descending.
    """
    flagged = df[df["combined_anomaly"] == 1].copy()
    if flagged.empty:
        return flagged

    # Create a sort key: High=0, Medium=1, Low=2, N/A=3
    category_order = {"High": 0, "Medium": 1, "Low": 2, "N/A": 3}
    flagged["_sort_key"] = flagged["priority_category"].map(
        lambda c: category_order.get(c, 3)
    )
    flagged = flagged.sort_values(
        ["_sort_key", "priority_score"], ascending=[True, False]
    ).drop(columns=["_sort_key"])

    return flagged.reset_index(drop=True)
