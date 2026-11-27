"""
feedback.py
===========
Stores and retrieves verified investigation outcomes in a local SQLite database.

PURPOSE:
  After a human investigator visits a site or reviews an account, they record
  what they found. This module saves those outcomes so the system can:
    - Track what has been investigated
    - Compare model predictions against verified outcomes over time
    - Provide input for optional future model retraining (when enough data exists)

IMPORTANT DESIGN CHOICES:
  - The original model prediction is stored alongside the verified outcome.
    They are NEVER merged or confused with each other.
  - We do NOT treat unverified reviewer input as ground truth.
  - We DO require at minimum a valid case_id and an outcome from a known set.
  - All data is stored locally in an SQLite file — no external server required.
  - No personal identifying information about customers is stored here.

INVESTIGATION OUTCOMES (allowed values):
  - "normal_usage"        : Usage was confirmed normal after investigation
  - "meter_fault"         : A physical meter fault was identified
  - "tampering_confirmed" : Evidence of unauthorized meter interference found
  - "inconclusive"        : Investigation could not determine the cause
  - "data_issue"          : The reading was caused by a data/system error
"""

import sqlite3
import os
from datetime import datetime, timezone
from typing import Optional

# Database file location (relative to project root, not an absolute path)
DB_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DB_PATH = os.path.join(DB_DIR, "feedback.db")

VALID_OUTCOMES = {
    "normal_usage",
    "meter_fault",
    "tampering_confirmed",
    "inconclusive",
    "data_issue",
}

OUTCOME_LABELS = {
    "normal_usage":         "Normal usage confirmed",
    "meter_fault":          "Meter fault confirmed",
    "tampering_confirmed":  "Tampering confirmed",
    "inconclusive":         "Investigation inconclusive",
    "data_issue":           "Data issue confirmed",
}


def _get_connection() -> sqlite3.Connection:
    """Create and return a database connection."""
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row   # Allows dict-like row access
    return conn


def initialize_database():
    """
    Create the feedback table if it doesn't already exist.
    Safe to call multiple times — uses CREATE TABLE IF NOT EXISTS.
    """
    conn = _get_connection()
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS investigation_feedback (
                id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id             TEXT NOT NULL,
                household_id        TEXT NOT NULL,
                reading_month       TEXT NOT NULL,
                model_prediction    TEXT,        -- 'anomaly' or 'normal'
                rule_anomaly        INTEGER,     -- 0 or 1 from rule-based detector
                if_anomaly          INTEGER,     -- 0 or 1 from Isolation Forest
                priority_category   TEXT,        -- High / Medium / Low
                verified_outcome    TEXT NOT NULL,
                reviewer_notes      TEXT,
                review_timestamp    TEXT NOT NULL,
                created_at          TEXT NOT NULL
            )
        """)
        conn.commit()
    finally:
        conn.close()


def record_feedback(
    household_id: str,
    reading_month: str,
    verified_outcome: str,
    model_prediction: Optional[str] = None,
    rule_anomaly: Optional[int] = None,
    if_anomaly: Optional[int] = None,
    priority_category: Optional[str] = None,
    reviewer_notes: Optional[str] = None,
) -> int:
    """
    Record a verified investigation outcome in the database.

    Parameters
    ----------
    household_id : str
        Anonymised household identifier.
    reading_month : str
        The month of the reading under investigation (e.g., "2023-06").
    verified_outcome : str
        One of VALID_OUTCOMES.
    model_prediction : str, optional
        The model's original prediction ('anomaly' or 'normal').
    rule_anomaly : int, optional
        0 or 1 from the rule-based detector at the time of flagging.
    if_anomaly : int, optional
        0 or 1 from the Isolation Forest at the time of flagging.
    priority_category : str, optional
        The priority category assigned at flagging time.
    reviewer_notes : str, optional
        Free-text notes from the reviewer (non-sensitive).

    Returns
    -------
    int : The new record's ID.

    Raises
    ------
    ValueError : If the outcome is not in VALID_OUTCOMES.
    """
    if verified_outcome not in VALID_OUTCOMES:
        raise ValueError(
            f"Invalid outcome: '{verified_outcome}'. "
            f"Must be one of: {sorted(VALID_OUTCOMES)}"
        )

    # Sanitize notes: strip, limit length
    if reviewer_notes:
        reviewer_notes = str(reviewer_notes).strip()[:500]

    now = datetime.now(timezone.utc).isoformat()

    # Build a case ID from household and month
    case_id = f"{household_id}_{reading_month}_{now[:10]}"

    initialize_database()
    conn = _get_connection()
    try:
        cursor = conn.execute(
            """
            INSERT INTO investigation_feedback (
                case_id, household_id, reading_month, model_prediction,
                rule_anomaly, if_anomaly, priority_category,
                verified_outcome, reviewer_notes,
                review_timestamp, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case_id, household_id, reading_month,
                model_prediction, rule_anomaly, if_anomaly,
                priority_category, verified_outcome,
                reviewer_notes, now, now,
            ),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_all_feedback() -> list[dict]:
    """
    Retrieve all recorded feedback entries.

    Returns
    -------
    list of dicts, most recent first.
    """
    initialize_database()
    conn = _get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM investigation_feedback ORDER BY created_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_feedback_for_household(household_id: str) -> list[dict]:
    """Retrieve all feedback for one household."""
    initialize_database()
    conn = _get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM investigation_feedback WHERE household_id = ? "
            "ORDER BY reading_month DESC",
            (household_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_feedback_summary() -> dict:
    """
    Returns summary statistics about recorded feedback.
    Useful for the dashboard's 'Verified Feedback' page.
    """
    initialize_database()
    conn = _get_connection()
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM investigation_feedback"
        ).fetchone()[0]

        by_outcome = conn.execute(
            "SELECT verified_outcome, COUNT(*) as count FROM investigation_feedback "
            "GROUP BY verified_outcome"
        ).fetchall()
        by_outcome_dict = {row["verified_outcome"]: row["count"] for row in by_outcome}

        return {
            "total_feedback_records": total,
            "by_outcome": by_outcome_dict,
            "outcome_labels": OUTCOME_LABELS,
        }
    finally:
        conn.close()


def check_retraining_feasibility() -> dict:
    """
    Check whether there are enough verified labels to justify ML retraining.

    Minimum criteria (conservative defaults):
      - At least 50 verified feedback records total
      - At least 10 confirmed anomaly cases (any type)
      - At least 10 confirmed normal cases
      - Training and evaluation split must be possible

    Returns
    -------
    dict:
      feasible         : bool
      reason           : str explanation
      total_records    : int
      anomaly_records  : int
      normal_records   : int
    """
    summary = get_feedback_summary()
    total = summary["total_feedback_records"]
    by_outcome = summary["by_outcome"]

    # Count "anomaly" outcomes (tampering or meter fault)
    anomaly_count = (
        by_outcome.get("tampering_confirmed", 0) +
        by_outcome.get("meter_fault", 0)
    )
    # Count "normal" outcomes
    normal_count = by_outcome.get("normal_usage", 0)

    MIN_TOTAL = 50
    MIN_CLASS = 10

    if total < MIN_TOTAL:
        reason = (
            f"Only {total} verified records available. "
            f"At least {MIN_TOTAL} are needed for a meaningful train/test split. "
            "Continue collecting investigation outcomes."
        )
        feasible = False
    elif anomaly_count < MIN_CLASS:
        reason = (
            f"Only {anomaly_count} confirmed anomaly cases recorded. "
            f"At least {MIN_CLASS} are needed to train a reliable classifier. "
            "The anomaly class would be severely underrepresented."
        )
        feasible = False
    elif normal_count < MIN_CLASS:
        reason = (
            f"Only {normal_count} confirmed normal cases recorded. "
            f"At least {MIN_CLASS} are needed for proper evaluation."
        )
        feasible = False
    else:
        reason = (
            f"{total} verified records available ({anomaly_count} anomaly, "
            f"{normal_count} normal). Retraining may be feasible — "
            "ensure a proper hold-out evaluation set is reserved before training."
        )
        feasible = True

    return {
        "feasible": feasible,
        "reason": reason,
        "total_records": total,
        "anomaly_records": anomaly_count,
        "normal_records": normal_count,
    }
