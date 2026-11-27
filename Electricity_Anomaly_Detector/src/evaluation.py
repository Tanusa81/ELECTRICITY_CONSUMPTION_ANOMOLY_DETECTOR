"""
evaluation.py
=============
Model evaluation module: compares rule-based and Isolation Forest results
against ground-truth labels (when available).

PURPOSE:
  We need to honestly measure how well our detectors work.
  This module computes standard binary classification metrics and creates
  comparison tables and confusion matrices.

CRITICAL HONESTY REQUIREMENTS:
  1. We ONLY report metrics when genuine ground-truth labels are available.
  2. Synthetic dataset results are clearly labelled as such.
  3. We do NOT claim real-world theft detection performance.
  4. We DO document class imbalance, limitations, and caveats.
  5. We compare BOTH detectors fairly using the same test cases.
  6. We never train and evaluate on the same data without noting it.

METRICS USED:
  - Precision : Of all cases we flagged, what fraction were actually anomalies?
                High precision = fewer false alarms.
  - Recall    : Of all actual anomalies, what fraction did we catch?
                High recall = fewer missed anomalies.
  - F1-score  : Harmonic mean of precision and recall.
                Useful when classes are imbalanced (anomalies are rare).
  - Confusion Matrix: Shows TP, FP, TN, FN counts.
  - False Positive Rate: How often do we alarm on normal readings?
  - False Negative Rate: How often do we miss a real anomaly?
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from typing import Optional


def evaluate_detector(
    df_results: pd.DataFrame,
    labels_df: pd.DataFrame,
    detector_col: str,
    detector_name: str,
    data_source: str = "synthetic",
) -> dict:
    """
    Evaluate one detector against ground-truth labels.

    Parameters
    ----------
    df_results : pd.DataFrame
        Full detection results with columns: household_id, month, and the
        detector column (e.g., 'rule_anomaly' or 'if_anomaly').
    labels_df : pd.DataFrame
        Ground-truth labels with columns: household_id, month, is_anomaly.
    detector_col : str
        Column name in df_results containing binary predictions (0/1).
    detector_name : str
        Human-readable name for this detector.
    data_source : str
        'synthetic' or 'real'. Affects disclaimer wording.

    Returns
    -------
    dict with evaluation metrics and metadata.
    """
    # Merge predictions with ground truth on household_id + month
    df_results = df_results.copy()
    df_results["month_str"] = df_results["month"].astype(str)

    labels_df = labels_df.copy()
    labels_df["month_str"] = labels_df["month"].astype(str)

    merged = df_results.merge(
        labels_df[["household_id", "month_str", "is_anomaly"]],
        on=["household_id", "month_str"],
        how="inner",    # Only rows that appear in BOTH datasets
    )

    if merged.empty:
        return {
            "detector": detector_name,
            "error": "No overlapping rows between predictions and labels. "
                     "Check that household_id and month formats match.",
            "n_evaluated": 0,
        }

    # Drop rows where the detector column is NaN (e.g., Isolation Forest
    # couldn't score rows with insufficient history)
    merged = merged.dropna(subset=[detector_col])
    merged[detector_col] = merged[detector_col].astype(int)

    y_true = merged["is_anomaly"].astype(int)
    y_pred = merged[detector_col].astype(int)

    n_total = len(merged)
    n_actual_anomalies = int(y_true.sum())
    n_predicted_anomalies = int(y_pred.sum())

    if n_actual_anomalies == 0:
        return {
            "detector": detector_name,
            "error": "No positive (anomaly) labels found in the evaluation set. "
                     "Cannot compute precision/recall.",
            "n_evaluated": n_total,
        }

    # ── Metrics ───────────────────────────────────────────────────────────────
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall    = recall_score(y_true, y_pred, zero_division=0)
    f1        = f1_score(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    # ── Disclaimer wording ────────────────────────────────────────────────────
    if data_source == "synthetic":
        disclaimer = (
            "IMPORTANT: These results are computed on SYNTHETIC data generated "
            "for development purposes only. They do NOT represent real-world "
            "electricity anomaly detection performance and CANNOT be used to "
            "claim any specific accuracy for tampering detection."
        )
    else:
        disclaimer = (
            "These results are computed on real-world data. If tampering labels "
            "are not independently verified, these metrics may not reflect true "
            "detection accuracy."
        )

    return {
        "detector": detector_name,
        "data_source": data_source,
        "n_evaluated": n_total,
        "n_actual_anomalies": n_actual_anomalies,
        "n_predicted_anomalies": n_predicted_anomalies,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "false_positive_rate": round(float(false_positive_rate), 4),
        "false_negative_rate": round(float(false_negative_rate), 4),
        "confusion_matrix": cm.tolist(),
        "disclaimer": disclaimer,
        "limitations": _get_limitations(n_total, n_actual_anomalies, fp, fn, data_source),
    }


def _get_limitations(n_total, n_anomalies, fp, fn, data_source) -> list[str]:
    """Generate a list of honest limitation statements."""
    limitations = []

    imbalance_ratio = n_anomalies / n_total if n_total > 0 else 0
    if imbalance_ratio < 0.1:
        limitations.append(
            f"Class imbalance: Only {n_anomalies}/{n_total} ({imbalance_ratio*100:.1f}%) "
            "rows are anomalies. Accuracy alone is misleading — a model that predicts "
            "'normal' for everything would appear highly accurate."
        )

    if n_total < 100:
        limitations.append(
            f"Small evaluation set ({n_total} rows). Results may not be stable."
        )

    if fp > fn:
        limitations.append(
            f"High false positive rate ({fp} false alarms). Investigators may experience "
            "alert fatigue if too many normal cases are flagged."
        )

    if fn > 0:
        limitations.append(
            f"{fn} anomaly cases were missed (false negatives). "
            "Some unusual consumption patterns were not detected."
        )

    if data_source == "synthetic":
        limitations.append(
            "Synthetic data does not capture the full complexity of real-world "
            "consumption variation. Real-world performance may differ."
        )

    limitations.append(
        "Isolation Forest is an unsupervised algorithm. Its training used no labels. "
        "The contamination parameter was set based on domain knowledge, not cross-validation."
    )

    return limitations


def compare_detectors(
    df_results: pd.DataFrame,
    labels_df: pd.DataFrame,
    data_source: str = "synthetic",
) -> dict:
    """
    Compare the rule-based detector and Isolation Forest on the same labelled rows.

    Returns
    -------
    dict:
      rule_based   : evaluation dict for the rule-based detector
      isolation_forest : evaluation dict for Isolation Forest
      combined     : evaluation dict for the combined flag
      summary_table: pd.DataFrame comparing key metrics side by side
    """
    rule_eval = evaluate_detector(
        df_results, labels_df,
        detector_col="rule_anomaly",
        detector_name="Rule-Based Detector",
        data_source=data_source,
    )
    if_eval = evaluate_detector(
        df_results, labels_df,
        detector_col="if_anomaly",
        detector_name="Isolation Forest",
        data_source=data_source,
    )
    combined_eval = evaluate_detector(
        df_results, labels_df,
        detector_col="combined_anomaly",
        detector_name="Combined (Either Detector)",
        data_source=data_source,
    )

    # Summary comparison table
    rows = []
    for ev in [rule_eval, if_eval, combined_eval]:
        if "error" in ev:
            rows.append({
                "Detector": ev["detector"],
                "Precision": "N/A",
                "Recall": "N/A",
                "F1 Score": "N/A",
                "True Positives": "N/A",
                "False Positives": "N/A",
                "False Negatives": "N/A",
                "Note": ev.get("error", ""),
            })
        else:
            rows.append({
                "Detector": ev["detector"],
                "Precision": f"{ev['precision']:.3f}",
                "Recall": f"{ev['recall']:.3f}",
                "F1 Score": f"{ev['f1_score']:.3f}",
                "True Positives": ev["true_positives"],
                "False Positives": ev["false_positives"],
                "False Negatives": ev["false_negatives"],
                "Note": "",
            })

    summary_table = pd.DataFrame(rows)

    return {
        "rule_based": rule_eval,
        "isolation_forest": if_eval,
        "combined": combined_eval,
        "summary_table": summary_table,
    }


def anomaly_type_breakdown(
    df_results: pd.DataFrame,
    labels_df: pd.DataFrame,
    detector_col: str = "combined_anomaly",
) -> pd.DataFrame:
    """
    For each anomaly type, show how many were detected vs missed.
    Helps understand which patterns each detector handles well.

    Returns a DataFrame with columns:
      anomaly_type, total, detected, missed, detection_rate
    """
    df_results = df_results.copy()
    df_results["month_str"] = df_results["month"].astype(str)

    labels_df = labels_df.copy()
    labels_df["month_str"] = labels_df["month"].astype(str)

    merged = df_results.merge(
        labels_df[["household_id", "month_str", "is_anomaly", "anomaly_type"]],
        on=["household_id", "month_str"],
        how="inner",
    ).dropna(subset=[detector_col])

    merged[detector_col] = merged[detector_col].astype(int)

    rows = []
    for atype, group in merged.groupby("anomaly_type"):
        actual = group["is_anomaly"].astype(int)
        predicted = group[detector_col].astype(int)
        total = int(actual.sum())
        detected = int((actual & predicted).sum())
        missed = total - detected
        rate = detected / total if total > 0 else 0.0
        rows.append({
            "Anomaly Type": atype,
            "Total Cases": total,
            "Detected": detected,
            "Missed": missed,
            "Detection Rate": f"{rate*100:.0f}%",
        })

    return pd.DataFrame(rows).sort_values("Total Cases", ascending=False)
