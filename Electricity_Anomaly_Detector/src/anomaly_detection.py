"""
anomaly_detection.py
====================
Implements two anomaly detectors and combines their results.

TWO DETECTORS - WHY BOTH?
  A. Rule-Based Detector (transparent, interpretable)
     Uses explicit thresholds to flag readings that match known suspicious
     patterns. Anyone can read the rules and understand why a flag was raised.
     Advantage: Fully explainable. Easy to audit. No training data needed.
     Limitation: Misses subtle patterns; may miss gradual drifts.

  B. Isolation Forest (ML-based)
     Learns the "normal" shape of the data in feature space. Readings that
     are hard to isolate (i.e., close to normal patterns) get high anomaly
     scores. Readings that are easy to isolate (unusual combinations of
     features) get low scores (flagged as anomalies).
     Advantage: Detects complex multi-feature anomalies.
     Limitation: Less interpretable; contamination parameter requires tuning.

IMPORTANT CAVEATS:
  - Neither detector "proves" electricity theft or any specific cause.
  - Isolation Forest is an unsupervised method; it has no concept of theft.
  - Flagged readings need human investigation.
  - The rule-based detector and Isolation Forest may disagree — this is normal.
  - Do not use the anomaly labels from the labels file as training features.

WHAT IS CONTAMINATION?
  The 'contamination' parameter tells Isolation Forest approximately what
  fraction of the training data is expected to be anomalous. Setting it too
  high produces many false positives; too low misses real anomalies. We use
  a configurable default of 0.10 (10%), which is a reasonable starting point
  for our synthetic dataset. For real data, this should be estimated from
  domain knowledge, not tuned to maximise accuracy on a test set.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os
from typing import Optional

from src.feature_engineering import get_ml_feature_columns, prepare_ml_features, engineer_features


# ── Default configuration (can be overridden by the dashboard) ───────────────
DEFAULT_CONFIG = {
    # Rule-based thresholds
    "rule_drop_pct": -60.0,       # Flag if % deviation from mean is below this
    "rule_spike_pct": 150.0,      # Flag if % deviation from mean is above this
    "rule_pct_change_drop": -60.0,  # Flag sudden month-to-month drops
    "rule_pct_change_spike": 200.0, # Flag sudden month-to-month spikes
    "rule_consecutive_repeats": 2,  # Flag if 2+ consecutive identical readings
    # Isolation Forest parameters
    "if_contamination": 0.10,
    "if_random_state": 42,
    "if_n_estimators": 100,
}

# Where to save trained model artifacts
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "isolation_forest.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")


# ─────────────────────────────────────────────────────────────────────────────
# A. RULE-BASED DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

def apply_rule_based_detector(df: pd.DataFrame, config: dict = None) -> pd.DataFrame:
    """
    Apply transparent rule-based anomaly detection to a feature-engineered df.

    Each rule checks one specific type of suspicious pattern.
    A reading may be flagged by multiple rules simultaneously.

    Parameters
    ----------
    df : pd.DataFrame
        Output of feature_engineering.engineer_features()
    config : dict, optional
        Threshold overrides. Defaults to DEFAULT_CONFIG.

    Returns
    -------
    pd.DataFrame
        Input dataframe with these extra columns added:
          rule_flag_*    : 1 if that specific rule fired, 0 otherwise
          rule_reasons   : list of human-readable reasons that fired
          rule_anomaly   : 1 if ANY rule fired, 0 otherwise
    """
    if config is None:
        config = DEFAULT_CONFIG

    df = df.copy()

    # ── Rule 1: Large drop from historical mean ───────────────────────────────
    # Only applies if we have enough history (column may be absent on raw df)
    if "has_sufficient_history" not in df.columns:
        df["has_sufficient_history"] = False
    mask_history = df["has_sufficient_history"]
    df["rule_flag_large_drop"] = 0
    drop_cond = (
        mask_history &
        df["pct_dev_from_mean"].notna() &
        (df["pct_dev_from_mean"] < config["rule_drop_pct"])
    )
    df.loc[drop_cond, "rule_flag_large_drop"] = 1

    # ── Rule 2: Large spike from historical mean ──────────────────────────────
    df["rule_flag_large_spike"] = 0
    spike_cond = (
        mask_history &
        df["pct_dev_from_mean"].notna() &
        (df["pct_dev_from_mean"] > config["rule_spike_pct"])
    )
    df.loc[spike_cond, "rule_flag_large_spike"] = 1

    # ── Rule 3: Zero reading ──────────────────────────────────────────────────
    df["rule_flag_zero"] = 0
    df.loc[df["is_zero"] == 1, "rule_flag_zero"] = 1

    # ── Rule 4: Repeated readings ─────────────────────────────────────────────
    df["rule_flag_repeated"] = 0
    repeat_cond = (
        df["consecutive_repeats"] >= config["rule_consecutive_repeats"]
    )
    df.loc[repeat_cond, "rule_flag_repeated"] = 1

    # ── Rule 5: Sudden month-to-month drop ────────────────────────────────────
    df["rule_flag_sudden_drop"] = 0
    sudden_drop_cond = (
        df["pct_change_from_prev"].notna() &
        (df["pct_change_from_prev"] < config["rule_pct_change_drop"])
    )
    df.loc[sudden_drop_cond, "rule_flag_sudden_drop"] = 1

    # ── Rule 6: Sudden month-to-month spike ───────────────────────────────────
    df["rule_flag_sudden_spike"] = 0
    sudden_spike_cond = (
        df["pct_change_from_prev"].notna() &
        (df["pct_change_from_prev"] > config["rule_pct_change_spike"])
    )
    df.loc[sudden_spike_cond, "rule_flag_sudden_spike"] = 1

    # ── Aggregate: any rule fired → overall flag ──────────────────────────────
    rule_cols = [c for c in df.columns if c.startswith("rule_flag_")]
    df["rule_anomaly"] = df[rule_cols].max(axis=1).astype(int)

    # ── Human-readable list of fired rules ───────────────────────────────────
    rule_label_map = {
        "rule_flag_large_drop":   f"Consumption more than {abs(config['rule_drop_pct'])}% below historical average",
        "rule_flag_large_spike":  f"Consumption more than {config['rule_spike_pct']}% above historical average",
        "rule_flag_zero":         "Zero consumption recorded",
        "rule_flag_repeated":     "Identical reading repeated consecutively",
        "rule_flag_sudden_drop":  f"Sudden drop of more than {abs(config['rule_pct_change_drop'])}% from last month",
        "rule_flag_sudden_spike": f"Sudden spike of more than {config['rule_pct_change_spike']}% from last month",
    }

    def _collect_reasons(row):
        reasons = [
            label for col, label in rule_label_map.items()
            if row.get(col, 0) == 1
        ]
        return reasons

    df["rule_reasons"] = df.apply(_collect_reasons, axis=1)

    return df


# ─────────────────────────────────────────────────────────────────────────────
# B. ISOLATION FOREST DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

def train_isolation_forest(
    df_features: pd.DataFrame,
    config: dict = None,
    save_model: bool = True,
) -> tuple[IsolationForest, StandardScaler]:
    """
    Train an Isolation Forest on the provided feature data.

    IMPORTANT: This function should only be called on training/development
    data. Never call this on the same data you plan to evaluate on without
    a proper train/test split first.

    Parameters
    ----------
    df_features : pd.DataFrame
        Output of feature_engineering.prepare_ml_features().
    config : dict, optional
        Model hyperparameters.
    save_model : bool
        If True, saves the trained model and scaler to models/.

    Returns
    -------
    (IsolationForest, StandardScaler)
        Trained model and fitted scaler.
    """
    if config is None:
        config = DEFAULT_CONFIG

    feature_cols = get_ml_feature_columns()

    # Verify all feature columns are present
    missing_cols = [c for c in feature_cols if c not in df_features.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns for training: {missing_cols}")

    X = df_features[feature_cols].copy()

    # Handle any remaining NaN values by filling with column median
    for col in feature_cols:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())

    # Check we have enough samples
    if len(X) < 10:
        raise ValueError(
            f"Only {len(X)} rows available for training. "
            "Need at least 10 rows with sufficient history. "
            "Please provide more data."
        )

    # Scale features (Isolation Forest doesn't require scaling, but it helps
    # ensure no single feature dominates due to its raw magnitude)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train Isolation Forest
    model = IsolationForest(
        n_estimators=config["if_n_estimators"],
        contamination=config["if_contamination"],
        random_state=config["if_random_state"],
        n_jobs=-1,   # Use all CPU cores
    )
    model.fit(X_scaled)

    if save_model:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(scaler, SCALER_PATH)
        print(f"[anomaly_detection] Model saved to: models/isolation_forest.joblib")
        print(f"[anomaly_detection] Scaler saved to: models/scaler.joblib")

    return model, scaler


def load_saved_model() -> tuple[Optional[IsolationForest], Optional[StandardScaler]]:
    """
    Load a previously saved Isolation Forest and scaler.
    Returns (None, None) if no saved model exists.
    """
    if os.path.isfile(MODEL_PATH) and os.path.isfile(SCALER_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            print("[anomaly_detection] Loaded existing model from disk.")
            return model, scaler
        except Exception as exc:
            print(f"[anomaly_detection] Could not load saved model: {exc}")
    return None, None


def apply_isolation_forest(
    df_features: pd.DataFrame,
    model: IsolationForest,
    scaler: StandardScaler,
) -> pd.DataFrame:
    """
    Apply a trained Isolation Forest to the feature dataframe and add
    anomaly predictions and scores.

    Parameters
    ----------
    df_features : pd.DataFrame
        Must contain the columns from get_ml_feature_columns().
    model : IsolationForest
        Trained model.
    scaler : StandardScaler
        Fitted scaler used during training.

    Returns
    -------
    pd.DataFrame
        Input df with added columns:
          if_anomaly       : 1 if flagged, 0 if normal (flipped from sklearn's -1/1)
          if_score         : Anomaly score (higher = more anomalous)
    """
    feature_cols = get_ml_feature_columns()

    missing_cols = [c for c in feature_cols if c not in df_features.columns]
    if missing_cols:
        raise ValueError(f"Missing feature columns for prediction: {missing_cols}")

    X = df_features[feature_cols].copy()
    for col in feature_cols:
        if X[col].isnull().any():
            X[col] = X[col].fillna(0.0)

    X_scaled = scaler.transform(X)

    # sklearn returns: -1 for anomaly, 1 for normal
    # We flip this to: 1 for anomaly, 0 for normal (more intuitive)
    raw_predictions = model.predict(X_scaled)
    df_features = df_features.copy()
    df_features["if_anomaly"] = (raw_predictions == -1).astype(int)

    # Anomaly score: lower (more negative) = more anomalous in sklearn
    # We negate and rescale so HIGHER score = MORE anomalous
    raw_scores = model.score_samples(X_scaled)
    # Normalize to [0, 1] range for display (optional but helpful)
    min_s, max_s = raw_scores.min(), raw_scores.max()
    if max_s > min_s:
        normalized = (raw_scores - min_s) / (max_s - min_s)
        df_features["if_score"] = np.round(1.0 - normalized, 4)  # flip so high=anomalous
    else:
        df_features["if_score"] = 0.5

    return df_features


# ─────────────────────────────────────────────────────────────────────────────
# C. COMBINED RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def run_full_detection_pipeline(
    df: pd.DataFrame,
    config: dict = None,
    retrain: bool = False,
) -> pd.DataFrame:
    """
    Run the complete detection pipeline on a feature-engineered dataframe.

    Steps:
      1. Apply rule-based detector to ALL rows.
      2. Train or load the Isolation Forest.
      3. Apply Isolation Forest to rows with sufficient history.
      4. Merge results.
      5. Create a combined anomaly flag.

    Parameters
    ----------
    df : pd.DataFrame
        Output of feature_engineering.engineer_features().
    config : dict, optional
        Configuration overrides.
    retrain : bool
        If True, always retrain the Isolation Forest even if a model exists.

    Returns
    -------
    pd.DataFrame
        Fully annotated dataframe with all detection columns.
    """
    if config is None:
        config = DEFAULT_CONFIG

    # Step 0: Run feature engineering if not already done
    if "has_sufficient_history" not in df.columns:
        df = engineer_features(df)

    # Step 1: Rule-based detection on all rows
    df_results = apply_rule_based_detector(df, config)

    # Step 2: Prepare ML-eligible rows (sufficient history, no NaN features)
    df_ml_eligible = prepare_ml_features(df_results, min_history=3)

    # Initialize IF columns in the full dataframe
    df_results["if_anomaly"] = np.nan
    df_results["if_score"] = np.nan

    if len(df_ml_eligible) < 10:
        print(
            "[anomaly_detection] WARNING: Fewer than 10 ML-eligible rows. "
            "Skipping Isolation Forest. Rule-based results only."
        )
    else:
        # Step 3: Get or train the model
        model, scaler = None, None
        if not retrain:
            model, scaler = load_saved_model()

        if model is None:
            print("[anomaly_detection] Training new Isolation Forest...")
            model, scaler = train_isolation_forest(df_ml_eligible, config, save_model=True)

        # Step 4: Predict on ML-eligible rows
        df_ml_scored = apply_isolation_forest(df_ml_eligible, model, scaler)

        # Step 5: Merge IF results back into the full dataframe
        df_results = df_results.set_index(["household_id", "month"])
        df_ml_scored = df_ml_scored.set_index(["household_id", "month"])
        df_results.loc[df_ml_scored.index, "if_anomaly"] = df_ml_scored["if_anomaly"]
        df_results.loc[df_ml_scored.index, "if_score"] = df_ml_scored["if_score"]
        df_results = df_results.reset_index()

    # Step 6: Combined anomaly flag
    # A row is "combined_anomaly" if flagged by EITHER detector
    df_results["combined_anomaly"] = (
        (df_results["rule_anomaly"] == 1) |
        (df_results["if_anomaly"] == 1)
    ).astype(int)

    # Step 7: Detection method label (useful for display)
    def _detection_method(row):
        methods = []
        if row.get("rule_anomaly", 0) == 1:
            methods.append("Rule-Based")
        if row.get("if_anomaly", 0) == 1:
            methods.append("Isolation Forest")
        if not methods:
            return "None"
        return " + ".join(methods)

    df_results["detection_method"] = df_results.apply(_detection_method, axis=1)

    return df_results
