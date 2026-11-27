"""
verify_pipeline.py - End-to-end pipeline verification script.
Run with: python verify_pipeline.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=== END-TO-END PIPELINE VERIFICATION ===\n")

# 1. Load data
from src.data_processing import load_csv, get_data_summary, load_labels
df = load_csv("data/sample_electricity_data.csv")
summary = get_data_summary(df)
total = summary["total_readings"]
households = summary["total_households"]
print(f"1. Data loaded: {total} rows, {households} households")

# 2. Feature engineering
from src.feature_engineering import engineer_features
df_feat = engineer_features(df)
n_cols = len(df_feat.columns)
n_hist = int(df_feat["has_sufficient_history"].sum())
print(f"2. Features engineered: {n_cols} columns total")
print(f"   Rows with sufficient history: {n_hist}")

# 3. Anomaly detection
from src.anomaly_detection import run_full_detection_pipeline
df_results = run_full_detection_pipeline(df_feat, retrain=True)
n_flagged = int((df_results["combined_anomaly"] == 1).sum())
n_rule = int((df_results["rule_anomaly"] == 1).sum())
n_if = int((df_results["if_anomaly"] == 1).sum())
print(f"3. Detection complete: {n_flagged} flagged ({n_rule} rule-based, {n_if} IF)")

# 4. Explanations
from src.explanations import explain_all_flagged
explanations = explain_all_flagged(df_results)
print(f"4. Explanations generated: {len(explanations)} reports")
if explanations:
    e = explanations[0]
    hh_id = e["household_id"]
    month = e["month"]
    summary_text = e["summary"][:80]
    print(f"   Sample HH: {hh_id}, Month: {month}")
    print(f"   Summary (first 80 chars): {summary_text}...")

# 5. Prioritization
from src.prioritization import add_priority_scores, get_priority_queue
df_priority = add_priority_scores(df_results)
queue = get_priority_queue(df_priority)
print(f"5. Priority queue: {len(queue)} cases")
if not queue.empty:
    cat_counts = queue["priority_category"].value_counts().to_dict()
    print(f"   Category counts: {cat_counts}")

# 6. Feedback
from src.feedback import initialize_database, record_feedback, check_retraining_feasibility
initialize_database()
rid = record_feedback("HH001", "2023-06", "normal_usage", model_prediction="anomaly")
print(f"6. Feedback stored (record ID: {rid})")
feasibility = check_retraining_feasibility()
feasible = feasibility["feasible"]
reason_short = feasibility["reason"][:60]
print(f"   Retraining feasible: {feasible} -- {reason_short}...")

# 7. Evaluation
from src.evaluation import compare_detectors
labels = load_labels("data/sample_test_labels.csv")
if labels is not None:
    comp = compare_detectors(df_results, labels)
    rb = comp["rule_based"]
    iso = comp["isolation_forest"]
    combined = comp["combined"]
    print("7. Evaluation (SYNTHETIC DATA ONLY):")
    if "error" not in rb:
        p, r, f = rb["precision"], rb["recall"], rb["f1_score"]
        print(f"   Rule-Based    : P={p:.3f}  R={r:.3f}  F1={f:.3f}")
    if "error" not in iso:
        p, r, f = iso["precision"], iso["recall"], iso["f1_score"]
        print(f"   Isolation F.  : P={p:.3f}  R={r:.3f}  F1={f:.3f}")
    if "error" not in combined:
        p, r, f = combined["precision"], combined["recall"], combined["f1_score"]
        print(f"   Combined      : P={p:.3f}  R={r:.3f}  F1={f:.3f}")
else:
    print("7. Labels file not found -- skipping evaluation.")

print("\n=== ALL PIPELINE STAGES VERIFIED ===")
print()
print("REMINDER: Results above are from SYNTHETIC DATA ONLY.")
print("They do not represent real-world electricity detection performance.")
