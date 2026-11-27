# Models Directory

This directory stores trained machine learning model artifacts.

## Files

| File | Description |
|------|-------------|
| `isolation_forest.joblib` | Trained Isolation Forest model (auto-generated when the app runs) |
| `scaler.joblib` | StandardScaler fitted on training features |

## Notes

- These files are generated automatically the first time the detection pipeline runs.
- To retrain, use the "Retrain Model" option in the Streamlit dashboard.
- Always compare the new model's evaluation metrics against the previous model before replacing it.
- Model files should NOT be committed to public version control if trained on real customer data.

## Retraining Requirements

Supervised retraining (using verified feedback labels) requires:
- Minimum 50 verified feedback records
- Minimum 10 confirmed anomaly cases
- Minimum 10 confirmed normal cases
- A separate hold-out evaluation set (not used in training)

If these conditions are not met, the system will explain why retraining is not yet justified.
