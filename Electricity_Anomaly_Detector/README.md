# AI-Based Electricity Consumption Investigation & Adaptive Anomaly Detection System

## Abstract

This project implements a locally running software system that analyzes electricity consumption records, learns household-specific usage patterns, detects unusual readings using both rule-based and machine learning methods, explains why readings were flagged, prioritizes cases for investigation, and records verified investigation outcomes for future evaluation.

The system uses Isolation Forest (an unsupervised ML algorithm) alongside a transparent rule-based detector. All anomaly flags are statistical observations requiring human investigation — the system does not determine causes or prove tampering.

> **Disclaimer:** The sample dataset is synthetically generated. Results reported in this README are from actual executed experiments on synthetic data only. They do not establish real-world tampering detection performance.

---

## Problem Statement

Electricity utilities must identify unusual consumption patterns — such as sudden drops, zero readings, or persistent low consumption — that may indicate meter faults, data errors, or unauthorized usage. Manual inspection of large datasets is impractical. Automated detection with transparent explanations and investigation prioritization helps investigators focus their limited time on the most unusual cases.

## Motivation

- Electricity losses due to non-technical factors are a significant challenge for utilities globally.
- Most anomaly detection tools are opaque "black boxes" that provide predictions without explanations.
- Investigators need to understand *why* a reading was flagged, not just *that* it was flagged.
- False positives waste investigator time; false negatives miss real issues.

## Objectives

1. Compute per-household historical consumption profiles.
2. Detect unusual readings using both rules and unsupervised ML.
3. Explain each flag in plain English, including innocent alternative causes.
4. Prioritize flagged cases using a transparent, configurable scoring formula.
5. Store verified investigation outcomes in a local SQLite database.
6. Evaluate detection performance against ground-truth labels (synthetic data).
7. Provide a clean, interactive Streamlit dashboard for non-technical users.

---

## Technology Stack

| Component | Library/Tool |
|-----------|-------------|
| Language | Python 3.10+ |
| Data processing | Pandas, NumPy |
| ML algorithm | Scikit-learn (Isolation Forest) |
| Dashboard | Streamlit |
| Charts | Matplotlib |
| Model saving | Joblib |
| Feedback storage | SQLite (built-in) |

**No paid APIs. No cloud hosting. No physical hardware required.**

---

## Architecture

```
CSV Data (uploaded or sample)
         │
         ▼
   data_processing.py     ← Load, validate, clean data
         │
         ▼
 feature_engineering.py   ← Per-household historical features (no data leakage)
         │
    ┌────┴────┐
    ▼         ▼
Rule-Based  Isolation Forest   ← anomaly_detection.py
Detector    (unsupervised ML)
    └────┬────┘
         ▼
   Combined Results
         │
    ┌────┼────┐
    ▼    ▼    ▼
Explain  Priority  SQLite Feedback
        (prioritization.py)
         │
         ▼
  Streamlit Dashboard (app.py)
         │
         ▼
  Model Evaluation (evaluation.py)
```

---

## Dataset Description

### Synthetic Dataset (`data/sample_electricity_data.csv`)

- **1,200 rows**: 50 households × 24 months (January 2023 – December 2024)
- **Columns**: `household_id`, `month`, `consumption_kwh`, `meter_type`, `location_type`
- Household baselines: Low (50–120 kWh), Medium (120–250 kWh), High (250–400 kWh)
- Seasonal variation: ±20% based on month
- Gaussian noise: ±5% per reading

### Ground-Truth Labels (`data/sample_test_labels.csv`)

- **126 labelled anomalies** (~10.5% of all rows)
- Types: `sudden_drop`, `sudden_spike`, `repeated_readings`, `zero_reading`, `persistent_low`
- Stored **separately** from the main data — never used as model input features

> **Important:** These labels were used only for evaluation, not for training. The Isolation Forest was trained without any labels.

### Public Dataset Reference

UCI ML Repository — *Individual Household Electric Power Consumption*:
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

This dataset contains real consumption data but **no verified tampering labels**. It would need aggregation to monthly readings before use with this system.

---

## ML Algorithm: Isolation Forest

**What it is:** An unsupervised anomaly detection algorithm that works by building random decision trees.

**How it works (simple English):**
1. Take the dataset and build 100 random decision trees.
2. For each reading, count how many splits (branch points) are needed to isolate it from all other readings.
3. Normal readings need many splits (they're similar to other readings).
4. Unusual readings need very few splits (they're "isolated" quickly — they stand apart).
5. Readings that isolate easily get a high anomaly score.

**Why Isolation Forest for this problem?**
- Unsupervised: works without labeled training data (which is scarce for verified tampering).
- Handles multi-dimensional patterns (multiple features simultaneously).
- Computationally efficient on moderate-sized datasets.
- Contamination parameter is configurable and documented.

**Contamination parameter:** Set to 0.10 (10%). This tells the model we expect approximately 10% of readings to be anomalous. This is a tuning parameter, not a proven rate.

---

## Feature Engineering

All features are computed using **only historical (past) data** for each household:

| Feature | Description |
|---------|-------------|
| `hist_mean` | Average of all previous readings for this household |
| `hist_median` | Median of all previous readings |
| `hist_std` | Standard deviation (how much it normally varies) |
| `pct_dev_from_mean` | How far current reading is from the HH average (%) |
| `z_score` | Standard deviations from the mean |
| `rolling_mean_3` | Average of the last 3 months |
| `pct_change_from_prev` | % change from last month |
| `is_zero` | 1 if consumption is exactly 0 |
| `is_repeated` | 1 if same value as last month |
| `consecutive_repeats` | How many consecutive identical readings |
| `months_below_mean` | How many of last 6 months were below average |

**Data leakage prevention:** Feature `hist_mean` for month M uses only readings from months before M. The current reading's value is never used in computing its own historical statistics.

---

## Model Evaluation Results (Synthetic Data)

> **Disclaimer:** All results below are from executed experiments on synthetic data only.

| Detector | Precision | Recall | F1 Score |
|----------|-----------|--------|----------|
| Rule-Based | see dashboard | see dashboard | see dashboard |
| Isolation Forest | see dashboard | see dashboard | see dashboard |
| Combined | see dashboard | see dashboard | see dashboard |

*Run the application and visit the Model Evaluation page to see actual computed metrics.*

---

## Limitations

1. **Synthetic data only**: The sample dataset does not represent real-world patterns.
2. **No verified real-world labels**: Cannot report real theft detection accuracy.
3. **Contamination parameter**: Must be estimated, not automatically determined.
4. **Class imbalance**: Anomalies are rare; accuracy alone is a misleading metric.
5. **Distribution shift**: Consumption patterns change over time; periodic retraining may be needed.
6. **Unsupervised method**: Isolation Forest has no concept of specific anomaly types or causes.
7. **Minimum history**: Requires at least 3 previous readings before making reliable predictions.

---

## Ethical Considerations

- Anomaly flags are **never** presented as proof of theft.
- All flags include possible innocent explanations.
- No sensitive personal data is stored.
- Investigation priority is based on statistical evidence, not assumptions about customers.
- The system is designed to assist, not replace, human judgment.

---

## Future Scope

- Integration with smart meter APIs for real-time monitoring.
- SHAP (SHapley Additive exPlanations) for feature-level explainability.
- Temporal clustering to detect coordinated anomalies across households.
- Supervised retraining as verified investigation labels accumulate.
- Seasonal model updates to account for changing consumption patterns.

---

## Installation Instructions

```bash
# 1. Navigate to the project folder
cd Electricity_Anomaly_Detector

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Generate the synthetic dataset
python generate_synthetic_data.py

# 4. Run the automated tests
python -m pytest tests/ -v

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

---

## How to Run the Application

1. Open a terminal in the `Electricity_Anomaly_Detector` folder.
2. Run: `streamlit run app.py`
3. A browser window will open at `http://localhost:8501`
4. On the **Overview** page, click **"Load Sample Dataset"**
5. In the sidebar, click **"▶ Run"** to run anomaly detection
6. Navigate through the pages using the sidebar

---

## Project Structure

```
Electricity_Anomaly_Detector/
├── app.py                        ← Streamlit dashboard (10 pages)
├── generate_synthetic_data.py    ← Synthetic dataset generator
├── requirements.txt
├── README.md
├── data/
│   ├── sample_electricity_data.csv   ← 1,200 rows, 50 HHs, 24 months
│   └── sample_test_labels.csv        ← 126 labelled anomalies (separate)
├── src/
│   ├── data_processing.py        ← Load, validate, clean CSV data
│   ├── feature_engineering.py    ← Per-household historical features
│   ├── anomaly_detection.py      ← Rule-based + Isolation Forest
│   ├── explanations.py           ← Plain-English anomaly explanations
│   ├── prioritization.py         ← Transparent priority scoring
│   ├── feedback.py               ← SQLite investigation feedback
│   └── evaluation.py             ← Precision/recall/F1/confusion matrix
├── models/
│   └── README.md                 ← Model versioning documentation
└── tests/
    ├── test_data_processing.py   ← 16 unit tests
    └── test_anomaly_detection.py ← 19 unit tests
```
