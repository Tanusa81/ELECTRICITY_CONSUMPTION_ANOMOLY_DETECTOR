# Viva Questions & Answers
## AI-Based Electricity Consumption Investigation & Adaptive Anomaly Detection System

---

### 1. What is the purpose of this project?

This project builds a software system that automatically analyzes electricity consumption records for multiple households. It detects unusual readings, explains why they were flagged, prioritizes them for human investigation, and records what investigators find. The goal is to help utility companies identify readings that need closer attention — whether due to meter faults, data errors, or other causes.

---

### 2. What is anomaly detection?

Anomaly detection is the process of identifying data points that are significantly different from the rest of the data. In this project, an "anomaly" is a monthly electricity reading that doesn't fit the household's historical patterns — for example, a reading that is 80% below the household's usual consumption.

---

### 3. What algorithm does this project use and why?

**Algorithm:** Isolation Forest (from scikit-learn)

**Why it was chosen:**
- It is an *unsupervised* algorithm — it can detect anomalies without needing labeled training data.
- Real electricity anomaly datasets rarely have reliable "confirmed theft" labels, so unsupervised learning is appropriate.
- It works by building random decision trees and measuring how easily each reading can be isolated.
- It handles multiple features simultaneously (not just one threshold).
- It is computationally efficient for moderate-sized datasets.

---

### 4. How does Isolation Forest work?

Imagine you are playing "20 questions" to guess a number. If the number is very unusual (say, 0.001), you can guess it in very few questions. If the number is common (say, 150), you need many more questions to narrow it down.

Isolation Forest does something similar:
1. It builds 100 random decision trees.
2. For each data point, it counts how many branches (splits) are needed to isolate it.
3. Points that need very few splits are anomalies — they are different from the majority.
4. Points that need many splits are normal — they are similar to many other points.

---

### 5. What is the contamination parameter?

The `contamination` parameter tells Isolation Forest approximately what fraction of the data it should consider anomalous. We set it to 0.10 (10%).

This means: "Treat the 10% of readings that are hardest to isolate as anomalies."

**Important:** This is a tuning parameter, not a proven rate. If the real anomaly rate is much lower, the model may produce too many false alarms. We chose 0.10 based on our synthetic dataset's actual anomaly rate (~10.5%).

---

### 6. What features does the model use?

The model uses 9 features, all computed from *historical data only*:

| Feature | Why it's useful |
|---------|----------------|
| `pct_dev_from_mean` | Captures how unusual the reading is relative to HH history |
| `z_score` | Standardized version — handles HH variability |
| `pct_change_from_prev` | Detects sudden month-to-month changes |
| `change_from_prev` | Absolute change (useful near zero) |
| `rolling_mean_3` | Short-term trend context |
| `is_zero` | Explicitly flags zero readings |
| `is_repeated` | Explicitly flags identical consecutive readings |
| `consecutive_repeats` | Degree of repetition |
| `months_below_mean` | Detects persistent patterns |

---

### 7. What is data leakage and how did you prevent it?

**Data leakage** means accidentally using future information when making predictions about the present. For example, if we computed a household's "average" using all 24 months of data and then used that average to evaluate month 5, we would have "leaked" information from months 6–24 into month 5's evaluation.

**How we prevented it:** For each reading at position `i`, historical features (mean, std, rolling average, etc.) are computed using *only the readings at positions 0 through i-1*. We never include the current reading in its own historical statistics.

---

### 8. What is the difference between the rule-based detector and Isolation Forest?

| Property | Rule-Based | Isolation Forest |
|----------|-----------|-----------------|
| How it works | Explicit if-then rules | Learns patterns from data |
| Interpretability | Fully transparent — rules are visible | Less transparent — statistical model |
| Requires training? | No | Yes (unsupervised) |
| Can detect subtle patterns? | Limited | Better |
| Configurable? | Yes — thresholds are adjustable | Yes — contamination, n_estimators |

We use both and combine their results. A reading flagged by either detector is marked for review.

---

### 9. What anomaly types does the system detect?

- **Sudden drop**: Consumption falls more than 60% below the household's historical average.
- **Sudden spike**: Consumption rises more than 150% above the historical average.
- **Zero reading**: Exactly 0 kWh recorded (unusual for an occupied property).
- **Repeated readings**: Same consumption value repeated for 2+ consecutive months (suggests meter stuck or estimated reading).
- **Persistent low consumption**: Multiple consecutive months well below the household's normal level.

---

### 10. Does a flag mean the customer is stealing electricity?

**No.** A flag means the reading is statistically unusual. There are many innocent explanations:
- Reduced occupancy (property vacant, residents travelling)
- Meter fault or data recording error
- Energy efficiency improvements
- Change in appliance usage
- Seasonal factors

The system always lists these alternative explanations. Only a human investigator can determine the actual cause.

---

### 11. What is the priority score and how is it calculated?

The priority score helps investigators decide which cases to review first. It is computed by adding points from several factors:

| Factor | Points |
|--------|--------|
| Deviation severity (how far from normal) | 0–5 |
| Both detectors agree | +2 |
| Zero reading | +3 |
| Repeated consecutive readings | +2 |
| Persistent pattern (3+ months below average) | +2 |
| Very limited history (penalty) | -1 |
| Data quality issue (penalty) | -1 |

Categories: **Low** (0–4), **Medium** (5–8), **High** (9+)

**Important:** The priority score is NOT the probability of theft. It reflects the strength of statistical evidence.

---

### 12. What evaluation metrics did you use and why?

- **Precision**: Of all flagged cases, what fraction were actually anomalies? (High precision = fewer false alarms)
- **Recall**: Of all actual anomalies, what fraction did we catch? (High recall = fewer missed cases)
- **F1 Score**: Harmonic mean of precision and recall. Used because anomalies are rare (class imbalance).
- **Confusion Matrix**: Shows exact counts of true/false positives/negatives.

We do NOT use accuracy alone because our dataset is imbalanced (~90% normal, ~10% anomalies). A model that predicts "normal" for everything would appear 90% accurate but detect nothing.

---

### 13. What is the SQLite feedback module for?

After a human investigator visits a site or reviews an account, they record what they found (e.g., "meter fault confirmed" or "normal usage confirmed"). This is stored in a local SQLite database. Over time, these verified labels could be used to:
- Evaluate how well the model performed.
- Potentially retrain a supervised model (when enough verified labels are collected).

**Important:** The system keeps the model's original prediction separate from the investigator's verified outcome. We never treat the model's prediction as confirmed ground truth.

---

### 14. Why can't you just report "97% accuracy at detecting theft"?

Because:
1. Our sample data is **synthetic** — we generated it ourselves. Good performance on generated data doesn't prove performance on real data.
2. We have **no verified real-world tampering labels**. Reporting theft detection accuracy would require confirmed cases of actual tampering.
3. **Class imbalance** makes accuracy a misleading metric for rare events.
4. The **Isolation Forest is unsupervised** — its contamination parameter was not cross-validated against a real-world distribution.

---

### 15. What are the limitations of this project?

1. Synthetic data only — doesn't reflect real-world complexity.
2. No verified real-world tampering labels.
3. Contamination parameter requires domain knowledge to set properly.
4. Minimum 3 historical readings required before meaningful predictions.
5. Consumption patterns may change over time (distribution shift).
6. The system does not capture non-consumption signals (payment history, complaints, etc.).

---

### 16. What is the difference between supervised and unsupervised learning?

**Supervised learning**: The algorithm learns from labeled examples (e.g., "this reading is an anomaly, that one is normal"). Requires labeled training data.

**Unsupervised learning**: The algorithm finds patterns without labels. It learns what "normal" looks like and flags deviations. Isolation Forest is unsupervised.

We chose unsupervised because verified "theft" labels are rare in real utility datasets.

---

### 17. How is the historical mean different from a simple global mean?

A **global mean** is the average of all readings from all households. This would be misleading because different households have very different baseline consumption (a studio flat vs. a large home).

A **historical mean** is computed separately for each household using only their own past readings. This makes the comparison fair and household-specific.

---

### 18. What would you improve with more time?

1. SHAP values for feature-level explanation of Isolation Forest predictions.
2. Temporal clustering to detect coordinated anomalies across many households.
3. Smart meter API integration for real-time analysis.
4. Supervised retraining pipeline as verified labels accumulate.
5. Seasonal model updates.
6. Cross-validation of the contamination parameter on held-out data.

---

### 19. Can this system be used in production?

Not in its current form. For production use, the system would need:
- Validation on real consumption data with verified labels.
- Security hardening (authentication, audit logging).
- Compliance with data protection regulations.
- A proper DevOps deployment pipeline.
- Ongoing monitoring for model drift.

The current version is a working prototype suitable for research and demonstration.

---

### 20. What makes your approach different from a simple threshold rule?

A simple global threshold (e.g., "flag any reading below 50 kWh") would generate many false alarms for low-consumption households and miss anomalies for high-consumption ones.

Our approach:
1. Uses **household-specific** historical baselines (not global thresholds).
2. Combines **rule-based** AND **machine learning** methods.
3. Considers **multiple features simultaneously** (Isolation Forest).
4. Detects **patterns**, not just single-point deviations (persistence, repetition).
5. Provides **explainability** for every flag — not just a binary yes/no.
