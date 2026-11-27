"""
generate_synthetic_data.py
==========================
Generates a synthetic electricity consumption dataset for development and testing.

PURPOSE:
  - Provides realistic-looking monthly consumption data for 50 households
  - Injects labelled anomalies so we can evaluate our detectors honestly
  - The ground-truth anomaly labels are stored SEPARATELY from the features
    to prevent any data leakage into the ML model

HOW THE DATA IS BUILT:
  1. Each household gets a unique baseline consumption (kWh/month) drawn
     from a realistic range (50–400 kWh).
  2. Seasonal variation is added (+/- 20% depending on the month).
  3. Random Gaussian noise is added to simulate natural daily variation.
  4. Anomalies are injected after building the normal baseline:
       a) Sudden drop        : consumption falls >70% below the household's mean
       b) Sudden spike       : consumption rises >200% above the household's mean
       c) Repeated readings  : three consecutive months have the exact same value
       d) Zero reading       : consumption is exactly 0
       e) Persistent low     : 3+ consecutive months at ~20% of normal
  5. Labels are written to a SEPARATE file. The main data file contains NO
     label columns.

DISCLAIMER:
  This synthetic dataset is intended ONLY for software development and
  demonstration. It does NOT represent real electricity usage patterns and
  CANNOT be used to evaluate real-world tampering detection performance.
"""

import os
import random
import numpy as np
import pandas as pd

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ── Configuration ─────────────────────────────────────────────────────────────
NUM_HOUSEHOLDS = 50
MONTHS = 24          # 2 years of monthly readings
START_DATE = "2023-01-01"

# Seasonal adjustment by month (January=1 … December=12)
# Higher in winter months (more heating/lighting), lower in summer for mild climates
SEASONAL_FACTOR = {
    1: 1.20, 2: 1.15, 3: 1.05, 4: 0.95, 5: 0.90, 6: 0.88,
    7: 0.92, 8: 0.95, 9: 1.00, 10: 1.05, 11: 1.10, 12: 1.18
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")
DATA_FILE = os.path.join(OUTPUT_DIR, "sample_electricity_data.csv")
LABELS_FILE = os.path.join(OUTPUT_DIR, "sample_test_labels.csv")


def generate_household_baseline(num_households: int) -> dict:
    """
    Assign a unique 'normal' monthly consumption baseline to each household.
    Returns a dict: {household_id -> baseline_kwh}
    
    Why different baselines?
      Real households vary enormously — a studio flat uses far less than a
      large family home with electric heating. A global threshold would be
      misleading.
    """
    baselines = {}
    for i in range(1, num_households + 1):
        hh_id = f"HH{i:03d}"
        # Low-consumption households (e.g., small flat): 50–120 kWh
        # Medium: 120–250 kWh
        # High-consumption (e.g., large home, EV charger): 250–400 kWh
        tier = np.random.choice(["low", "medium", "high"], p=[0.3, 0.5, 0.2])
        if tier == "low":
            baselines[hh_id] = np.random.uniform(50, 120)
        elif tier == "medium":
            baselines[hh_id] = np.random.uniform(120, 250)
        else:
            baselines[hh_id] = np.random.uniform(250, 400)
    return baselines


def build_normal_readings(hh_id: str, baseline: float, dates: list) -> list:
    """
    Build a list of 'normal' consumption readings for one household.
    Each reading = baseline × seasonal_factor × (1 + Gaussian noise ~5%).
    """
    readings = []
    for dt in dates:
        month = dt.month
        seasonal = SEASONAL_FACTOR[month]
        noise = np.random.normal(0, 0.05)          # ±5% Gaussian noise
        consumption = baseline * seasonal * (1 + noise)
        consumption = max(consumption, 1.0)         # clamp: cannot be negative
        readings.append(round(consumption, 2))
    return readings


def inject_anomalies(df: pd.DataFrame, baselines: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Inject labelled anomalies into the consumption dataframe.
    Returns:
      - Modified dataframe (anomaly values inserted, no label columns)
      - Labels dataframe (household_id, month, anomaly_type, is_anomaly)

    Rules:
      - We never modify the first 3 months for a household (insufficient history).
      - We try to keep anomaly rate ~5–8% of total rows.
      - Labels are built in a separate structure — they are NEVER added to df.
    """
    labels = []
    df = df.copy()
    df = df.sort_values(["household_id", "month"]).reset_index(drop=True)

    anomaly_types_to_inject = {
        "sudden_drop": 0.35,        # ~35% of households may get a sudden drop
        "sudden_spike": 0.30,
        "repeated_readings": 0.25,
        "zero_reading": 0.20,
        "persistent_low": 0.20,
    }

    for hh_id in df["household_id"].unique():
        hh_mask = df["household_id"] == hh_id
        hh_rows = df[hh_mask].copy()
        baseline = baselines[hh_id]
        idxs = hh_rows.index.tolist()

        # Eligible injection months (skip first 3 = need some history)
        eligible = idxs[3:]
        if len(eligible) < 4:
            continue

        for atype, prob in anomaly_types_to_inject.items():
            if random.random() > prob:
                continue

            if atype == "sudden_drop":
                # Pick one eligible month, drop consumption to 10–25% of baseline
                pick = random.choice(eligible)
                factor = random.uniform(0.10, 0.25)
                df.at[pick, "consumption_kwh"] = round(baseline * factor, 2)
                month_val = df.at[pick, "month"]
                labels.append({
                    "household_id": hh_id,
                    "month": month_val,
                    "anomaly_type": "sudden_drop",
                    "is_anomaly": 1
                })

            elif atype == "sudden_spike":
                pick = random.choice(eligible)
                factor = random.uniform(2.5, 4.0)   # 250–400% of baseline
                df.at[pick, "consumption_kwh"] = round(baseline * factor, 2)
                month_val = df.at[pick, "month"]
                labels.append({
                    "household_id": hh_id,
                    "month": month_val,
                    "anomaly_type": "sudden_spike",
                    "is_anomaly": 1
                })

            elif atype == "repeated_readings":
                # 3 consecutive months get the exact same value
                if len(eligible) < 3:
                    continue
                start_pos = random.randint(0, len(eligible) - 3)
                group = eligible[start_pos: start_pos + 3]
                repeated_val = round(baseline * random.uniform(0.6, 0.9), 2)
                for idx in group:
                    df.at[idx, "consumption_kwh"] = repeated_val
                    labels.append({
                        "household_id": hh_id,
                        "month": df.at[idx, "month"],
                        "anomaly_type": "repeated_readings",
                        "is_anomaly": 1
                    })

            elif atype == "zero_reading":
                pick = random.choice(eligible)
                df.at[pick, "consumption_kwh"] = 0.0
                labels.append({
                    "household_id": hh_id,
                    "month": df.at[pick, "month"],
                    "anomaly_type": "zero_reading",
                    "is_anomaly": 1
                })

            elif atype == "persistent_low":
                # 3–4 consecutive months at ~20% of baseline
                if len(eligible) < 4:
                    continue
                start_pos = random.randint(0, len(eligible) - 4)
                group = eligible[start_pos: start_pos + random.randint(3, 4)]
                for idx in group:
                    df.at[idx, "consumption_kwh"] = round(
                        baseline * random.uniform(0.15, 0.25), 2
                    )
                    labels.append({
                        "household_id": hh_id,
                        "month": df.at[idx, "month"],
                        "anomaly_type": "persistent_low",
                        "is_anomaly": 1
                    })

    labels_df = pd.DataFrame(labels, columns=[
        "household_id", "month", "anomaly_type", "is_anomaly"
    ])
    # Remove duplicate labels (a row might match two anomaly patterns)
    labels_df = labels_df.drop_duplicates(subset=["household_id", "month"])

    return df, labels_df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Generate date range (monthly periods)
    date_range = pd.date_range(start=START_DATE, periods=MONTHS, freq="MS")
    # "MS" = Month Start — gives us 2023-01-01, 2023-02-01, …

    # 2. Household baselines
    baselines = generate_household_baseline(NUM_HOUSEHOLDS)

    # 3. Build the full normal dataset
    rows = []
    for hh_id, baseline in baselines.items():
        readings = build_normal_readings(hh_id, baseline, date_range)
        for dt, kwh in zip(date_range, readings):
            rows.append({
                "household_id": hh_id,
                "month": dt.strftime("%Y-%m"),          # e.g. "2023-01"
                "consumption_kwh": kwh,
                "meter_type": random.choice(["digital", "analog"]),
                "location_type": random.choice(["urban", "suburban", "rural"]),
            })

    df = pd.DataFrame(rows)

    # 4. Inject anomalies and get ground-truth labels
    df_with_anomalies, labels_df = inject_anomalies(df, baselines)

    # 5. Save files
    df_with_anomalies.to_csv(DATA_FILE, index=False)
    labels_df.to_csv(LABELS_FILE, index=False)

    # 6. Print a brief summary
    total = len(df_with_anomalies)
    n_anomaly_rows = len(labels_df)
    print("=" * 60)
    print("Synthetic Dataset Generation Complete")
    print("=" * 60)
    print(f"  Total rows          : {total}")
    print(f"  Households          : {NUM_HOUSEHOLDS}")
    print(f"  Months per household: {MONTHS}")
    print(f"  Labelled anomalies  : {n_anomaly_rows} rows")
    print(f"  Anomaly rate        : {n_anomaly_rows/total*100:.1f}%")
    print()
    print(f"  Anomaly type breakdown:")
    if not labels_df.empty:
        for atype, count in labels_df["anomaly_type"].value_counts().items():
            print(f"    {atype:<25} : {count}")
    print()
    print(f"  Saved data    -> {DATA_FILE}")
    print(f"  Saved labels  -> {LABELS_FILE}")
    print()
    print("DISCLAIMER: This is synthetic data for development only.")
    print("It does NOT represent real consumption patterns.")
    print("=" * 60)


if __name__ == "__main__":
    main()
