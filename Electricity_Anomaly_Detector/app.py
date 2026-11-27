"""
app.py
======
AI-Based Electricity Consumption Investigation & Adaptive Anomaly Detection System
Streamlit Multi-Page Dashboard

HOW TO RUN:
  pip install -r requirements.txt
  streamlit run app.py

PAGES:
  1. Overview Dashboard
  2. Upload Dataset
  3. Household Profiles
  4. Anomaly Detection Results
  5. Explainable Investigation Reports
  6. Investigation Priority Queue
  7. Verified Feedback
  8. Model Evaluation
  9. Download Reports
  10. About the Project
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import io
import os
import sys
import warnings

warnings.filterwarnings("ignore")

# ── Make src importable regardless of where Streamlit is run from ─────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_processing import load_csv, get_data_summary, validate_upload, load_labels
from src.feature_engineering import engineer_features
from src.anomaly_detection import run_full_detection_pipeline, DEFAULT_CONFIG
from src.explanations import explain_all_flagged, generate_explanation
from src.prioritization import add_priority_scores, get_priority_queue
from src.feedback import (
    initialize_database, record_feedback, get_all_feedback,
    get_feedback_summary, check_retraining_feasibility, VALID_OUTCOMES, OUTCOME_LABELS
)
from src.evaluation import compare_detectors, anomaly_type_breakdown

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Electricity Anomaly Detector",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Animated gradient header ─────────────────────────────────────────── */
    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        background-size: 200% 200%;
        animation: gradientShift 8s ease infinite;
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.4);
        border: 1px solid rgba(255,255,255,0.08);
    }
    @keyframes gradientShift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .main-header h1 {
        font-size: 2.4rem; font-weight: 700; margin-bottom: 0.5rem;
        text-shadow: 0 2px 8px rgba(0,0,0,0.3);
        letter-spacing: -0.5px;
    }
    .main-header p  { font-size: 1rem; color: #c8d6f0; letter-spacing: 0.3px; }

    /* ── Glassmorphism metric cards ───────────────────────────────────────── */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 14px;
        padding: 1.4rem 1rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 20px rgba(102, 126, 234, 0.35);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        border: 1px solid rgba(255,255,255,0.15);
    }
    .metric-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 28px rgba(102, 126, 234, 0.5);
    }
    .metric-card .value { font-size: 2.6rem; font-weight: 700; line-height: 1; }
    .metric-card .label { font-size: 0.8rem; opacity: 0.88; margin-top: 0.4rem; text-transform: uppercase; letter-spacing: 0.8px; }

    .metric-card.green  { background: linear-gradient(135deg, #0ba360 0%, #3cba92 100%); box-shadow: 0 4px 20px rgba(11,163,96,0.35); }
    .metric-card.orange { background: linear-gradient(135deg, #f7971e 0%, #ffd200 100%); box-shadow: 0 4px 20px rgba(247,151,30,0.35); }
    .metric-card.red    { background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%); box-shadow: 0 4px 20px rgba(235,51,73,0.35); }
    .metric-card.blue   { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); box-shadow: 0 4px 20px rgba(79,172,254,0.35); }
    .metric-card.purple { background: linear-gradient(135deg, #a18cd1 0%, #fbc2eb 100%); box-shadow: 0 4px 20px rgba(161,140,209,0.35); color: #2d2d2d; }

    /* ── Info / Warning / Success boxes ──────────────────────────────────── */
    .warning-box {
        background: linear-gradient(135deg, #fff8e7, #fff3cd);
        border-left: 5px solid #f7971e;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(247,151,30,0.12);
    }
    .info-box {
        background: linear-gradient(135deg, #e8f4fd, #d1ecf1);
        border-left: 5px solid #4facfe;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(79,172,254,0.12);
    }
    .success-box {
        background: linear-gradient(135deg, #eafaf1, #d4edda);
        border-left: 5px solid #0ba360;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(11,163,96,0.12);
    }

    /* ── Explanation / report cards ──────────────────────────────────────── */
    .explanation-card {
        background: linear-gradient(135deg, #f8f9ff 0%, #f0f4ff 100%);
        border: 1px solid #dde4ff;
        border-radius: 14px;
        padding: 1.4rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(102,126,234,0.08);
        transition: box-shadow 0.2s ease;
    }
    .explanation-card:hover {
        box-shadow: 0 8px 24px rgba(102,126,234,0.18);
    }

    /* ── Priority colours ─────────────────────────────────────────────────── */
    .priority-high   { color: #c0392b; font-weight: 700; }
    .priority-medium { color: #d68910; font-weight: 700; }
    .priority-low    { color: #1e8449; font-weight: 700; }

    /* ── Buttons ─────────────────────────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.6rem;
        font-weight: 600;
        font-size: 0.9rem;
        letter-spacing: 0.3px;
        transition: all 0.25s ease;
        box-shadow: 0 3px 12px rgba(102,126,234,0.35);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102,126,234,0.5);
    }
    .stButton > button:active {
        transform: translateY(0);
    }

    /* ── Sidebar ─────────────────────────────────────────────────────────── */
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #302b63 60%, #24243e 100%);
        color: white;
    }
    div[data-testid="stSidebar"] .stRadio label     { color: #e8eaf6 !important; font-size: 0.9rem; }
    div[data-testid="stSidebar"] .stRadio label:hover{ color: #ffffff !important; }
    div[data-testid="stSidebar"] h2, 
    div[data-testid="stSidebar"] h3  { color: #a0aec0 !important; }
    div[data-testid="stSidebar"] .stSlider label     { color: #c8d6f0 !important; font-size: 0.85rem; }
    div[data-testid="stSidebar"] .stCaption          { color: #718096 !important; }

    /* ── Streamlit native metric tweaks ──────────────────────────────────── */
    div[data-testid="stMetricValue"] { font-size: 2rem !important; font-weight: 700; }

    /* ── Tab styling ─────────────────────────────────────────────────────── */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.9rem;
    }

    /* ── Dataframe ───────────────────────────────────────────────────────── */
    .stDataFrame thead tr th {
        background-color: #667eea !important;
        color: white !important;
        font-weight: 600;
    }

    /* ── Section divider ─────────────────────────────────────────────────── */
    hr { border: none; border-top: 1px solid #e2e8f0; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _init_session_state():
    """Initialize session state keys if they don't exist."""
    defaults = {
        "df_raw": None,
        "df_features": None,
        "df_results": None,
        "df_priority": None,
        "labels_df": None,
        "data_summary": None,
        "explanations": None,
        "detection_config": DEFAULT_CONFIG.copy(),
        "data_loaded": False,
        "detection_run": False,
        # ── Bug-fix: track the contamination value used in the CURRENT results ──
        # This lets us detect when the slider changes and force a retrain.
        "trained_contamination": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _run_pipeline(retrain: bool = False):
    """
    Run the full feature + detection + priority pipeline.

    Bug-fix: The contamination slider value is written to
    st.session_state.detection_config BEFORE this function is called.
    If the user clicked ▶ Run (retrain=False) but the contamination has
    changed since the last run, we must still retrain the Isolation Forest —
    otherwise load_saved_model() returns the old model from disk and the
    new contamination value is silently ignored.
    """
    current_contamination = st.session_state.detection_config["if_contamination"]
    prev_contamination    = st.session_state.get("trained_contamination")

    # Force retrain when contamination changed, even if retrain=False
    if prev_contamination is not None and current_contamination != prev_contamination:
        retrain = True

    with st.spinner("Engineering features..."):
        df_features = engineer_features(st.session_state.df_raw)
        st.session_state.df_features = df_features

    with st.spinner("Running anomaly detection..."):
        df_results = run_full_detection_pipeline(
            df_features,
            config=st.session_state.detection_config,
            retrain=retrain,
        )
        st.session_state.df_results = df_results
        # Record which contamination produced these results
        st.session_state.trained_contamination = current_contamination

    with st.spinner("Computing priority scores..."):
        df_priority = add_priority_scores(df_results)
        st.session_state.df_priority = df_priority

    with st.spinner("Generating explanations..."):
        explanations = explain_all_flagged(df_results)
        st.session_state.explanations = explanations

    st.session_state.detection_run = True


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────

def _sidebar():
    with st.sidebar:
        st.markdown("## ⚡ Electricity\nAnomaly Detector")
        st.markdown("---")

        page = st.radio(
            "Navigate to:",
            [
                "1. Overview Dashboard",
                "2. Upload Dataset",
                "3. Household Profiles",
                "4. Anomaly Detection",
                "5. Investigation Reports",
                "6. Priority Queue",
                "7. Verified Feedback",
                "8. Model Evaluation",
                "9. Download Reports",
                "10. About",
            ],
            index=0,
        )

        st.markdown("---")
        st.markdown("### ⚙️ Detection Settings")

        drop_pct = st.slider(
            "Drop threshold (%)", -90, -20,
            int(st.session_state.detection_config["rule_drop_pct"]),
            help="Flag readings more than this % below the household historical mean.",
        )
        spike_pct = st.slider(
            "Spike threshold (%)", 50, 400,
            int(st.session_state.detection_config["rule_spike_pct"]),
            help="Flag readings more than this % above the household historical mean.",
        )
        contamination = st.slider(
            "IF contamination", 0.01, 0.30,
            float(st.session_state.detection_config["if_contamination"]),
            step=0.01,
            help="Fraction of readings the Isolation Forest treats as anomalous. "
                 "Changing this forces a model retrain when ▶ Run is clicked.",
        )

        # ── Persist slider values into config ─────────────────────────────────
        st.session_state.detection_config.update({
            "rule_drop_pct":    float(drop_pct),
            "rule_spike_pct":   float(spike_pct),
            "if_contamination": contamination,
        })

        # ── Show which contamination produced current displayed results ────────
        trained_c = st.session_state.get("trained_contamination")
        if trained_c is not None:
            stale = abs(trained_c - contamination) > 1e-9
            if stale:
                st.warning(
                    f"⚠️ Slider = **{contamination:.2f}** | "
                    f"Results use **{trained_c:.2f}**. "
                    "Click **▶ Run** to update."
                )
            else:
                st.success(f"✅ Results use contamination = **{trained_c:.2f}**")

        if st.session_state.data_loaded:
            st.markdown("---")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("▶ Run", use_container_width=True):
                    _run_pipeline(retrain=False)
                    st.rerun()
            with col2:
                if st.button("🔁 Retrain", use_container_width=True):
                    _run_pipeline(retrain=True)
                    st.rerun()

        st.markdown("---")
        st.caption("⚠️ Anomaly flags are NOT proof of electricity theft. All findings require human investigation.")

    return page


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 1: OVERVIEW DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

def page_overview():
    st.markdown("""
    <div class="main-header">
        <h1>⚡ Electricity Consumption Anomaly Detection</h1>
        <p>AI-Based Investigation & Adaptive Anomaly Detection System | B.Tech CSE (AI & ML) Mini-Project</p>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.data_loaded:
        st.markdown("""
        <div class="info-box">
        👋 <strong>Welcome!</strong> Start by loading the sample dataset or uploading your own on the <strong>Upload Dataset</strong> page.
        </div>
        """, unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📂 Load Sample Dataset", use_container_width=True):
                _load_sample_data()
                st.rerun()
        with col2:
            st.markdown("**Or navigate to Upload Dataset →** to use your own CSV file.")
        return

    summary = st.session_state.data_summary

    # ── Metric cards ──────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card blue">
            <div class="value">{summary['total_readings']:,}</div>
            <div class="label">Total Readings</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card purple">
            <div class="value">{summary['total_households']}</div>
            <div class="label">Households</div></div>""", unsafe_allow_html=True)

    if st.session_state.detection_run:
        df = st.session_state.df_results
        n_flagged = int((df["combined_anomaly"] == 1).sum())
        n_normal = len(df) - n_flagged
        with c3:
            st.markdown(f"""<div class="metric-card green">
                <div class="value">{n_normal:,}</div>
                <div class="label">Normal Readings</div></div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""<div class="metric-card red">
                <div class="value">{n_flagged}</div>
                <div class="label">Flagged Readings</div></div>""", unsafe_allow_html=True)
    else:
        with c3:
            st.markdown(f"""<div class="metric-card green">
                <div class="value">–</div>
                <div class="label">Normal (run detection)</div></div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""<div class="metric-card orange">
                <div class="value">–</div>
                <div class="label">Flagged (run detection)</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Data quality bar chart ────────────────────────────────────────────────
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.subheader("📊 Data Quality Breakdown")
        quality = summary.get("data_quality_breakdown", {})
        if quality:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            labels_q = list(quality.keys())
            values_q = list(quality.values())
            colors_q = ["#2ca02c" if l == "ok" else "#d62728" if "invalid" in l else "#ff7f0e" for l in labels_q]
            bars = ax.barh(labels_q, values_q, color=colors_q, edgecolor="white")
            ax.set_xlabel("Number of Readings")
            ax.set_title("Reading Quality")
            ax.bar_label(bars, padding=3)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with col_b:
        st.subheader("📈 Dataset Information")
        info_rows = [
            ("Date Range", summary["month_range"]),
            ("Mean Consumption", f"{summary['mean_consumption_kwh']} kWh/month"),
            ("Median Consumption", f"{summary['median_consumption_kwh']} kWh/month"),
            ("Min Consumption", f"{summary['min_consumption_kwh']} kWh"),
            ("Max Consumption", f"{summary['max_consumption_kwh']} kWh"),
            ("Missing Readings", str(summary["missing_readings"])),
            ("Zero Readings", str(summary["zero_readings"])),
        ]
        info_df = pd.DataFrame(info_rows, columns=["Property", "Value"])
        st.dataframe(info_df, use_container_width=True, hide_index=True)

    if st.session_state.detection_run:
        st.markdown("---")
        st.subheader("🔍 Detection Method Breakdown")
        df = st.session_state.df_results
        method_counts = df[df["combined_anomaly"] == 1]["detection_method"].value_counts()
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        colors_m = ["#667eea", "#eb3349", "#f7971e"]
        ax2.bar(method_counts.index, method_counts.values, color=colors_m[:len(method_counts)], edgecolor="white")
        ax2.set_ylabel("Count of Flagged Readings")
        ax2.set_title("How Anomalies Were Detected")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("""
    <div class="warning-box">
    ⚠️ <strong>Important Disclaimer:</strong> Anomaly flags generated by this system are statistical
    observations only. They do NOT prove electricity theft, meter tampering, or any specific cause.
    All flagged cases require human investigation to determine the actual reason.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 2: UPLOAD DATASET
# ─────────────────────────────────────────────────────────────────────────────

def page_upload():
    st.title("📂 Upload Dataset")

    tab1, tab2 = st.tabs(["Load Sample Data", "Upload Your Own CSV"])

    with tab1:
        st.markdown("""
        The **sample dataset** is a synthetic dataset created for development and testing.
        It contains 1,200 monthly readings for 50 households with deliberately injected anomalies.

        > **Disclaimer**: This is synthetic data. It does not represent real consumption patterns
        and cannot be used to evaluate real-world detection performance.
        """)
        if st.button("📂 Load Sample Dataset", key="load_sample_btn"):
            _load_sample_data()
            st.success(f"✅ Sample data loaded: {st.session_state.data_summary['total_readings']} rows, "
                       f"{st.session_state.data_summary['total_households']} households.")
            if st.session_state.data_summary.get("missing_readings", 0) == 0:
                st.info("Data quality: All readings are valid (no missing or invalid values).")

    with tab2:
        st.markdown("""
        Upload your own electricity consumption CSV file.

        **Required columns:**
        - `household_id` — unique household identifier
        - `month` — reading period (e.g., "2023-01", "2023-01-01")
        - `consumption_kwh` — monthly consumption in kWh

        **Optional columns:** `meter_type`, `location_type`

        If your file uses different column names, use the **Column Mapping** section below.
        """)

        uploaded_file = st.file_uploader(
            "Choose a CSV file", type=["csv"], key="csv_upload"
        )

        if uploaded_file is not None:
            # Show column mapping UI
            try:
                preview_df = pd.read_csv(uploaded_file, nrows=5)
                uploaded_file.seek(0)  # Reset for actual loading
                st.subheader("Preview (first 5 rows)")
                st.dataframe(preview_df, use_container_width=True)

                st.subheader("Column Mapping")
                st.markdown(
                    "If your column names are different from our expected names, "
                    "map them here. Leave blank if the column name already matches."
                )
                available_cols = ["(not present)"] + list(preview_df.columns)
                col_map = {}
                row_cols = st.columns(3)
                with row_cols[0]:
                    hh_col = st.selectbox("household_id column", available_cols)
                    if hh_col != "(not present)":
                        col_map[hh_col] = "household_id"
                with row_cols[1]:
                    month_col = st.selectbox("month column", available_cols)
                    if month_col != "(not present)":
                        col_map[month_col] = "month"
                with row_cols[2]:
                    kwh_col = st.selectbox("consumption_kwh column", available_cols)
                    if kwh_col != "(not present)":
                        col_map[kwh_col] = "consumption_kwh"

                if st.button("✅ Load This File"):
                    try:
                        df = load_csv(uploaded_file, column_mapping=col_map if col_map else None)
                        warnings_list = validate_upload(df)
                        summary = get_data_summary(df)
                        st.session_state.df_raw = df
                        st.session_state.data_summary = summary
                        st.session_state.data_loaded = True
                        st.session_state.detection_run = False
                        for w in warnings_list:
                            st.warning(f"⚠️ {w}")
                        st.success(
                            f"✅ File loaded: {summary['total_readings']} rows, "
                            f"{summary['total_households']} households."
                        )
                    except ValueError as e:
                        st.error(f"❌ {e}")

            except Exception as e:
                st.error(f"❌ Could not read the uploaded file. Please ensure it is a valid CSV. ({e})")

        st.markdown("---")
        st.subheader("📡 Public Dataset Suggestion")
        st.markdown("""
        For real-world testing, consider:

        **UCI Machine Learning Repository — Individual Household Electric Power Consumption**
        - URL: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
        - Contains real minute-level power consumption for one household (2006–2010)
        - No verified tampering labels are included
        - You would need to aggregate to monthly readings before uploading

        > **Note:** We have NOT downloaded or verified this dataset ourselves.
        > Please review the dataset's license and terms before use.
        > Real-world data without verified labels cannot be used to report tampering detection accuracy.
        """)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 3: HOUSEHOLD PROFILES
# ─────────────────────────────────────────────────────────────────────────────

def page_household_profiles():
    st.title("🏠 Household Consumption Profiles")
    _require_data()

    df = st.session_state.df_raw if st.session_state.df_features is None \
        else st.session_state.df_features

    households = sorted(df["household_id"].unique())

    col1, col2 = st.columns([1, 3])
    with col1:
        selected_hh = st.selectbox("Select Household", households)

    hh_df = df[df["household_id"] == selected_hh].copy()
    hh_df["month_str"] = hh_df["month"].astype(str)

    with col2:
        st.markdown(f"**{len(hh_df)} readings** for {selected_hh}")

    # ── Consumption time-series chart ─────────────────────────────────────────
    st.subheader(f"📈 Monthly Consumption — {selected_hh}")
    fig, ax = plt.subplots(figsize=(10, 4))

    x = range(len(hh_df))
    ax.plot(list(x), hh_df["consumption_kwh"].tolist(), marker="o",
            color="#667eea", linewidth=2, markersize=5, label="Consumption")

    if "hist_mean" in hh_df.columns:
        means = hh_df["hist_mean"].tolist()
        ax.plot(list(x), means, "--", color="#11998e", linewidth=1.5,
                alpha=0.7, label="Historical Mean (up to that month)")

    # Highlight flagged rows if detection has run
    if st.session_state.detection_run:
        df_results = st.session_state.df_results
        flagged_months = set(
            df_results[
                (df_results["household_id"] == selected_hh) &
                (df_results["combined_anomaly"] == 1)
            ]["month"].astype(str)
        )
        for i, (_, r) in enumerate(hh_df.iterrows()):
            if str(r["month"]) in flagged_months:
                ax.axvspan(i - 0.4, i + 0.4, alpha=0.15, color="red", label="_nolegend_")
                ax.plot(i, r["consumption_kwh"], "rv", markersize=10, label="_nolegend_")

    ax.set_xticks(list(x))
    ax.set_xticklabels(hh_df["month_str"].tolist(), rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Consumption (kWh)")
    ax.set_xlabel("Month")
    ax.legend()
    ax.set_title(f"Monthly Consumption — {selected_hh}")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ── Statistics table ──────────────────────────────────────────────────────
    st.subheader("📊 Household Statistics")
    kwh = hh_df["consumption_kwh"].dropna()
    stats = {
        "Mean Consumption": f"{kwh.mean():.2f} kWh",
        "Median Consumption": f"{kwh.median():.2f} kWh",
        "Std Deviation": f"{kwh.std():.2f} kWh",
        "Min Reading": f"{kwh.min():.2f} kWh",
        "Max Reading": f"{kwh.max():.2f} kWh",
        "Zero Readings": str((kwh == 0).sum()),
        "Total Readings": str(len(kwh)),
    }
    st.dataframe(
        pd.DataFrame(stats.items(), columns=["Statistic", "Value"]),
        use_container_width=True, hide_index=True
    )

    if "meter_type" in hh_df.columns:
        st.markdown(f"**Meter type:** {hh_df['meter_type'].mode()[0] if len(hh_df) > 0 else 'Unknown'}")
    if "location_type" in hh_df.columns:
        st.markdown(f"**Location type:** {hh_df['location_type'].mode()[0] if len(hh_df) > 0 else 'Unknown'}")

    # ── Raw data table ────────────────────────────────────────────────────────
    with st.expander("🔍 View Raw Reading Data"):
        display_cols = ["month_str", "consumption_kwh", "data_quality_flag"]
        if "hist_mean" in hh_df.columns:
            display_cols += ["hist_mean", "pct_dev_from_mean", "z_score"]
        st.dataframe(
            hh_df[[c for c in display_cols if c in hh_df.columns]],
            use_container_width=True, hide_index=True
        )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 4: ANOMALY DETECTION RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def page_anomaly_detection():
    st.title("🔍 Anomaly Detection Results")
    _require_data()

    if not st.session_state.detection_run:
        st.info("Click **▶ Run** in the sidebar to run anomaly detection.")
        return

    df = st.session_state.df_results

    # ── Stale-results banner ───────────────────────────────────────────────────
    trained_c  = st.session_state.get("trained_contamination")
    current_c  = st.session_state.detection_config["if_contamination"]
    if trained_c is not None and abs(trained_c - current_c) > 1e-9:
        st.warning(
            f"⚠️ **Results below used contamination = {trained_c:.2f}.** "
            f"The slider is now set to **{current_c:.2f}**. "
            "Click **▶ Run** in the sidebar to refresh."
        )
    else:
        active_c = trained_c if trained_c is not None else current_c
        st.info(f"ℹ️ Results computed with **IF contamination = {active_c:.2f}**")

    # ── Summary metrics ────────────────────────────────────────────────────────
    n_total   = len(df)
    n_flagged = int((df["combined_anomaly"] == 1).sum())
    n_rule    = int((df["rule_anomaly"] == 1).sum())
    n_if      = int((df["if_anomaly"] == 1).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Readings", f"{n_total:,}")
    c2.metric("Flagged (Combined)", n_flagged)
    c3.metric("Rule-Based Flags", n_rule)
    c4.metric("Isolation Forest Flags", n_if)

    st.markdown("""
    <div class="warning-box">
    ⚠️ <strong>Reminder:</strong> Flagged readings are statistical anomalies. 
    They are NOT confirmed cases of electricity theft or tampering. 
    Each flag requires human investigation.
    </div>
    """, unsafe_allow_html=True)

    # ── Filters ───────────────────────────────────────────────────────────────
    st.subheader("🔎 Filter Results")
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        show_only_flagged = st.checkbox("Show only flagged readings", value=True)
    with col_f2:
        hh_filter = st.multiselect(
            "Filter by household",
            options=sorted(df["household_id"].unique()),
            default=[],
        )
    with col_f3:
        method_filter = st.multiselect(
            "Filter by detection method",
            options=df["detection_method"].unique().tolist(),
            default=[],
        )

    df_display = df.copy()
    if show_only_flagged:
        df_display = df_display[df_display["combined_anomaly"] == 1]
    if hh_filter:
        df_display = df_display[df_display["household_id"].isin(hh_filter)]
    if method_filter:
        df_display = df_display[df_display["detection_method"].isin(method_filter)]

    # ── Results table ─────────────────────────────────────────────────────────
    st.subheader(f"📋 Results ({len(df_display)} rows shown)")

    show_cols = [
        "household_id", "month", "consumption_kwh",
        "hist_mean", "pct_dev_from_mean", "z_score",
        "rule_anomaly", "if_anomaly", "combined_anomaly",
        "detection_method", "data_quality_flag",
    ]
    show_cols = [c for c in show_cols if c in df_display.columns]

    def _highlight_anomaly(row):
        if row.get("combined_anomaly", 0) == 1:
            return ["background-color: #fff0f0"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df_display[show_cols].style.apply(_highlight_anomaly, axis=1),
        use_container_width=True, hide_index=True
    )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 5: INVESTIGATION REPORTS
# ─────────────────────────────────────────────────────────────────────────────

def page_investigation_reports():
    st.title("📋 Explainable Investigation Reports")
    _require_data()

    if not st.session_state.detection_run:
        st.info("Run detection first using **▶ Run** in the sidebar.")
        return

    explanations = st.session_state.explanations
    if not explanations:
        st.success("✅ No anomalies flagged. No investigation reports to display.")
        return

    st.markdown(f"**{len(explanations)} flagged readings** require investigation review.")

    # Filter
    hh_options = sorted({e["household_id"] for e in explanations})
    hh_filter = st.selectbox("Filter by household (optional)", ["All"] + hh_options)

    filtered = explanations if hh_filter == "All" else [
        e for e in explanations if e["household_id"] == hh_filter
    ]

    for exp in filtered:
        with st.container():
            st.markdown(f"""
            <div class="explanation-card">
            <strong>🏠 {exp['household_id']}</strong> | 📅 {exp['month']} |
            🔍 Method: <em>{exp['detection_method']}</em>
            </div>
            """, unsafe_allow_html=True)

            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown(f"**Summary:** {exp['summary']}")

                st.markdown("**📌 Observed Indicators:**")
                for ind in exp["indicators"]:
                    st.markdown(f"  - {ind}")

            with col2:
                st.markdown("**💡 Possible (Non-Fraud) Explanations:**")
                for expl in exp["possible_explanations"]:
                    st.markdown(f"  - {expl}")

            st.markdown(f"**✅ Recommended Action:** {exp['recommended_action']}")
            st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 6: PRIORITY QUEUE
# ─────────────────────────────────────────────────────────────────────────────

def page_priority_queue():
    st.title("🎯 Investigation Priority Queue")
    _require_data()

    if not st.session_state.detection_run:
        st.info("Run detection first using **▶ Run** in the sidebar.")
        return

    df_priority = st.session_state.df_priority
    queue = get_priority_queue(df_priority)

    if queue.empty:
        st.success("✅ No anomalies flagged. Priority queue is empty.")
        return

    # ── Priority counts ────────────────────────────────────────────────────────
    cat_counts = queue["priority_category"].value_counts()
    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 High Priority", cat_counts.get("High", 0))
    c2.metric("🟠 Medium Priority", cat_counts.get("Medium", 0))
    c3.metric("🟢 Low Priority", cat_counts.get("Low", 0))

    st.markdown("""
    <div class="info-box">
    ℹ️ <strong>Priority Score Explained:</strong>
    Scores are computed from: deviation magnitude, detector agreement, zero/repeated readings,
    persistence of the pattern, and data quality. A higher score means more unusual evidence —
    it does NOT mean the reading is confirmed as tampering.
    </div>
    """, unsafe_allow_html=True)

    # ── Priority breakdown chart ───────────────────────────────────────────────
    st.subheader("📊 Priority Distribution")
    fig, ax = plt.subplots(figsize=(5, 3))
    colors_p = {"High": "#d62728", "Medium": "#ff7f0e", "Low": "#2ca02c"}
    cats = [c for c in ["High", "Medium", "Low"] if c in cat_counts.index]
    ax.bar(cats, [cat_counts[c] for c in cats],
           color=[colors_p[c] for c in cats], edgecolor="white")
    ax.set_ylabel("Count")
    ax.set_title("Flagged Cases by Priority Level")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ── Queue table ───────────────────────────────────────────────────────────
    st.subheader("📋 Priority-Ranked Investigation Queue")
    queue_cols = [
        "household_id", "month", "consumption_kwh", "hist_mean",
        "pct_dev_from_mean", "detection_method",
        "priority_score", "priority_category", "priority_description"
    ]
    queue_cols = [c for c in queue_cols if c in queue.columns]

    def _color_priority(val):
        colors_map = {"High": "color: #d62728; font-weight: bold",
                      "Medium": "color: #ff7f0e; font-weight: bold",
                      "Low": "color: #2ca02c; font-weight: bold"}
        return colors_map.get(val, "")

    styled = queue[queue_cols].style.applymap(
        _color_priority, subset=["priority_category"]
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 7: VERIFIED FEEDBACK
# ─────────────────────────────────────────────────────────────────────────────

def page_verified_feedback():
    st.title("✅ Verified Investigation Feedback")

    initialize_database()

    st.markdown("""
    After a human investigator verifies an anomalous reading, record the outcome here.
    This feedback is stored locally and kept **separate from model predictions**.
    It can be used to evaluate detection performance over time.
    """)

    tab1, tab2, tab3 = st.tabs(["Record New Feedback", "View All Feedback", "Retraining Status"])

    with tab1:
        st.subheader("📝 Record Investigation Outcome")

        with st.form("feedback_form"):
            col1, col2 = st.columns(2)
            with col1:
                hh_id = st.text_input(
                    "Household ID",
                    placeholder="e.g. HH001",
                    help="The household identifier from the detection report"
                )
                reading_month = st.text_input(
                    "Reading Month",
                    placeholder="e.g. 2023-06",
                    help="The month that was investigated"
                )
                outcome = st.selectbox(
                    "Investigation Outcome",
                    options=list(OUTCOME_LABELS.keys()),
                    format_func=lambda k: OUTCOME_LABELS[k],
                )
            with col2:
                model_pred = st.selectbox(
                    "Original Model Prediction",
                    options=["anomaly", "normal", "not_scored"],
                    help="What did the system predict? (for reference only)"
                )
                priority_cat = st.selectbox(
                    "Priority Category at Flagging",
                    options=["High", "Medium", "Low", "Unknown"]
                )
                notes = st.text_area(
                    "Reviewer Notes (optional, max 500 characters)",
                    help="Non-sensitive notes about the investigation. Do NOT include personal information.",
                    max_chars=500,
                )

            submitted = st.form_submit_button("💾 Record Outcome")

        if submitted:
            if not hh_id.strip():
                st.error("❌ Household ID is required.")
            elif not reading_month.strip():
                st.error("❌ Reading month is required.")
            else:
                try:
                    record_id = record_feedback(
                        household_id=hh_id.strip(),
                        reading_month=reading_month.strip(),
                        verified_outcome=outcome,
                        model_prediction=model_pred,
                        priority_category=priority_cat,
                        reviewer_notes=notes if notes else None,
                    )
                    st.success(f"✅ Outcome recorded (Record ID: {record_id})")
                except ValueError as e:
                    st.error(f"❌ {e}")

    with tab2:
        st.subheader("📋 All Recorded Feedback")
        feedback = get_all_feedback()
        if not feedback:
            st.info("No feedback recorded yet. Use the 'Record New Feedback' tab.")
        else:
            fb_df = pd.DataFrame(feedback)
            # Human-readable outcome labels
            fb_df["outcome_label"] = fb_df["verified_outcome"].map(OUTCOME_LABELS)
            display_cols = ["household_id", "reading_month", "outcome_label",
                            "model_prediction", "priority_category", "reviewer_notes",
                            "review_timestamp"]
            display_cols = [c for c in display_cols if c in fb_df.columns]
            st.dataframe(fb_df[display_cols], use_container_width=True, hide_index=True)

            summary_data = get_feedback_summary()
            st.subheader("📊 Feedback Summary")
            s1, s2 = st.columns(2)
            s1.metric("Total Records", summary_data["total_feedback_records"])

            if summary_data["by_outcome"]:
                fig, ax = plt.subplots(figsize=(5, 3))
                labels_fb = [OUTCOME_LABELS.get(k, k) for k in summary_data["by_outcome"].keys()]
                values_fb = list(summary_data["by_outcome"].values())
                ax.barh(labels_fb, values_fb, color="#667eea", edgecolor="white")
                ax.set_xlabel("Count")
                ax.set_title("Investigation Outcomes")
                fig.tight_layout()
                s2.pyplot(fig)
                plt.close(fig)

    with tab3:
        st.subheader("🔄 Supervised Retraining Feasibility")
        feasibility = check_retraining_feasibility()
        if feasibility["feasible"]:
            st.success(f"✅ {feasibility['reason']}")
        else:
            st.warning(f"⚠️ {feasibility['reason']}")
        st.markdown(f"""
        | Metric | Value |
        |--------|-------|
        | Total verified records | {feasibility['total_records']} |
        | Confirmed anomaly records | {feasibility['anomaly_records']} |
        | Confirmed normal records | {feasibility['normal_records']} |
        """)
        st.info(
            "**Note:** Even when retraining becomes feasible, you must keep a separate "
            "hold-out evaluation set. The new model must outperform the existing model on "
            "held-out data before being deployed. Do not fabricate improvement claims."
        )


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 8: MODEL EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def page_model_evaluation():
    st.title("📊 Model Evaluation")
    _require_data()

    if not st.session_state.detection_run:
        st.info("Run detection first using **▶ Run** in the sidebar.")
        return

    df_results = st.session_state.df_results
    labels_df = st.session_state.labels_df

    if labels_df is None:
        st.warning(
            "⚠️ No ground-truth labels available. "
            "The sample dataset includes labels in `data/sample_test_labels.csv`. "
            "If you uploaded your own data, evaluation requires a separate labels file."
        )
        st.markdown("""
        **What you can still do:**
        - Examine how many readings were flagged and by which method.
        - Review individual explanation reports.
        - Use the Verified Feedback module to collect ground-truth data over time.
        """)
        return

    st.markdown("""
    > **Disclaimer:** The following metrics are computed on **synthetic data only**.
    > They demonstrate that the system can detect the patterns we deliberately injected.
    > They do NOT represent real-world tampering detection performance.
    """)

    # Run comparison
    comparison = compare_detectors(df_results, labels_df, data_source="synthetic")

    # ── Summary table ─────────────────────────────────────────────────────────
    st.subheader("📋 Detector Comparison")
    st.dataframe(comparison["summary_table"], use_container_width=True, hide_index=True)

    # ── Per-detector details ──────────────────────────────────────────────────
    for key, detector_name, col_name in [
        ("rule_based", "Rule-Based Detector", "rule_anomaly"),
        ("isolation_forest", "Isolation Forest", "if_anomaly"),
        ("combined", "Combined (Either Detector)", "combined_anomaly"),
    ]:
        ev = comparison[key]
        with st.expander(f"🔍 {detector_name} — Detailed Results"):
            if "error" in ev:
                st.error(ev["error"])
                continue

            c1, c2, c3 = st.columns(3)
            c1.metric("Precision", f"{ev['precision']:.3f}")
            c2.metric("Recall", f"{ev['recall']:.3f}")
            c3.metric("F1 Score", f"{ev['f1_score']:.3f}")

            c4, c5, c6, c7 = st.columns(4)
            c4.metric("True Positives", ev["true_positives"])
            c5.metric("False Positives", ev["false_positives"])
            c6.metric("True Negatives", ev["true_negatives"])
            c7.metric("False Negatives", ev["false_negatives"])

            # Confusion matrix heatmap
            cm = np.array(ev["confusion_matrix"])
            fig, ax = plt.subplots(figsize=(4, 3))
            im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Predicted Normal", "Predicted Anomaly"])
            ax.set_yticklabels(["Actual Normal", "Actual Anomaly"])
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black",
                            fontsize=16, fontweight="bold")
            ax.set_title(f"Confusion Matrix — {detector_name}")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("**⚠️ Limitations:**")
            for lim in ev.get("limitations", []):
                st.markdown(f"  - {lim}")

            st.caption(ev.get("disclaimer", ""))

    # ── Anomaly type breakdown ────────────────────────────────────────────────
    st.subheader("📊 Detection Rate by Anomaly Type")
    breakdown = anomaly_type_breakdown(df_results, labels_df, "combined_anomaly")
    if not breakdown.empty:
        st.dataframe(breakdown, use_container_width=True, hide_index=True)

        fig_b, ax_b = plt.subplots(figsize=(8, 4))
        rates = [float(r.strip("%")) for r in breakdown["Detection Rate"]]
        ax_b.barh(breakdown["Anomaly Type"], rates,
                  color="#667eea", edgecolor="white")
        ax_b.set_xlabel("Detection Rate (%)")
        ax_b.set_title("Detection Rate per Anomaly Type (Combined Detector, Synthetic Data)")
        ax_b.set_xlim(0, 110)
        for i, v in enumerate(rates):
            ax_b.text(v + 1, i, f"{v:.0f}%", va="center")
        fig_b.tight_layout()
        st.pyplot(fig_b)
        plt.close(fig_b)

    st.markdown("""
    <div class="warning-box">
    ⚠️ <strong>Important:</strong> These detection rates apply only to the specific
    synthetic patterns we deliberately injected. Real consumption data contains far
    more variation. A model that performs well on synthetic data may not perform
    equally well on real-world data.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 9: DOWNLOAD REPORTS
# ─────────────────────────────────────────────────────────────────────────────

def page_download_reports():
    st.title("⬇️ Download Reports")
    _require_data()

    if not st.session_state.detection_run:
        st.info("Run detection first to generate downloadable reports.")
        return

    df = st.session_state.df_priority
    explanations = st.session_state.explanations

    st.markdown("Download CSV files from the analysis for your records.")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📊 Full Detection Results")
        csv_all = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download All Results (CSV)",
            data=csv_all,
            file_name="electricity_anomaly_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(f"{len(df)} rows")

    with col2:
        st.subheader("🔴 Flagged Cases Only")
        flagged_df = df[df["combined_anomaly"] == 1]
        csv_flagged = flagged_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Flagged Cases (CSV)",
            data=csv_flagged,
            file_name="flagged_cases.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption(f"{len(flagged_df)} flagged rows")

    with col3:
        st.subheader("📋 Investigation Reports")
        if explanations:
            report_rows = []
            for e in explanations:
                report_rows.append({
                    "household_id": e["household_id"],
                    "month": e["month"],
                    "current_consumption_kwh": e["current_consumption"],
                    "historical_average_kwh": e["historical_average"],
                    "pct_deviation": e["pct_deviation"],
                    "detection_method": e["detection_method"],
                    "summary": e["summary"],
                    "recommended_action": e["recommended_action"],
                })
            reports_df = pd.DataFrame(report_rows)
            csv_reports = reports_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Reports (CSV)",
                data=csv_reports,
                file_name="investigation_reports.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.caption(f"{len(report_rows)} explanation reports")
        else:
            st.info("No flagged cases to report.")

    st.markdown("---")
    st.markdown("""
    > **Disclaimer:** All downloaded reports include statistical anomaly flags only.
    > They do not constitute evidence of electricity theft or tampering.
    > Reports should be handled according to your organization's data handling policies.
    """)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE 10: ABOUT
# ─────────────────────────────────────────────────────────────────────────────

def page_about():
    st.title("ℹ️ About This Project")

    st.markdown("""
    ## AI-Based Electricity Consumption Investigation & Adaptive Anomaly Detection System

    **Type:** B.Tech CSE (AI & ML) Mini-Project  
    **Technology Stack:** Python · Pandas · NumPy · Scikit-learn · Streamlit · Matplotlib · SQLite

    ---

    ### What This System Does

    This system analyzes monthly electricity consumption records for multiple households and:

    1. **Profiles** each household's historical consumption patterns individually
    2. **Detects** unusual readings using two complementary methods:
       - A **rule-based detector** with transparent, configurable thresholds
       - An **Isolation Forest** unsupervised ML model that learns normal patterns from data
    3. **Explains** each flagged reading in plain English, including alternative non-fraud causes
    4. **Prioritizes** cases for human investigation using a transparent scoring formula
    5. **Records** verified investigation outcomes in a local SQLite database
    6. **Evaluates** detector performance when ground-truth labels are available

    ---

    ### Algorithm: Isolation Forest

    Isolation Forest is an **unsupervised anomaly detection** algorithm. It works by:
    1. Building many random decision trees on the data
    2. Measuring how many splits are needed to isolate each data point
    3. Points that are easy to isolate (few splits needed) are anomalies — they're "different"
    4. Points that need many splits are normal — they're close to other points

    **Why unsupervised?** Real electricity consumption data rarely has reliable confirmed-theft labels.
    Unsupervised methods learn what "normal" looks like without needing labeled training data.

    ---

    ### What This System Does NOT Do

    - ❌ It does NOT confirm electricity theft or any criminal activity
    - ❌ It does NOT replace human investigation
    - ❌ It does NOT use any personal identifying information
    - ❌ It does NOT require cloud services, paid APIs, or internet connectivity
    - ❌ It does NOT claim to detect all possible anomaly types

    ---

    ### Ethical Considerations

    - All flags are statistical observations, not accusations
    - Multiple innocent explanations are always presented alongside anomaly flags
    - No sensitive personal data is stored
    - Investigation priority does not assume guilt
    - The system is designed to assist human decision-making, not replace it

    ---

    ### Dataset Disclaimer

    The sample dataset is **synthetically generated** for development and demonstration purposes only.
    It does not represent real electricity consumption patterns and cannot be used to
    validate real-world tampering detection performance.

    ---

    ### Future Scope

    - Integration with smart meter APIs for real-time monitoring
    - Temporal clustering to detect coordinated anomalies
    - Supervised retraining as verified labels accumulate
    - Explainable AI (SHAP values) for feature importance visualization
    - Web-based alert notifications for high-priority cases
    """)

    st.markdown("---")
    st.markdown("""
    <small>
    Built with Python 3.x · Streamlit · Scikit-learn · Pandas · Matplotlib · SQLite<br>
    All results shown are from executed experiments on synthetic data only.
    </small>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def _load_sample_data():
    """Load the synthetic sample dataset and its labels."""
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample_electricity_data.csv")
    labels_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample_test_labels.csv")

    if not os.path.isfile(data_path):
        st.error(
            "❌ Sample dataset not found. "
            "Please run `python generate_synthetic_data.py` first."
        )
        return

    try:
        df = load_csv(data_path)
        summary = get_data_summary(df)
        labels = load_labels(labels_path)
        st.session_state.df_raw = df
        st.session_state.data_summary = summary
        st.session_state.labels_df = labels
        st.session_state.data_loaded = True
        st.session_state.detection_run = False
        st.session_state.df_features = None
        st.session_state.df_results = None
        st.session_state.df_priority = None
        st.session_state.explanations = None
    except Exception as e:
        st.error(f"❌ Failed to load sample data: {e}")


def _require_data():
    """Show a warning and stop if no data has been loaded."""
    if not st.session_state.data_loaded:
        st.warning("⚠️ No data loaded. Please go to **Upload Dataset** and load or upload a dataset first.")
        st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    _init_session_state()
    page = _sidebar()

    page_map = {
        "1. Overview Dashboard":      page_overview,
        "2. Upload Dataset":          page_upload,
        "3. Household Profiles":      page_household_profiles,
        "4. Anomaly Detection":       page_anomaly_detection,
        "5. Investigation Reports":   page_investigation_reports,
        "6. Priority Queue":          page_priority_queue,
        "7. Verified Feedback":       page_verified_feedback,
        "8. Model Evaluation":        page_model_evaluation,
        "9. Download Reports":        page_download_reports,
        "10. About":                  page_about,
    }

    page_map[page]()


if __name__ == "__main__":
    main()
