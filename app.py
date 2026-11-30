"""
app.py
======
Streamlit application for the Used Car Price Prediction project.

This app loads a pre-trained sklearn Pipeline and predicts the resale price of
a used car based on user-provided vehicle characteristics.

The model is loaded once at startup using st.cache_resource — it does NOT
retrain on every run.

Usage:
    streamlit run app.py

Author : CSD 302 ML Project
"""

import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import joblib

# ---------------------------------------------------------------------------
# Page configuration — must be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Used Car Price Predictor | CSD 302",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — premium dark-themed styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Root and body */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        background-attachment: fixed;
        min-height: 100vh;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.92);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    /* Main content area */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Hero section */
    .hero-container {
        background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(139,92,246,0.15));
        border: 1px solid rgba(99,102,241,0.3);
        border-radius: 20px;
        padding: 2.5rem 3rem;
        margin-bottom: 2rem;
        backdrop-filter: blur(10px);
    }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #818cf8, #c084fc, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.5rem;
        line-height: 1.2;
    }

    .hero-subtitle {
        font-size: 1.0rem;
        color: rgba(255,255,255,0.65);
        margin-bottom: 0;
    }

    /* Metric cards */
    .metric-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        transition: transform 0.2s, border-color 0.2s;
    }

    .metric-card:hover {
        transform: translateY(-3px);
        border-color: rgba(99,102,241,0.5);
    }

    .metric-label {
        font-size: 0.75rem;
        font-weight: 500;
        color: rgba(255,255,255,0.5);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.5rem;
    }

    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #818cf8;
    }

    /* Prediction card */
    .prediction-card {
        background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(5,150,105,0.12));
        border: 2px solid rgba(16,185,129,0.4);
        border-radius: 20px;
        padding: 2.5rem;
        text-align: center;
        margin: 1.5rem 0;
        animation: pulse-glow 2s infinite;
    }

    @keyframes pulse-glow {
        0%, 100% { box-shadow: 0 0 20px rgba(16,185,129,0.1); }
        50%       { box-shadow: 0 0 40px rgba(16,185,129,0.25); }
    }

    .prediction-label {
        font-size: 0.85rem;
        font-weight: 500;
        color: rgba(255,255,255,0.6);
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.75rem;
    }

    .prediction-price {
        font-size: 3.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #34d399, #10b981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.1;
    }

    .prediction-sub {
        font-size: 0.85rem;
        color: rgba(255,255,255,0.45);
        margin-top: 0.75rem;
    }

    /* Warning / info boxes */
    .info-box {
        background: rgba(99,102,241,0.1);
        border-left: 4px solid #818cf8;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin: 1rem 0;
        font-size: 0.875rem;
        color: rgba(255,255,255,0.8);
    }

    .warning-box {
        background: rgba(245,158,11,0.1);
        border-left: 4px solid #f59e0b;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin: 1rem 0;
        font-size: 0.875rem;
        color: rgba(255,255,255,0.8);
    }

    /* Section header */
    .section-header {
        font-size: 1.1rem;
        font-weight: 600;
        color: rgba(255,255,255,0.9);
        padding-bottom: 0.5rem;
        border-bottom: 1px solid rgba(255,255,255,0.1);
        margin-bottom: 1.2rem;
        margin-top: 1.5rem;
    }

    /* Streamlit widget overrides */
    .stSlider > div > div > div > div {
        background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
    }

    .stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        transition: transform 0.15s, opacity 0.15s;
        letter-spacing: 0.03em;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        opacity: 0.9;
    }

    /* Sidebar labels */
    .sidebar-label {
        font-size: 0.75rem;
        font-weight: 600;
        color: rgba(255,255,255,0.5);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 0.3rem;
    }

    /* Hide default streamlit menu */
    #MainMenu { visibility: hidden; }
    footer    { visibility: hidden; }
    header    { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(PROJECT_ROOT, "models", "best_model.pkl")
META_PATH    = os.path.join(PROJECT_ROOT, "models", "feature_meta.pkl")


# ---------------------------------------------------------------------------
# Load model and metadata (cached across sessions)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading prediction model…")
def load_model_and_meta():
    if not os.path.exists(MODEL_PATH):
        return None, None
    pipeline = joblib.load(MODEL_PATH)
    meta     = joblib.load(META_PATH) if os.path.exists(META_PATH) else {}
    return pipeline, meta


pipeline, meta = load_model_and_meta()


# ---------------------------------------------------------------------------
# Helper: format INR
# ---------------------------------------------------------------------------
def format_inr(amount: float) -> str:
    if amount >= 1_00_00_000:
        return f"₹{amount / 1_00_00_000:.2f} Crore"
    elif amount >= 1_00_000:
        return f"₹{amount / 1_00_000:.2f} Lakh"
    else:
        return f"₹{amount:,.0f}"


# ---------------------------------------------------------------------------
# Fallback data (if meta file not available)
# ---------------------------------------------------------------------------
DEFAULT_MAKES  = ["hyundai", "maruti", "honda", "tata", "mahindra",
                  "toyota", "ford", "renault", "volkswagen", "kia",
                  "skoda", "mg", "bmw", "audi", "mercedes-benz",
                  "nissan", "chevrolet", "datsun"]
DEFAULT_MODELS = ["swift", "alto", "i10", "i20", "creta", "venue",
                  "nexon", "baleno", "dzire", "city", "amaze",
                  "kwid", "duster", "ecosport", "polo", "verna",
                  "innova", "fortuner", "thar", "xuv500", "seltos"]
DEFAULT_CITIES = ["delhi", "mumbai", "bangalore", "hyderabad", "chennai",
                  "pune", "noida", "gurgaon", "kolkata", "jaipur",
                  "ahmedabad", "lucknow", "ghaziabad", "new delhi"]
DEFAULT_BODY   = ["hatchback", "sedan", "suv", "muv", "convertible",
                  "minivan", "pickup truck", "coupe"]
DEFAULT_FUELS  = ["petrol", "diesel", "cng", "electric", "lpg"]
DEFAULT_TRANS  = ["manual", "automatic"]

makes       = sorted(meta.get("make_values",        DEFAULT_MAKES))
models_list = sorted(meta.get("model_values",       DEFAULT_MODELS))
cities      = sorted(meta.get("city_values",        DEFAULT_CITIES))
body_types  = sorted(meta.get("body_type_values",   DEFAULT_BODY))
fuel_types  = meta.get("fuel_type_values",          DEFAULT_FUELS)
trans_types = meta.get("transmission_values",       DEFAULT_TRANS)


# ---------------------------------------------------------------------------
# HERO SECTION
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero-container">
    <div class="hero-title">🚗 Used Car Price Predictor</div>
    <div class="hero-subtitle">
        ML-powered valuation for pre-owned vehicles &nbsp;•&nbsp;
        Trained on 7,395 real listings &nbsp;•&nbsp;
        HistGradientBoosting Regressor
    </div>
</div>
""", unsafe_allow_html=True)

# Model status
if pipeline is None:
    st.error(
        "⚠️ **Model not found.** Please run `python src/train.py` from the project root to train and save the model first.",
        icon="🚨"
    )
    st.stop()


# ---------------------------------------------------------------------------
# SIDEBAR — Input Panel
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem;">
        <div style="font-size: 2rem;">🔧</div>
        <div style="font-size: 1.1rem; font-weight: 700; color: white; margin-top: 0.3rem;">
            Vehicle Details
        </div>
        <div style="font-size: 0.75rem; color: rgba(255,255,255,0.4); margin-top: 0.2rem;">
            Fill in details to get a price estimate
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">🏭 Manufacturer & Model</div>', unsafe_allow_html=True)

    make_input = st.selectbox(
        "Car Make (Manufacturer)",
        options=makes,
        index=makes.index("maruti") if "maruti" in makes else 0,
        help="Select the car manufacturer",
        key="make_select"
    )

    model_input = st.selectbox(
        "Car Model",
        options=models_list,
        index=models_list.index("swift") if "swift" in models_list else 0,
        help="Select the specific car model",
        key="model_select"
    )

    body_type_input = st.selectbox(
        "Body Type",
        options=body_types,
        help="Vehicle body style",
        key="body_select"
    )

    st.markdown('<div class="section-header">📅 Year & Mileage</div>', unsafe_allow_html=True)

    yr_mfr_input = st.slider(
        "Manufacturing Year",
        min_value=1995,
        max_value=2023,
        value=2016,
        step=1,
        help="Year the car was manufactured",
        key="year_slider"
    )

    kms_run_input = st.number_input(
        "Kilometres Driven",
        min_value=0,
        max_value=500000,
        value=45000,
        step=1000,
        format="%d",
        help="Total kilometres driven by the car",
        key="kms_input"
    )

    st.markdown('<div class="section-header">⛽ Specifications</div>', unsafe_allow_html=True)

    fuel_type_input = st.selectbox(
        "Fuel Type",
        options=fuel_types,
        help="Type of fuel the car uses",
        key="fuel_select"
    )

    transmission_input = st.selectbox(
        "Transmission",
        options=trans_types,
        help="Manual or Automatic gearbox",
        key="trans_select"
    )

    total_owners_input = st.slider(
        "Number of Previous Owners",
        min_value=1,
        max_value=5,
        value=1,
        step=1,
        help="How many people have previously owned this car",
        key="owners_slider"
    )

    st.markdown('<div class="section-header">📍 Location</div>', unsafe_allow_html=True)

    city_input = st.selectbox(
        "Listing City",
        options=cities,
        index=cities.index("delhi") if "delhi" in cities else 0,
        help="City where the car is listed for sale",
        key="city_select"
    )

    st.markdown('<div class="section-header">🏷️ Optional Details</div>', unsafe_allow_html=True)

    times_viewed = st.number_input(
        "Listing Views (optional)",
        min_value=0,
        max_value=100000,
        value=1000,
        step=100,
        help="Number of times this listing has been viewed online",
        key="views_input"
    )

    with st.expander("🔧 Advanced Options"):
        source_input       = st.selectbox("Source", ["dealer", "individual", "unknown"], key="source")
        car_avail_input    = st.selectbox("Car Availability", ["available", "upcoming"], key="avail")
        assured_buy_input  = st.checkbox("Assured Buy", value=False, key="assured")
        is_hot_input       = st.checkbox("Hot Deal", value=False, key="is_hot")
        reserved_input     = st.checkbox("Reserved", value=False, key="reserved")
        warranty_input     = st.checkbox("Warranty Available", value=False, key="warranty")

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮 Predict Price", use_container_width=True, key="predict_btn")


# ---------------------------------------------------------------------------
# MAIN CONTENT
# ---------------------------------------------------------------------------
col1, col2, col3 = st.columns(3)

current_year = 2024
vehicle_age  = max(0, current_year - yr_mfr_input)
age_x_kms    = vehicle_age * kms_run_input

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Vehicle Age</div>
        <div class="metric-value">{vehicle_age} yrs</div>
    </div>""", unsafe_allow_html=True)

with col2:
    kms_display = f"{kms_run_input / 1000:.1f}K km"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Kilometres Driven</div>
        <div class="metric-value">{kms_display}</div>
    </div>""", unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Previous Owners</div>
        <div class="metric-value">{total_owners_input}</div>
    </div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
if predict_btn:
    # Validate inputs
    if kms_run_input < 0:
        st.error("❌ Kilometres driven cannot be negative.")
        st.stop()

    if yr_mfr_input > current_year:
        st.error("❌ Manufacturing year cannot be in the future.")
        st.stop()

    # Assemble input row matching the primary experiment feature set
    input_data = {
        "yr_mfr":               yr_mfr_input,
        "fuel_type":            fuel_type_input.lower(),
        "kms_run":              kms_run_input,
        "city":                 city_input.lower(),
        "times_viewed":         times_viewed,
        "body_type":            body_type_input.lower(),
        "transmission":         transmission_input.lower(),
        "make":                 make_input.lower(),
        "model":                model_input.lower(),
        "total_owners":         total_owners_input,
        "assured_buy":          assured_buy_input,
        "registered_city":      city_input.lower(),
        "registered_state":     "unknown",
        "is_hot":               is_hot_input,
        "source":               source_input.lower(),
        "car_availability":     car_avail_input.lower(),
        "car_rating":           "great",
        "fitness_certificate":  "True",
        "reserved":             reserved_input,
        "warranty_avail":       warranty_input,
        "ad_year":              current_year,
        "ad_month":             1,
        "vehicle_age":          vehicle_age,
        "age_x_kms":            age_x_kms,
    }

    input_df = pd.DataFrame([input_data])

    with st.spinner("Generating price estimate…"):
        try:
            predicted_price = float(pipeline.predict(input_df)[0])
            predicted_price = max(0, predicted_price)

            # Display prediction
            price_str = format_inr(predicted_price)

            st.markdown(f"""
            <div class="prediction-card">
                <div class="prediction-label">Estimated Resale Price</div>
                <div class="prediction-price">{price_str}</div>
                <div class="prediction-sub">
                    {make_input.title()} {model_input.title()} ({yr_mfr_input}) &nbsp;•&nbsp;
                    {kms_run_input:,} km &nbsp;•&nbsp; {fuel_type_input.title()}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Price range estimate (±15%)
            low_estimate  = predicted_price * 0.85
            high_estimate = predicted_price * 1.15

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Conservative Estimate</div>
                    <div class="metric-value">{format_inr(low_estimate)}</div>
                </div>""", unsafe_allow_html=True)
            with col_b:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Model Estimate</div>
                    <div class="metric-value" style="color:#34d399">{format_inr(predicted_price)}</div>
                </div>""", unsafe_allow_html=True)
            with col_c:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">Optimistic Estimate</div>
                    <div class="metric-value">{format_inr(high_estimate)}</div>
                </div>""", unsafe_allow_html=True)

            st.markdown("""
            <div class="warning-box">
                ⚠️ <strong>Disclaimer:</strong> This prediction is an estimate generated by a machine learning
                model trained on historical listing data from 2021. It reflects patterns in past transactions
                and is <strong>not a guaranteed market price</strong>. Actual resale values depend on the
                vehicle's physical condition, local market conditions, and negotiation. Always consult a
                certified valuation professional before making financial decisions.
            </div>
            """, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"⚠️ Prediction failed: {str(e)}\n\nPlease ensure the model is trained and the input values are valid.")

else:
    # Default state — show instructions
    st.markdown("""
    <div class="info-box">
        📝 <strong>How to use:</strong> Fill in the vehicle details in the sidebar on the left,
        then click <strong>🔮 Predict Price</strong> to get an AI-generated resale price estimate.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Show model information
    st.markdown("### 🤖 About This Model")

    info_col1, info_col2 = st.columns(2)

    with info_col1:
        st.markdown("""
        **Algorithm:** HistGradientBoosting Regressor  
        **Training Data:** 7,395 used car listings (India, 2021)  
        **Hyperparameters:** Tuned with RandomizedSearchCV (50 iterations × 5-fold CV)
        """)

    with info_col2:
        st.markdown("""
        **Features Used:** Vehicle age, make, model, kilometres driven, fuel type,
        transmission, body type, city, number of owners, and 7 other vehicle attributes.
        
        **Not Used:** Broker quote (unavailable at prediction time), EMI/booking payment (target leakage).
        """)

    st.markdown("---")
    st.markdown("### 📊 Key Findings from Model Development")

    findings_col1, findings_col2 = st.columns(2)

    with findings_col1:
        st.markdown("""
        **Most Influential Features:**
        1. 🕐 Vehicle Age — Strongest depreciation signal
        2. 🚙 Car Model — Primary value determinant
        3. 📏 Kilometres Driven — Wear and usage
        4. 🏭 Make / Brand — Premium vs mass-market
        5. 🔄 Transmission — Automatic commands premium
        """)

    with findings_col2:
        st.markdown("""
        **Pricing Insights:**
        - Automatic transmission adds ~40–50% premium
        - SUVs command the highest median prices
        - First-owner cars are worth significantly more
        - Metro city listings tend to fetch higher prices
        - Diesel cars often command a small premium over petrol
        """)

    st.markdown("""
    <div class="info-box">
        ℹ️ <strong>Course Project:</strong> This application was developed as part of CSD 302 — Machine Learning,
        demonstrating a complete end-to-end ML pipeline including data analysis, preprocessing, model training,
        hyperparameter tuning, explainability, and deployment.
    </div>
    """, unsafe_allow_html=True)
