"""
predict.py
==========
Inference module for the Used Car Price Prediction project.

Loads the saved pipeline (models/best_model.pkl) and exposes a simple
predict_price() function used by the Streamlit application.

Author : CSD 302 ML Project
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH   = os.path.join(PROJECT_ROOT, "models", "best_model.pkl")

# Cache the loaded pipeline so Streamlit does not reload on every interaction
_pipeline = None


def _load_pipeline():
    """Load and cache the trained pipeline."""
    global _pipeline
    if _pipeline is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found at {MODEL_PATH}. "
                "Please run `python src/train.py` to train and save the model."
            )
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def predict_price(input_dict: dict) -> float:
    """
    Predict the resale price of a used car.

    Parameters
    ----------
    input_dict : dict
        Dictionary of raw feature values. Expected keys:

        Required:
        - yr_mfr        : int   — Manufacturing year (e.g. 2015)
        - kms_run       : int   — Kilometres driven
        - fuel_type     : str   — 'petrol', 'diesel', 'cng', 'electric'
        - transmission  : str   — 'manual' or 'automatic'
        - total_owners  : int   — Number of previous owners
        - make          : str   — Manufacturer (e.g. 'maruti')
        - model         : str   — Model name (e.g. 'swift')
        - body_type     : str   — 'hatchback', 'sedan', 'suv', etc.
        - city          : str   — City where the car is listed
        - times_viewed  : int   — Listing view count (optional; default 1000)

        Optional (will be filled with sensible defaults if not provided):
        - car_availability : str   — 'available', 'upcoming'
        - source           : str   — 'dealer', 'individual', 'unknown'
        - car_rating       : str   — 'great', 'good', 'fair'
        - registered_city  : str   — Defaults to city
        - registered_state : str   — Defaults to 'unknown'
        - is_hot           : bool  — Whether marked as hot deal
        - assured_buy      : bool  — Whether assured by platform
        - reserved         : bool  — Whether reserved
        - warranty_avail   : bool  — Whether warranty available
        - fitness_certificate : str — 'True' or 'False'
        - ad_year          : int   — Year of listing (defaults to 2024)
        - ad_month         : int   — Month of listing (defaults to 1)

    Returns
    -------
    float
        Predicted resale price in Indian Rupees (₹).
    """
    pipeline = _load_pipeline()

    # Build the feature row with defaults for optional fields
    row = {
        # Core features
        "yr_mfr":               int(input_dict["yr_mfr"]),
        "fuel_type":            str(input_dict["fuel_type"]).lower(),
        "kms_run":              int(input_dict["kms_run"]),
        "city":                 str(input_dict["city"]).lower(),
        "times_viewed":         int(input_dict.get("times_viewed", 1000)),
        "body_type":            str(input_dict["body_type"]).lower(),
        "transmission":         str(input_dict["transmission"]).lower(),
        "make":                 str(input_dict["make"]).lower(),
        "model":                str(input_dict["model"]).lower(),
        "total_owners":         int(input_dict["total_owners"]),

        # Optional / defaulted
        "assured_buy":          bool(input_dict.get("assured_buy", False)),
        "registered_city":      str(input_dict.get("registered_city", input_dict["city"])).lower(),
        "registered_state":     str(input_dict.get("registered_state", "unknown")).lower(),
        "is_hot":               bool(input_dict.get("is_hot", False)),
        "source":               str(input_dict.get("source", "unknown")).lower(),
        "car_availability":     str(input_dict.get("car_availability", "available")).lower(),
        "car_rating":           str(input_dict.get("car_rating", "great")).lower(),
        "fitness_certificate":  str(input_dict.get("fitness_certificate", "True")),
        "reserved":             bool(input_dict.get("reserved", False)),
        "warranty_avail":       bool(input_dict.get("warranty_avail", False)),

        # Engineered features
        "ad_year":              int(input_dict.get("ad_year", 2024)),
        "ad_month":             int(input_dict.get("ad_month", 1)),
    }

    # Derive vehicle_age and age_x_kms (must match engineering in preprocessing.py)
    row["vehicle_age"]  = max(0, row["ad_year"] - row["yr_mfr"])
    row["age_x_kms"]    = row["vehicle_age"] * row["kms_run"]

    input_df = pd.DataFrame([row])

    prediction = pipeline.predict(input_df)[0]
    return float(max(0, prediction))   # Clamp to non-negative


def format_inr(amount: float) -> str:
    """Format a float as an Indian Rupee string with lakhs/crore notation."""
    if amount >= 1_00_00_000:
        return f"₹{amount / 1_00_00_000:.2f} Cr"
    elif amount >= 1_00_000:
        return f"₹{amount / 1_00_000:.2f} L"
    else:
        return f"₹{amount:,.0f}"
