"""
preprocessing.py
================
Reusable preprocessing functions for the Used Car Price Prediction project.

This module encapsulates cleaning, deterministic domain transformations,
and the scikit-learn ColumnTransformer pipeline for both numerical and
categorical features.

Key Design Principle (Zero Preprocessing Leakage):
All statistical transformations (such as computing column medians or most
frequent categorical modes) are strictly executed inside the scikit-learn
Pipeline / ColumnTransformer so they are fitted independently on training
folds only during cross-validation and final model training.

Author : CSD 302 ML Project
Dataset: Used_Car_Price_Prediction.csv (7,400 rows x 29 columns)
Target : sale_price (Indian Rupees)
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Columns confirmed as target-leakage (derived directly from sale_price)
LEAKAGE_COLUMNS = ["emi_starts_from", "booking_down_pymnt"]

# Columns that are redundant identifiers or superseded by engineered features
DROP_COLUMNS = [
    "car_name",       # Redundant with make + model
    "variant",        # High-cardinality listing text with low generalisation signal
    "rto",            # Redundant with registered_city and registered_state
    "ad_created_on",  # Replaced by engineered ad_year / ad_month features
]

# Random seed for reproducibility
RANDOM_SEED = 42

# Historical dataset reference year (listings span 2019 - 2021)
DATASET_REFERENCE_YEAR = 2021


# ---------------------------------------------------------------------------
# Step 1 — Raw load
# ---------------------------------------------------------------------------

def load_raw(filepath: str) -> pd.DataFrame:
    """
    Load the raw CSV without any modification.

    Parameters
    ----------
    filepath : str
        Path to Used_Car_Price_Prediction.csv

    Returns
    -------
    pd.DataFrame
        The raw dataset.
    """
    df = pd.read_csv(filepath)
    return df


# ---------------------------------------------------------------------------
# Step 2 — Basic cleaning (Row filtering)
# ---------------------------------------------------------------------------

def remove_invalid_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove records that cannot be used for supervised regression:
    - 3 records with sale_price == 0 (invalid transaction records).
    - 1 record with sale_price == 35 (erroneous listing price).
    - 1 exact duplicate record.

    The original CSV file is never modified.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe (expected: 7,395 rows).
    """
    # Remove erroneous zero/near-zero prices
    df = df[df["sale_price"] > 100].copy()

    # Remove exact duplicates (keep first occurrence)
    df = df.drop_duplicates().reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Step 3 — Deterministic Feature Engineering & Domain Imputation
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features and apply strictly deterministic domain rules.
    No statistical aggregates (mean, median, mode) across rows are computed here.

    Transformations
    ---------------
    ad_year / ad_month : Extracted from ad_created_on timestamp. If missing (1 row),
                         falls back deterministically to 2021 / January.
    vehicle_age        : Difference between listing year (ad_year) and manufacturing
                         year (yr_mfr), clipped at 0.
    age_x_kms          : Non-linear interaction between vehicle age and kilometres run.
    registered_city    : Deterministic fallback to listing `city` if unrecorded.
    registered_state   : Deterministic fill with 'unknown' if missing.
    source             : Deterministic fill with 'unknown' if missing.
    fitness_certificate: Ensure boolean type consistency (True / False / NaN).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe.

    Returns
    -------
    pd.DataFrame
        Dataframe with engineered features.
    """
    df = df.copy()

    # Parse ad_created_on — extract year and month
    ad_dates = pd.to_datetime(df["ad_created_on"], errors="coerce")
    df["ad_year"] = ad_dates.dt.year.fillna(DATASET_REFERENCE_YEAR).astype(int)
    df["ad_month"] = ad_dates.dt.month.fillna(1).astype(int)

    # vehicle_age: age at the time of listing
    df["vehicle_age"] = (df["ad_year"] - df["yr_mfr"]).clip(lower=0)

    # Interaction term: vehicle age x kilometres driven
    df["age_x_kms"] = df["vehicle_age"] * df["kms_run"]

    # Deterministic domain-specific substitutions (no statistical leakage):
    if "registered_city" in df.columns and "city" in df.columns:
        df["registered_city"] = df["registered_city"].fillna(df["city"])

    if "registered_state" in df.columns:
        df["registered_state"] = df["registered_state"].fillna("unknown")

    if "source" in df.columns:
        df["source"] = df["source"].fillna("unknown")

    # Ensure fitness_certificate maintains boolean consistency
    # Note: NaN values remain as NaN and will be imputed inside the ColumnTransformer
    if "fitness_certificate" in df.columns:
        # Convert any string representations to actual boolean / None
        def _clean_bool(val):
            if pd.isna(val):
                return np.nan
            if isinstance(val, (bool, np.bool_)):
                return bool(val)
            if isinstance(val, str):
                return val.strip().lower() in ("true", "1", "yes")
            return bool(val)

        df["fitness_certificate"] = df["fitness_certificate"].apply(_clean_bool)

    return df


# ---------------------------------------------------------------------------
# Step 4 — Drop unwanted columns
# ---------------------------------------------------------------------------

def drop_unwanted_columns(
    df: pd.DataFrame,
    include_broker_quote: bool = False,
    include_original_price: bool = False,
) -> pd.DataFrame:
    """
    Remove leakage columns, redundant identifiers, and optional experiment columns.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe after feature engineering.
    include_broker_quote : bool, default=False
        If True, retain broker_quote as a feature (used in controlled experiment).
        Default is False because broker_quote is an internal broker appraisal not
        reliably available at customer valuation time.
    include_original_price : bool, default=False
        If True, retain original_price as a feature (used in controlled experiment).

    Returns
    -------
    pd.DataFrame
        Dataframe ready for feature matrix (X) and target (y) separation.
    """
    to_drop = list(LEAKAGE_COLUMNS) + list(DROP_COLUMNS)

    if not include_broker_quote:
        to_drop.append("broker_quote")

    if not include_original_price:
        to_drop.append("original_price")

    # Drop only columns that actually exist
    to_drop = [c for c in to_drop if c in df.columns]
    df = df.drop(columns=to_drop)

    return df


# ---------------------------------------------------------------------------
# Step 5 — Pipeline ColumnTransformer Builder
# ---------------------------------------------------------------------------

def build_preprocessor(
    df: pd.DataFrame,
    encoding: str = "ordinal",
) -> ColumnTransformer:
    """
    Build a scikit-learn ColumnTransformer that encapsulates statistical imputation
    and categorical encoding:
    - Numerical features: SimpleImputer(strategy='median') -> StandardScaler()
    - Categorical features: SimpleImputer(strategy='most_frequent') -> Encoder

    Statistical imputation is performed entirely inside the pipeline, ensuring zero
    data leakage across cross-validation folds.

    Parameters
    ----------
    df : pd.DataFrame
        The feature dataframe (X), without the target variable.
    encoding : str, default='ordinal'
        Encoding strategy: 'ordinal' for OrdinalEncoder (recommended for tree-based
        models like HistGradientBoosting and RandomForest to avoid high-dimensional
        sparsity), or 'onehot' for OneHotEncoder (recommended for Linear Regression).

    Returns
    -------
    ColumnTransformer
        An unfitted ColumnTransformer ready to be placed in an sklearn Pipeline.
    """
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "bool"]).columns.tolist()

    # Numerical pipeline: impute with median, then scale
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical pipeline: impute with most frequent category, then encode
    if encoding == "onehot":
        cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif encoding == "ordinal":
        cat_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )
    else:
        raise ValueError(f"Unsupported encoding strategy: '{encoding}'. Choose 'ordinal' or 'onehot'.")

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", cat_encoder),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )

    return preprocessor


# ---------------------------------------------------------------------------
# Step 6 — Main preprocessing entry point
# ---------------------------------------------------------------------------

def preprocess(
    filepath: str,
    include_broker_quote: bool = False,
    include_original_price: bool = False,
) -> tuple:
    """
    Full preprocessing entry point: load -> clean rows -> engineer features -> drop.
    Does NOT perform statistical imputation or encoding; those are handled inside
    the scikit-learn pipeline during model fitting to prevent data leakage.

    Parameters
    ----------
    filepath : str
        Path to raw CSV.
    include_broker_quote : bool, default=False
        Whether to include broker_quote in features.
    include_original_price : bool, default=False
        Whether to include original_price in features.

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (un-imputed, un-encoded).
    y : pd.Series
        Target variable (sale_price).
    """
    df = load_raw(filepath)
    df = remove_invalid_records(df)
    df = engineer_features(df)
    df = drop_unwanted_columns(
        df,
        include_broker_quote=include_broker_quote,
        include_original_price=include_original_price,
    )

    y = df["sale_price"]
    X = df.drop(columns=["sale_price"])

    return X, y
