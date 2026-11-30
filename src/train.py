# -*- coding: utf-8 -*-
"""
train.py
========
Model training, cross-validation, encoding comparison, hyperparameter tuning,
and pipeline saving for the Used Car Price Prediction project.

Usage (from project root):
    python src/train.py

This script:
1. Loads and cleans data using leak-free preprocessing (src/preprocessing.py).
2. Evaluates categorical encoding trade-offs (OrdinalEncoder vs OneHotEncoder).
3. Trains and benchmarks multiple regression algorithms across 3 experiments:
   - Primary Model: Without broker_quote or original_price.
   - Broker Quote Experiment: Retaining broker_quote to measure appraisal bias.
   - Original Price Experiment: Retaining original_price with median imputation.
4. Tunes the best model (HistGradientBoostingRegressor) with RandomizedSearchCV (5-fold CV).
5. Persists the tuned model, all benchmark metrics, and UI metadata.

Author : CSD 302 ML Project
"""

import os
import sys
import io
import warnings
import numpy as np
import pandas as pd
import joblib

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "Used_Car_Price_Prediction.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))
from preprocessing import preprocess, build_preprocessor

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute R², MAE, RMSE, and safe MAPE.
    """
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    mask = y_true > 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    return {
        "R2": round(float(r2), 4),
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "MAPE": round(float(mape), 2),
    }


# ---------------------------------------------------------------------------
# Base models
# ---------------------------------------------------------------------------

def get_base_models() -> dict:
    """
    Return candidate estimators for cross-validation benchmark.
    """
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_SEED),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_SEED,
            n_jobs=2,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            random_state=RANDOM_SEED,
        ),
    }


# ---------------------------------------------------------------------------
# Full experiment run
# ---------------------------------------------------------------------------

def run_experiment(
    name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    encoding: str = "ordinal",
) -> pd.DataFrame:
    """
    Train base models on the given feature set with 5-fold CV on training set,
    then evaluate on held-out test set.
    """
    preprocessor = build_preprocessor(X_train, encoding=encoding)
    models = get_base_models()
    rows = []

    print(f"\n{'='*70}")
    print(f"Experiment: {name} [Encoding: {encoding}]")
    print(f"  Features: {X_train.shape[1]} | Train rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"{'='*70}")

    for model_name, estimator in models.items():
        # For Linear and Ridge regression, if running ordinal, note limitation
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

        cv_scores = cross_val_score(
            pipeline, X_train, y_train,
            cv=5, scoring="r2", n_jobs=1,
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        metrics = compute_metrics(y_test.values, y_pred)

        row = {
            "Experiment": name,
            "Encoding": encoding,
            "Model": model_name,
            "CV R² (mean)": round(float(cv_scores.mean()), 4),
            "CV R² (std)": round(float(cv_scores.std()), 4),
            **metrics,
            "Hyperparameters": "Default",
        }
        rows.append(row)

        print(
            f"  {model_name:24s} | "
            f"CV R2={cv_scores.mean():.4f} +/- {cv_scores.std():.4f} | "
            f"Test R2={metrics['R2']:.4f} | "
            f"MAE=INR {metrics['MAE']:,.0f} | "
            f"RMSE=INR {metrics['RMSE']:,.0f}"
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------

def tune_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    encoding: str = "ordinal",
) -> tuple:
    """
    Tune HistGradientBoostingRegressor using RandomizedSearchCV (5-fold CV).
    The search is performed strictly on the training set to prevent leakage.

    Returns
    -------
    tuple
        (best_pipeline, best_cv_score, best_params_str)
    """
    preprocessor = build_preprocessor(X_train, encoding=encoding)

    param_dist = {
        "model__learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
        "model__max_iter": [150, 200, 250, 300],
        "model__max_depth": [5, 7, 10, None],
        "model__min_samples_leaf": [15, 20, 30, 40],
        "model__l2_regularization": [0.0, 0.1, 0.5, 1.0],
        "model__max_leaf_nodes": [25, 31, 45, 63],
    }

    base_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", HistGradientBoostingRegressor(random_state=RANDOM_SEED)),
    ])

    search = RandomizedSearchCV(
        base_pipeline,
        param_distributions=param_dist,
        n_iter=30,
        cv=5,
        scoring="r2",
        random_state=RANDOM_SEED,
        n_jobs=2,
        verbose=1,
    )

    print("\nRunning RandomizedSearchCV on Primary Model (30 iterations x 5-fold CV)...")
    search.fit(X_train, y_train)

    best_cv_score = search.best_score_
    best_params = search.best_params_
    print(f"Best CV R²: {best_cv_score:.4f}")
    print(f"Best Hyperparameters: {best_params}")

    return search.best_estimator_, best_cv_score, str(best_params)


# ---------------------------------------------------------------------------
# Feature Metadata Generation
# ---------------------------------------------------------------------------

def save_feature_metadata(df_raw: pd.DataFrame, meta_path: str):
    """
    Extract unique categorical options directly from data for Streamlit UI dropdowns.
    """
    meta = {
        "makes": sorted([str(m) for m in df_raw["make"].dropna().unique()]),
        "models": sorted([str(m) for m in df_raw["model"].dropna().unique()]),
        "cities": sorted([str(c) for c in df_raw["city"].dropna().unique()]),
        "body_types": sorted([str(b) for b in df_raw["body_type"].dropna().unique()]),
        "fuel_types": sorted([str(f) for f in df_raw["fuel_type"].dropna().unique()]),
        "transmissions": sorted([str(t) for t in df_raw["transmission"].dropna().unique()]),
        "car_ratings": sorted([str(r) for r in df_raw["car_rating"].dropna().unique()]),
    }
    joblib.dump(meta, meta_path)
    print(f"Feature metadata successfully saved to: {meta_path}")


# ---------------------------------------------------------------------------
# Main Training Routine
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("USED CAR PRICE PREDICTION — MODEL TRAINING & EVALUATION PIPELINE")
    print("=" * 70)

    # Save feature metadata first
    raw_df = pd.read_csv(DATA_PATH)
    meta_path = os.path.join(MODEL_DIR, "feature_meta.pkl")
    save_feature_metadata(raw_df, meta_path)

    # ----------------------------------------------------------------
    # Experiment 1 — Primary Model (Without broker_quote, Ordinal Encoding)
    # ----------------------------------------------------------------
    X_no_bq, y = preprocess(DATA_PATH, include_broker_quote=False, include_original_price=False)
    X_train_no, X_test_no, y_train_no, y_test_no = train_test_split(
        X_no_bq, y, test_size=0.2, random_state=RANDOM_SEED
    )

    results_primary_ord = run_experiment(
        name="Primary Model (Without broker_quote)",
        X_train=X_train_no, X_test=X_test_no,
        y_train=y_train_no, y_test=y_test_no,
        encoding="ordinal",
    )

    # ----------------------------------------------------------------
    # Experiment 2 — Categorical Encoding Comparison (OneHot for Linear/Ridge)
    # ----------------------------------------------------------------
    results_primary_ohe = run_experiment(
        name="Encoding Comparison (OneHot)",
        X_train=X_train_no, X_test=X_test_no,
        y_train=y_train_no, y_test=y_test_no,
        encoding="onehot",
    )

    # ----------------------------------------------------------------
    # Experiment 3 — With broker_quote (Appraisal bias study)
    # ----------------------------------------------------------------
    X_with_bq, _ = preprocess(DATA_PATH, include_broker_quote=True, include_original_price=False)
    X_train_bq, X_test_bq, y_train_bq, y_test_bq = train_test_split(
        X_with_bq, y, test_size=0.2, random_state=RANDOM_SEED
    )

    results_with_bq = run_experiment(
        name="With broker_quote (Appraisal Study)",
        X_train=X_train_bq, X_test=X_test_bq,
        y_train=y_train_bq, y_test=y_test_bq,
        encoding="ordinal",
    )

    # ----------------------------------------------------------------
    # Experiment 4 — With original_price (Original MRP study)
    # ----------------------------------------------------------------
    X_op, _ = preprocess(DATA_PATH, include_broker_quote=False, include_original_price=True)
    X_train_op, X_test_op, y_train_op, y_test_op = train_test_split(
        X_op, y, test_size=0.2, random_state=RANDOM_SEED
    )

    results_op = run_experiment(
        name="With original_price (MRP Study)",
        X_train=X_train_op, X_test=X_test_op,
        y_train=y_train_op, y_test=y_test_op,
        encoding="ordinal",
    )

    # Combine baseline experiment results
    all_results = pd.concat(
        [results_primary_ord, results_primary_ohe, results_with_bq, results_op],
        ignore_index=True,
    )

    # ----------------------------------------------------------------
    # Hyperparameter Tuning — Primary Model
    # ----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("HYPERPARAMETER TUNING — Primary Model (HistGradientBoosting)")
    print("=" * 70)
    best_pipeline, best_cv_score, best_params_str = tune_model(
        X_train_no, y_train_no, encoding="ordinal"
    )

    # Evaluate tuned model on held-out test set
    y_pred_tuned = best_pipeline.predict(X_test_no)
    tuned_metrics = compute_metrics(y_test_no.values, y_pred_tuned)

    print("\nTuned Model Held-out Test Set Results:")
    print(f"  Test R²:  {tuned_metrics['R2']:.4f}")
    print(f"  MAE:      INR {tuned_metrics['MAE']:,.2f}")
    print(f"  RMSE:     INR {tuned_metrics['RMSE']:,.2f}")
    print(f"  MAPE:     {tuned_metrics['MAPE']:.2f}%")

    # Add tuned model row to results table (Fix for Issue 6)
    tuned_row = {
        "Experiment": "Primary Model (Without broker_quote)",
        "Encoding": "ordinal",
        "Model": "HistGradientBoosting (Tuned)",
        "CV R² (mean)": round(float(best_cv_score), 4),
        "CV R² (std)": 0.0000,
        **tuned_metrics,
        "Hyperparameters": best_params_str,
    }
    all_results = pd.concat([all_results, pd.DataFrame([tuned_row])], ignore_index=True)

    # ----------------------------------------------------------------
    # Persist Final Pipeline & Experiment Records
    # ----------------------------------------------------------------
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    joblib.dump(best_pipeline, model_path)
    print(f"\nFinal pipeline successfully saved to: {model_path}")

    results_path = os.path.join(MODEL_DIR, "experiment_results.csv")
    all_results.to_csv(results_path, index=False)
    print(f"Complete experiment results saved to: {results_path}")

    print("\nFinal Results Table:")
    print(all_results[["Experiment", "Encoding", "Model", "CV R² (mean)", "R2", "MAE", "RMSE", "MAPE"]].to_string(index=False))


if __name__ == "__main__":
    main()
