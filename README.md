# Machine Learning–Driven Valuation of Pre-Owned Vehicles

[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.57-red?logo=streamlit)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)](https://shap.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **CSD 302 — Machine Learning Project**  
> A complete, reproducible machine learning pipeline for predicting used car resale prices in India.

---

## Overview

This project builds an end-to-end machine learning system to estimate the resale price of pre-owned vehicles in the Indian market. It goes beyond a typical college assignment to demonstrate professional-grade practices: rigorous data analysis, controlled experiments for ambiguous features, pipeline-based preprocessing to prevent leakage, hyperparameter tuning, model explainability, and a production-ready Streamlit web interface.

---

## Problem Statement

The Indian used-car market is growing rapidly, but accurate pricing remains challenging. Sellers rely on intuition or broker advice; buyers struggle to verify whether a quoted price is fair. A data-driven valuation model can bridge this gap by learning systematic pricing patterns from thousands of historical listings.

**Task:** Given observable vehicle characteristics (make, model, year, fuel type, kilometres driven, etc.), predict the resale price in Indian Rupees (₹).

---

## Dataset

| Property | Value |
|---|---|
| **Source** | Online used car listing platform (India, 2021) |
| **Raw Records** | 7,400 |
| **Columns** | 29 |
| **Target Variable** | `sale_price` (₹, integer) |
| **Working Records** | 7,395 (after removing 4 invalid prices and 1 duplicate) |
| **File** | `data/Used_Car_Price_Prediction.csv` |

The dataset includes vehicle details such as manufacturing year, fuel type, kilometres driven, body type, transmission, number of previous owners, listing city, broker quote, and original on-road price.

> **Important:** The original CSV is never modified. All cleaning and preprocessing operations create a working copy.

---

## Project Structure

```
used-car-price-prediction/
│
├── data/
│   └── Used_Car_Price_Prediction.csv     ← Original dataset (read-only)
│
├── notebooks/
│   └── used_car_price_prediction.ipynb   ← Main academic notebook (19 sections)
│
├── src/
│   ├── preprocessing.py    ← Reusable cleaning and feature engineering
│   ├── train.py            ← Model training, experiments, and tuning
│   └── predict.py          ← Inference module for the Streamlit app
│
├── models/
│   ├── best_model.pkl      ← Saved final pipeline
│   └── feature_meta.pkl    ← Feature metadata for the app
│
├── app.py                  ← Streamlit web application
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Technologies Used

| Component | Technology |
|---|---|
| Data manipulation | NumPy, Pandas |
| Visualisation | Matplotlib, Seaborn |
| Machine learning | scikit-learn |
| Model persistence | joblib |
| Explainability | SHAP |
| Web interface | Streamlit |
| Notebook | Jupyter |

---

## Methodology

### 1. Exploratory Data Analysis
- Distribution analysis of the target variable (`sale_price`)
- Numerical feature correlations and scatter plots
- Categorical feature value counts and their relationship with price
- Vehicle age and mileage depreciation analysis

### 2. Target Leakage Investigation
Carefully investigated four high-correlation features:

| Feature | Correlation | Decision | Reason |
|---|---|---|---|
| `emi_starts_from` | ~1.000 | **Dropped** | Exactly 2.32% of sale_price. Derived post-sale. |
| `booking_down_pymnt` | ~1.000 | **Dropped** | Exactly 15% of sale_price. Derived post-sale. |
| `broker_quote` | ~0.964 | **Experiment** | Non-constant ratio. Availability at prediction time unclear. |
| `original_price` | ~0.986 | **Experiment** | Legitimate feature with 44% missingness. |

### 3. Data Cleaning
- Removed 3 records with `sale_price = 0` (data entry errors)
- Removed 1 record with `sale_price = 35` (data entry error)
- Removed 1 exact duplicate row
- Working dataset: **7,395 rows × 29 columns**

### 4. Feature Engineering
- `vehicle_age`: Derived from `ad_created_on` year (not hardcoded) minus `yr_mfr`
- `age_x_kms`: Interaction term capturing compounding depreciation
- `ad_month`: Month of listing for seasonal signal
- Row with missing `ad_created_on` retained with safe fallback values

### 5. Missing Value Handling
Category distributions were verified before choosing imputation values:

| Column | Missing % | Strategy |
|---|---|---|
| `original_price` | 44.3% | Excluded from primary model; median imputation in experiment |
| `car_availability` | 8.3% | Mode imputation (confirmed from distribution) |
| `transmission` | 7.5% | Mode = 'manual' (confirmed >85% dominant) |
| `body_type` | 1.4% | Mode = 'hatchback' |
| `source` | 1.7% | Labelled 'unknown' as a separate category |
| `registered_city/state` | 0.14% | Filled with `city` / 'unknown' |

### 6. Controlled Experiments
Three model configurations were compared:

| Experiment | Features |
|---|---|
| **A — Primary** | No broker_quote, no original_price |
| **B — Broker Quote** | Includes broker_quote |
| **C — Original Price** | Includes original_price (median imputed) |

**Decision:** Experiment A used as primary model because broker_quote availability at genuine prediction time cannot be established.

### 7. Models Compared
- Linear Regression (baseline)
- Ridge Regression (regularised linear)
- Random Forest Regressor
- HistGradientBoosting Regressor

### 8. Hyperparameter Tuning
`RandomizedSearchCV` with 50 iterations and 5-fold cross-validation on the training set only. The test set was never used during tuning.

---

## Evaluation Results

### Experiment A — Primary Model (without broker_quote or original_price)

| Model | CV R² | Test R² | MAE (₹) | RMSE (₹) | MAPE |
|---|---|---|---|---|---|
| Linear Regression | 0.459 | 0.513 | 1,23,065 | 1,90,290 | 31.82% |
| Ridge Regression | 0.459 | 0.513 | 1,23,038 | 1,90,284 | 31.81% |
| Random Forest | 0.859 | 0.908 | 49,796 | 82,665 | 12.08% |
| HistGradientBoosting (default) | 0.878 | 0.917 | 46,389 | 78,559 | 11.04% |
| **HistGradientBoosting (tuned)** | **0.895** | **0.933** | **41,281** | **70,406** | **9.97%** |

### Experiment B — With broker_quote (for comparison only)

| Model | CV R² | Test R² | RMSE (₹) |
|---|---|---|---|
| Random Forest | 0.929 | 0.973 | 45,111 |
| HistGradientBoosting | 0.945 | 0.977 | 41,429 |

> Including `broker_quote` improves R² to ~0.977 but was **excluded from the primary model** because a user predicting a car's value typically does not have a broker quote before approaching a broker.

### Experiment C — With original_price (median-imputed, no broker_quote)

| Model | Test R² | RMSE (₹) |
|---|---|---|
| Random Forest | 0.934 | 70,340 |
| HistGradientBoosting | 0.943 | 65,228 |

**Key observations:**
- Tree-based models outperform linear models significantly, confirming non-linear relationships in the data
- Including `broker_quote` materially improves R² but raises availability concerns
- Including `original_price` with median imputation provides modest gains
- Residual analysis shows heteroskedasticity at high price ranges (>₹15L)

---

## Key Findings

1. **Vehicle age** is the strongest predictor of resale price — the most critical depreciation signal.
2. **Car model** (make + model) is the primary value determinant — identical ages and mileages can have wildly different values based on brand positioning.
3. **Automatic transmission** commands a 40–50% premium over manual.
4. **SUVs** have the highest median resale prices among all body types.
5. **First-owner cars** are worth significantly more than multi-owner vehicles.
6. **Target leakage** was the most critical risk in this dataset — EMI and booking payment must never be used as features.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Nipun817/ML-Car-Price-Prediction.git
cd ML-Car-Price-Prediction

# Install dependencies
pip install -r requirements.txt
```

---

## Running the Project

### Step 1: Train the model
```bash
python -X utf8 src/train.py
```
This will:
- Run three controlled experiments (primary, with broker_quote, with original_price)
- Perform hyperparameter tuning on the best model
- Save `models/best_model.pkl` and `models/feature_meta.pkl`

### Step 2: Run the Streamlit application
```bash
streamlit run app.py
```
The app will open at `http://localhost:8501`. Select vehicle details in the sidebar and click **Predict Price**.

### Step 3: Open the Jupyter notebook
```bash
jupyter notebook notebooks/used_car_price_prediction.ipynb
```
Run all cells in order. The notebook reproduces the full analysis independently.

---

## Limitations

- **Temporal scope:** All listings are from 2021. The model may not generalise to current market conditions.
- **Platform bias:** Data is from a single listing platform. Pricing norms on other platforms may differ.
- **High-value vehicles:** The model is better calibrated for mass-market cars (₹2L–₹10L) than for premium/luxury vehicles.
- **Missing variant data:** The `variant` column was excluded due to very high cardinality. Including it with appropriate encoding could improve accuracy.
- **No physical condition data:** The model cannot account for accident history, paint condition, service record completeness, or tyre condition.

---

## Future Improvements

- Incorporate real-time market price data via API (e.g., CarDekho, Cars24 public data)
- Use CatBoost or LightGBM with native categorical support and target encoding
- Build prediction confidence intervals using quantile regression or conformal prediction
- Include more recent listing data to reflect current depreciation trends
- Develop a fuzzy matching or NLP component for the `variant` column

---

## Ethical Considerations

- **Bias in historical data:** If a particular brand, body type, or city was underrepresented in the 2021 listings, the model may systematically over- or under-estimate prices for those categories.
- **Not a financial instrument:** This model should be treated as a decision-support tool, not a financial valuation. Used car prices involve physical inspection, documentation verification, and negotiation.
- **Disclaimer:** Predictions are estimates only. The model does not account for accident history, maintenance records, or current market volatility.

---

## Author

**Nipun** | B.Tech Computer Science | CSD 302 — Machine Learning

---

*This project demonstrates a technically sound, reproducible, and explainable machine learning pipeline suitable for academic review and professional portfolio presentation.*
