# Stage 1 Audit Report: 2024 Cars24 Dataset Ingestion

**Generated:** 2026-11-30  
**Raw File:** `data/external/Cars24_15012024.xlsx`  
**Clean Output:** `data/processed/cars24_2024_clean.csv`  
**Total Records Ingested:** 8,384 rows x 17 columns  

---

## 1. Executive Summary

Stage 1 of the dataset ingestion successfully processed all 18 individual city worksheets from `Cars24_15012024.xlsx`. The incomplete `Mastersheet` tab (8,239 records) was intentionally bypassed as the primary source, successfully recovering **145 valid records from Lucknow** that had been omitted during the workbook's original compilation.

---

## 2. Sheet Ingestion & Lucknow Reconciliation

- **Mastersheet Row Count:** 8,239
- **Combined City Sheets Row Count:** 8,384
- **Recovered Records (Lucknow):** +145 (100% recovered)

### City-Level Breakdown (18 Cities):

| City Worksheet | Row Count | % of Ingested |
| :--- | :---: | :---: |
| Bangalore | 1,693 | 20.19% |
| Delhi | 1,511 | 18.02% |
| Chennai | 868 | 10.35% |
| Mumbai | 818 | 9.76% |
| Hyderabad | 806 | 9.61% |
| Ahmedabad | 628 | 7.49% |
| Kolkata | 278 | 3.32% |
| Kochi | 259 | 3.09% |
| Surat | 202 | 2.41% |
| Chandigarh | 202 | 2.41% |
| Patna | 189 | 2.25% |
| Nagpur | 167 | 1.99% |
| Jaipur | 156 | 1.86% |
| Lucknow *(Recovered cohort)* | 145 | 1.73% |
| Indore | 144 | 1.72% |
| Rajkot | 122 | 1.46% |
| Coimbatore | 107 | 1.28% |
| Nashik | 89 | 1.06% |
| **Total** | **8,384** | **100.00%** |

---

## 3. Data Transformations & Unit Normalization

1. **Price Conversion:**
   - Source `Price` is recorded in Indian Rupee Lakhs (e.g. `5.34` = ₹5.34 Lakhs).
   - Converted to integer Indian Rupees: `price_inr = round(Price * 100,000)`.
   - Min Price: ₹124,000 (₹1.24 L)
   - Median Price: ₹533,000.0 (₹5.33 L)
   - Max Price: ₹2,720,000 (₹27.20 L)

2. **Vehicle Age Derivation:**
   - The source `Year` column represents **vehicle manufacturing year (`yr_mfr`)**, spanning **2010 to 2023**.
   - Inferred snapshot collection date: **January 15, 2024** (derived from file metadata and author documentation).
   - `vehicle_age` is calculated as `2024 - yr_mfr`.
   - *Crucial Finding:* The presence of 2022–2023 cars reflects 1–2 year old pre-owned vehicles listed in January 2024, **NOT continuous temporal market data**.

3. **Model Extraction & Ambiguity Reporting:**
   - Total successfully matched models: **8,264 (98.57%)**.
   - Ambiguous / unmapped listings: **120 (1.43%)**.
   - Unmapped listings have `model` set to `NaN` to avoid inaccurate guesses.
   - Sample unmapped raw listings:
     - `[datsun]` Datsun Go T
     - `[datsun]` Datsun Go A
     - `[datsun]` Datsun Go A Optional
     - `[mahindra]` Mahindra XUV 3OO W8 (O) 1.2 PETROL
     - `[mahindra]` Mahindra XUV 3OO W6 1.2 PETROL AMT

4. **Handling of Missing Source Attributes:**
   - `total_owners`: Workbook contains no ownership information. Retained strictly as `NaN` (never fabricated).
   - `body_type`: Not explicitly labeled. Retained strictly as `NaN` to prevent guessing.

5. **Deterministic Pipeline ID:**
   - `listing_id` generated as `c24_2024_{city_slug}_{index:05d}`.
   - Clearly documented as an internal synthetic key, not an original Cars24 ID.

---

## 4. Final Output Schema

| Column Name | Data Type | Null Count | Description |
| :--- | :--- | :---: | :--- |
| `listing_id` | `object` | 0 | Canonical feature |
| `source_dataset` | `object` | 0 | Canonical feature |
| `listing_date` | `object` | 0 | Canonical feature |
| `collection_year` | `int64` | 0 | Canonical feature |
| `price_type` | `object` | 0 | Canonical feature |
| `yr_mfr` | `int64` | 0 | Canonical feature |
| `vehicle_age` | `int64` | 0 | Canonical feature |
| `make` | `object` | 0 | Canonical feature |
| `model` | `object` | 120 | Canonical feature |
| `variant_raw` | `object` | 0 | Canonical feature |
| `kms_run` | `int64` | 0 | Canonical feature |
| `fuel_type` | `object` | 0 | Canonical feature |
| `transmission` | `object` | 0 | Canonical feature |
| `city` | `object` | 0 | Canonical feature |
| `total_owners` | `float64` | 8384 | Canonical feature |
| `body_type` | `float64` | 8384 | Canonical feature |
| `price_inr` | `int64` | 0 | Canonical feature |

---

## 5. Next Steps

1. Keep `data/processed/cars24_2024_clean.csv` strictly isolated as an **Out-of-Time Validation Set**.
2. Do not merge with 2019–2021 historical training data without temporal tagging.
3. Use this dataset to evaluate 3-year market inflation and depreciation shift between the 2021 baseline and 2024 retail asking prices.
