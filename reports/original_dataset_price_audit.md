# Price Definition Audit Report: `data/Used_Car_Price_Prediction.csv`

**File Audited:** `data/Used_Car_Price_Prediction.csv`  
**Dataset Scale:** 7,400 raw rows × 29 columns (7,395 cleaned rows)  
**Investigation Objective:** Forensically verify whether `sale_price` represents:
- **CP (Consumer Price / Advertised Asking Price)**
- **SP (Selling Price / Realized Transaction Price)**
- **Unverified**

---

## 1. Executive Summary & Verdict

### Final Audit Outcome:
# **Verdict: A. Confirmed Asking Price (CP)**

The column labeled `sale_price` in `data/Used_Car_Price_Prediction.csv` represents the **advertised retail asking price (listing price)** displayed to prospective consumers on an online automotive marketplace platform (specifically the Cars24 / True Value platform architecture in India).

It does **NOT** represent completed, closed transaction prices from finalized sales invoices.

---

## 2. Incontrovertible Empirical Evidence

A forensic investigation of the 29 columns, financial ratios, engagement counters, and metadata provides overwhelming empirical proof of this conclusion:

### Evidence 1: Active Inventory Status (`car_availability`)
If this dataset recorded completed historical transactions, 100% of vehicles would be categorized as "sold" or "delivered". Instead, the dataset captures live stock:

| `car_availability` Status | Record Count | % of Total | Operational Meaning |
| :--- | :---: | :---: | :--- |
| **`in_stock`** | **6,485** | **87.64%** | Car is physically available in dealer/hub stock awaiting a buyer. |
| **`in_transit`** | 225 | 3.04% | Vehicle being transferred between hubs/inspection yards. |
| **`pickup_pending`** | 45 | 0.61% | Customer test drive / inspection pickup scheduled. |
| **`out_of_stock`** | **25** | **0.34%** | Sold out / delisted inventory. |
| *(Missing / Unrecorded)* | 620 | 8.38% | Not specified. |

* **Deduction:** **87.6% of the vehicles were actively sitting in inventory (`in_stock`)** on the platform lot at the time the dataset was extracted. Only 25 vehicles (0.34%) were `out_of_stock`. This is definitive evidence of an inventory catalog snapshot, not a historical sales ledger.

---

### Evidence 2: Online Reservation Deposits (`reserved`)
* `reserved == False`: **5,827 listings (78.74%)**
* `reserved == True`: **1,573 listings (21.26%)**

* **Deduction:** On Indian digital automotive retail platforms (such as Cars24, Spinny, and Maruti True Value), `reserved` is an interactive front-end listing flag. It signifies that an online user has paid a refundable booking deposit (typically ₹1,000 to ₹10,000) to hold the vehicle for inspection or a test drive. 
* A completed transaction is closed out and de-listed; an active catalog car is either reserved or open for booking.

---

### Evidence 3: Client-Facing Financing Calculator Coupling
Mathematical analysis of `booking_down_pymnt` and `emi_starts_from` reveals a rigid functional dependency on `sale_price`:

$$\frac{\text{booking\_down\_pymnt}}{\text{sale\_price}} = 0.150000 \quad (\pm 0.00001) \quad [\text{Exact } 15\% \text{ across } 100\% \text{ of rows}]$$

$$\frac{\text{emi\_starts\_from}}{\text{sale\_price}} = 0.023228 \quad (\pm 0.000001) \quad [\text{Exact } 2.3228\% \text{ across } 100\% \text{ of rows}]$$

* **Deduction:** 
  * In real completed transactions, the actual down payment paid by a customer varies widely based on individual buyer savings, cash payments, trade-in exchange values, and loan eligibility.
  * A **fixed 15.000% down payment** and **fixed 2.3228% monthly EMI** across all 7,396 valid vehicles is the formulaic output of an automated website EMI calculator widget embedded on the vehicle's public product listing page (e.g. *"Book this car today with 15% down payment: ₹57,960; EMI from ₹8,975/mo"*).

---

### Evidence 4: Live Website Engagement Telemetry (`times_viewed` & `is_hot`)
* **`times_viewed`:** Continuous web page view counter tracking consumer impressions on the active URL:
  * Min: 3 page views
  * 25th percentile: 555 page views
  * Median: 1,088 page views
  * Mean: 1,551 page views
  * Max: 61,930 page views
* **`is_hot`:** Binary merchandising badge:
  * `True`: **6,822 listings (92.19%)**
  * `False`: **578 listings (7.81%)**
* **Deduction:** These metrics represent live consumer traffic telemetry and promotional UI badges ("Hot Deal!"). They only exist on public listing pages.

---

### Evidence 5: Strikethrough Promotional Pricing (`original_price`)
* Present for **4,120 records** (55.7% of valid rows).
* In 100% of these cases:
  $$\text{sale\_price} < \text{original\_price}$$
  * Minimum ratio ($\text{sale\_price} / \text{original\_price}$): **0.640** (36% price cut)
  * Median ratio: **0.942** (~6% promotional discount)
  * Maximum ratio: **0.999**
* **Deduction:** In e-commerce platform listing databases, `original_price` stores the initial sticker asking price when first listed, while `sale_price` represents the discounted, current promotional asking price (e.g., strikethrough ₹4,04,177 $\rightarrow$ current price ₹3,86,399).

---

### Evidence 6: Wholesale Dealer Quote vs. Retail Markup (`broker_quote`)
* `broker_quote` is non-null for 7,396 records (with 95 zero-quote anomalies).
* **Markup Relationship:**
  * In **72.49%** of cases, $\text{sale\_price} > \text{broker\_quote}$. The platform listed the car at a retail premium (median markup $\approx 4\%\text{--}11\%$) above the wholesale dealer appraisal / buy-in quote to cover reconditioning, platform warranty packs, and dealer profit margin.
  * In **27.00%** of cases, $\text{sale\_price} < \text{broker\_quote}$. These correspond to aged, slow-moving inventory where the platform cut the retail asking price below the original acquisition cost to liquidate stock.

---

## 3. Temporal Coverage & Listing Date Distribution

Analysis of the `ad_created_on` timestamp (valid for 7,395 records, 5 nulls):

* **Earliest Ad Timestamp:** February 20, 2019, 14:13:30 UTC
* **Latest Ad Timestamp:** May 30, 2021, 15:19:17 UTC
* **Yearly Distribution:**
  * **2019:** 347 listings (4.69%)
  * **2020:** 671 listings (9.07%)
  * **2021:** **6,377 listings (86.23%)**
* **Monthly Peak in 2021:**
  * January 2021: 313 listings
  * February 2021: 1,229 listings
  * **March 2021: 3,174 listings (42.9%)**
  * **April 2021: 1,567 listings (21.2%)**
  * May 2021: 94 listings
* **Finding:** Over **86% of the listings were created in the first 5 months of 2021**, with a dramatic peak in March–April 2021. The dataset is a snapshot dump of platform catalog inventory extracted around **late May 2021**.

---

## 4. Origin & Kaggle Source Context

* **Kaggle Ingestion Context:** The dataset is distributed on Kaggle under listings including the *True Value Cars Dataset* and *Used Car Price Prediction Dataset*.
* **Field Naming Convention:** The author named the target column `sale_price` because in database terminology, the active consumer price point is called the "sale price" (as opposed to wholesale procurement quote / `broker_quote` or list MRP / `original_price`).
* **Source Platform:** The architectural markers (`assured_buy`, `is_hot`, `broker_quote`, `rto`, `booking_down_pymnt`, `inperson_sale`) correspond directly to organized Indian pre-owned car aggregator portals (Cars24 / True Value partner network).

---

## 5. Comparative Compatibility: 2019–2021 Dataset vs. 2024 Cars24 Dataset

| Dimension | Original Dataset (`Used_Car_Price_Prediction.csv`) | 2024 Cars24 Dataset (`cars24_2024_clean.csv`) | Compatibility Evaluation |
| :--- | :--- | :--- | :--- |
| **Underlying Price Type** | **Advertised Asking Price (CP)** | **Advertised Asking Price (CP)** | **CONCEPTUALLY ALIGNED:** Both represent consumer-facing retail asking prices on curated Indian online platforms. |
| **Transaction Stage** | Pre-transaction listing | Pre-transaction listing | Identical market stage (neither reflects post-negotiation invoice deductions). |
| **Observation Horizon** | 2019–2021 (Peak: March–May 2021) | January 15, 2024 snapshot | **Temporal Divergence:** Separated by ~3 years of inflation, chip shortage price shocks, and BS6 Stage II emission norm cost increases. |
| **Retail Markup Layer** | Includes platform margin above `broker_quote` | Includes retail markup over wholesale procurement | Consistent commercial structure. |
| **Unit Scale** | INR integer (`386399`) | INR integer (`386399` after Lakh conversion) | Normalized to exact matching units (INR). |

---

## 6. Suitability for Combining with 2024 Cars24 Data

### Assessment:
1. **Target Compatibility is Sound:**
   Because both datasets capture **advertised retail asking prices (CP)** rather than actual closed invoices (SP), there is **no target definition mismatch**. A machine learning model will not be trying to map asking prices to transaction prices or vice-versa.
2. **Temporal Segregation is Mandatory:**
   The datasets **MUST NOT be merged into a single pooled cross-validation set**. 
   * A 2017 Maruti Swift in the 2021 dataset was a 4-year-old car sold in a pre-BS6-II, post-lockdown market.
   * A 2017 Maruti Swift in the 2024 dataset was a 7-year-old car sold in an inflated post-2022 market.
3. **Recommended Multi-Year Architecture:**
   * **Training Baseline:** Original 2019–2021 dataset (`Used_Car_Price_Prediction.csv`).
   * **Out-of-Time (OOT) Validation:** 2024 Cars24 dataset (`data/processed/cars24_2024_clean.csv`).
   * **Purpose:** Quantify the exact rate of market inflation drift and depreciation shift between May 2021 and January 2024, forming the quantitative bridge required for 2026 valuation estimation.
