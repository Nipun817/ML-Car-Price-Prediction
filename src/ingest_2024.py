# -*- coding: utf-8 -*-
"""
ingest_2024.py
==============
Stage 1 Ingestion Pipeline for the 2024 Cars24 Dataset (Cars24_15012024.xlsx).

Key Objectives & Design Rules:
1. Ingests all 18 individual city sheets, deliberately bypassing the
   incomplete 'Mastersheet' to recover all 145 valid Lucknow records.
2. Strips only trailing empty columns without dropping valid rows.
3. Standardizes column names, casings, and units:
   - Price in Lakhs is converted to integer Indian Rupees (x 100,000).
   - Provenance columns track collection date (2024-01-15, inferred from
     workbook metadata and filename), data source, and price type (asking_price).
   - vehicle_age is derived as (2024 - yr_mfr), documenting that 'Year' is
     manufacturing year, not listing year.
   - Preserves original listing text in 'variant_raw'.
   - Extracts validated 'model' names using a domain dictionary, reporting any
     parsing ambiguities or unmapped listings.
   - Retains missing values for 'total_owners' and 'body_type' rather than
     fabricating synthetic values.
   - Generates a deterministic synthetic pipeline listing_id.
4. Performs strict assertions and outputs:
   - Cleaned dataset: data/processed/cars24_2024_clean.csv (8,384 rows)
   - Audit report: reports/cars24_2024_ingestion_audit.md

Author : CSD 302 ML Project — 2026 Expansion
"""

import os
import sys
import re
import io
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_XLSX_PATH = os.path.join(PROJECT_ROOT, "data", "external", "Cars24_15012024.xlsx")
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
OUTPUT_CSV_PATH = os.path.join(PROCESSED_DIR, "cars24_2024_clean.csv")
AUDIT_MD_PATH = os.path.join(REPORTS_DIR, "cars24_2024_ingestion_audit.md")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# Provenance Constants
SOURCE_DATASET = "Cars24_15012024_teambhp"
INFERRED_SNAPSHOT_DATE = "2024-01-15"  # Inferred from workbook metadata & filename
COLLECTION_YEAR = 2024
PRICE_TYPE = "asking_price"


# ---------------------------------------------------------------------------
# Direct OOXML Excel Reader (Dependency-Free & Robust)
# ---------------------------------------------------------------------------

def parse_shared_strings(z: zipfile.ZipFile) -> list:
    """Parse shared strings XML from xlsx zip archive."""
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    root = ET.fromstring(z.read("xl/sharedStrings.xml"))
    strings = []
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    for si in root.findall(f"{ns}si"):
        t = si.find(f"{ns}t")
        if t is not None:
            strings.append(t.text if t.text is not None else "")
        else:
            text = "".join([
                r.find(f"{ns}t").text for r in si.findall(f"{ns}r")
                if r.find(f"{ns}t") is not None and r.find(f"{ns}t").text is not None
            ])
            strings.append(text)
    return strings


def parse_worksheet(z: zipfile.ZipFile, sheet_path: str, shared_strings: list) -> pd.DataFrame:
    """Parse a single worksheet XML, trimming trailing empty columns."""
    root = ET.fromstring(z.read(sheet_path))
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    sheet_data = root.find(f"{ns}sheetData")
    if sheet_data is None:
        return pd.DataFrame()

    rows = []
    for row_elem in sheet_data.findall(f"{ns}row"):
        row_vals = {}
        for c in row_elem.findall(f"{ns}c"):
            cell_ref = c.attrib.get("r", "")
            col_match = re.match(r"([A-Z]+)", cell_ref)
            col_letter = col_match.group(1) if col_match else ""
            t = c.attrib.get("t")
            v = c.find(f"{ns}v")
            val = v.text if v is not None else None

            if val is not None:
                if t == "s":
                    val = shared_strings[int(val)]
                elif t == "b":
                    val = (val == "1")
            row_vals[col_letter] = val
        rows.append(row_vals)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    cols_sorted = sorted(df.columns, key=lambda x: (len(x), x))
    df = df[cols_sorted]

    # First row is header
    header = df.iloc[0].values
    df = df.iloc[1:].reset_index(drop=True)
    df.columns = header

    # Strip trailing completely empty/unnamed columns (safe clean)
    valid_cols = [c for c in df.columns if pd.notna(c) and str(c).strip() != ""]
    df = df[valid_cols]

    return df


def get_workbook_sheets(z: zipfile.ZipFile) -> list:
    """Retrieve sheet names and target paths from workbook relationships."""
    wb_root = ET.fromstring(z.read("xl/workbook.xml"))
    wb_rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))

    rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in wb_rels}
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    sheets = []
    for s in wb_root.find(f"{ns}sheets"):
        name = s.attrib["name"]
        sheet_id = s.attrib["sheetId"]
        r_id = s.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        target = rel_map[r_id]
        if not target.startswith("xl/"):
            target = "xl/" + target
        sheets.append({"name": name, "sheetId": sheet_id, "path": target})
    return sheets


# ---------------------------------------------------------------------------
# Validated Model Extraction
# ---------------------------------------------------------------------------

# Domain dictionary of known car models in the Indian automotive market
KNOWN_INDIAN_MODELS = [
    # Multi-word models (must match first before single-word substrings)
    "alto 800", "alto k10", "swift dzire", "grand i10 nios", "grand i10", "i20 active",
    "wagon r", "new wagon-r", "wagon-r", "zen estilo", "a star", "s cross", "s-cross",
    "s presso", "s-presso", "baleno rs", "grand vitara", "urban cruiser hyryder",
    "urban cruiser", "innova crysta", "innova hycross", "corolla altis", "land cruiser",
    "etios liva", "kuv 100 nxt", "kuv 100", "kuv100", "tuv 300", "tuv300", "xuv 300",
    "xuv300", "xuv 500", "xuv500", "xuv 700", "xuv700", "scorpio classic", "scorpio n",
    "scorpio-n", "bolero neo", "bolero pik-up", "tiago ev", "tigor ev", "nexon ev",
    "harrier", "safari storme", "safari dicor", "nano genx", "eeco smile", "creta n line",
    "venue n line", "i20 n line", "verna fluidic", "elantra fluidic", "sonata embera",
    "compass trailhawk", "wr-v", "cr-v", "br-v", "slavia", "kushaq", "kodiaq", "octavia vrs",
    "superb", "rapid", "taigun", "virtus", "tiguan", "passat", "polo gti", "cross polo",
    "vento", "ameo", "astor", "hector plus", "hector", "zs ev", "gloster", "comet ev",
    "seltos", "sonet", "carens", "carnival", "ev6", "triber", "kiger", "duster awd",
    "duster", "lodgy", "magnite", "terrano", "sunny", "micra active", "micra", "redigo",
    "redi-go", "go plus", "go+",
    # Single-word models
    "swift", "dzire", "baleno", "brezza", "ertiga", "celerio", "ignis", "ciaz", "alto",
    "omni", "eeco", "gypsy", "zen", "ritz", "sx4", "kizashi", "fronx", "jimny", "invicto",
    "creta", "venue", "i20", "i10", "verna", "santro", "aura", "tucson", "alcazar", "exter",
    "elantra", "xcent", "eon", "getz", "sonata", "santa fe",
    "city", "amaze", "civic", "brio", "jazz", "accord", "mobilio", "elevate",
    "nexon", "tiago", "tigor", "punch", "altroz", "safari", "hexa", "aria", "zest", "bolt",
    "indica", "indigo", "nano", "sumo",
    "scorpio", "bolero", "thar", "marazzo", "xylo", "quanto",
    "innova", "fortuner", "glanza", "rumion", "etios", "yaris", "camry", "corolla", "qualis",
    "polo", "vento", "jetta", "passat", "beetle", "taigun", "tiguan",
    "rapid", "octavia", "superb", "laura", "fabia", "yeti", "kushaq", "slavia", "kodiaq",
    "ecosport", "figo", "aspire", "endeavour", "freestyle", "fiesta", "fusion", "ikon",
    "kwid", "pulse", "scala", "fluence", "koleos",
    "compass", "meridian", "wrangler", "cherokee",
    "cooper", "countryman", "one",
]

# Sort known models by length descending so longer compound names match before substrings
KNOWN_INDIAN_MODELS = sorted(list(set(KNOWN_INDIAN_MODELS)), key=len, reverse=True)


def extract_model_from_listing(make: str, listing: str) -> tuple:
    """
    Extract model name from listing text using validated domain dictionary matching.

    Returns
    -------
    tuple: (matched_model: str or np.nan, is_ambiguous: bool)
    """
    if pd.isna(listing) or not str(listing).strip():
        return np.nan, False

    listing_str = str(listing).strip()
    make_str = str(make).strip().lower() if pd.notna(make) else ""

    text = listing_str.lower()

    # Strip leading make if present
    if make_str and text.startswith(make_str):
        text = text[len(make_str):].strip()

    # Normalize hyphens and multiple spaces for matching
    text_clean = text.replace("-", " ")
    text_clean = re.sub(r"\s+", " ", text_clean)

    # Search for known models
    for km in KNOWN_INDIAN_MODELS:
        km_clean = km.replace("-", " ")
        pattern = r"(?:^|\b)" + re.escape(km_clean) + r"(?:\b|$)"
        if re.search(pattern, text_clean):
            # Standardize canonical representation (e.g., 'wagon r' for 'wagon-r')
            canonical = "wagon r" if "wagon" in km_clean else km_clean
            return canonical, False

    return np.nan, True


# ---------------------------------------------------------------------------
# Main Ingestion Workflow
# ---------------------------------------------------------------------------

def ingest_cars24_2024() -> pd.DataFrame:
    """
    Read all 18 city sheets from Cars24_15012024.xlsx, validate data integrity,
    recover the 145 Lucknow records, and standardize to canonical schema.
    """
    if not os.path.exists(RAW_XLSX_PATH):
        raise FileNotFoundError(f"Input raw dataset not found at: {RAW_XLSX_PATH}")

    print("=" * 70)
    print("STAGE 1: 2024 CARS24 DATASET INGESTION & STANDARDIZATION")
    print("=" * 70)
    print(f"Reading raw workbook: {RAW_XLSX_PATH}")

    city_records = []
    city_counts = {}
    master_records_count = 0

    with zipfile.ZipFile(RAW_XLSX_PATH, "r") as z:
        shared_strings = parse_shared_strings(z)
        sheets = get_workbook_sheets(z)

        for s in sheets:
            sheet_name = s["name"]
            df_sheet = parse_worksheet(z, s["path"], shared_strings)

            if sheet_name.strip().lower() == "mastersheet":
                master_records_count = len(df_sheet)
                continue

            # Process individual city sheets only
            city_counts[sheet_name] = len(df_sheet)
            city_records.append(df_sheet)

    print(f"\nMastersheet record count (observed): {master_records_count}")
    print(f"Total city sheets processed        : {len(city_records)}")

    # Combine all 18 city sheets
    raw_df = pd.concat(city_records, ignore_index=True)
    total_raw_rows = len(raw_df)
    print(f"Combined city sheets row count     : {total_raw_rows}")

    # -----------------------------------------------------------------------
    # Assertions & Verification
    # -----------------------------------------------------------------------
    assert len(city_records) == 18, f"Expected 18 city sheets, found {len(city_records)}"
    assert total_raw_rows == 8384, f"Expected 8,384 total rows, found {total_raw_rows}"
    assert "Lucknow" in city_counts, "Lucknow sheet is missing from workbook!"
    assert city_counts["Lucknow"] == 145, f"Expected 145 Lucknow records, found {city_counts['Lucknow']}"

    # Verify recovery of Lucknow records compared to Mastersheet
    recovered_lucknow = total_raw_rows - master_records_count
    assert recovered_lucknow == 145, f"Expected 145 recovered records, found {recovered_lucknow}"
    print(f"Successfully recovered all {recovered_lucknow} Lucknow records omitted from Mastersheet!")

    # -----------------------------------------------------------------------
    # Column Renaming & Clean Transformations
    # -----------------------------------------------------------------------
    # Source mapping:
    # Year -> yr_mfr
    # Listing -> variant_raw
    # Manufacturer -> make
    # Kms -> kms_run
    # Fuel -> fuel_type
    # Transmission -> transmission
    # Price -> price_inr (Price in Lakhs * 100000)
    # City -> city

    df = pd.DataFrame()

    # Core fields
    df["yr_mfr"] = pd.to_numeric(raw_df["Year"], errors="coerce").astype(int)
    df["make"] = raw_df["Manufacturer"].astype(str).str.strip().str.lower()
    df["variant_raw"] = raw_df["Listing"].astype(str).str.strip()
    df["kms_run"] = pd.to_numeric(raw_df["Kms"], errors="coerce").astype(int)
    df["fuel_type"] = raw_df["Fuel"].astype(str).str.strip().str.lower()
    df["transmission"] = raw_df["Transmission"].astype(str).str.strip().str.lower()
    df["city"] = raw_df["City"].astype(str).str.strip().str.lower()

    # Price conversion: INR Lakhs -> Integer INR
    raw_price_lakhs = pd.to_numeric(raw_df["Price"], errors="coerce")
    df["price_inr"] = (raw_price_lakhs * 100000.0).round().astype(int)

    # Provenance fields
    df["source_dataset"] = SOURCE_DATASET
    df["listing_date"] = INFERRED_SNAPSHOT_DATE
    df["collection_year"] = int(COLLECTION_YEAR)
    df["price_type"] = PRICE_TYPE

    # Derived vehicle_age: (collection_year - yr_mfr)
    df["vehicle_age"] = (COLLECTION_YEAR - df["yr_mfr"]).clip(lower=0)

    # Validated model extraction
    extracted_models = []
    ambiguous_count = 0
    ambiguous_samples = []

    for _, row in df.iterrows():
        model_name, is_ambig = extract_model_from_listing(row["make"], row["variant_raw"])
        extracted_models.append(model_name)
        if is_ambig:
            ambiguous_count += 1
            if len(ambiguous_samples) < 10:
                ambiguous_samples.append((row["make"], row["variant_raw"]))

    df["model"] = extracted_models

    # Placeholders for unrecorded attributes (Requirement 8 & 9)
    # These attributes are absent from this scrape and must remain NaN (not fabricated)
    df["total_owners"] = np.nan
    df["body_type"] = np.nan

    # Deterministic synthetic listing_id (Requirement 10)
    city_slugs = df["city"].str.replace(r"[^a-z0-9]", "", regex=True)
    df["listing_id"] = [
        f"c24_2024_{city_slug}_{i + 1:05d}"
        for i, city_slug in enumerate(city_slugs)
    ]

    # Reorder columns logically
    canonical_columns = [
        "listing_id",
        "source_dataset",
        "listing_date",
        "collection_year",
        "price_type",
        "yr_mfr",
        "vehicle_age",
        "make",
        "model",
        "variant_raw",
        "kms_run",
        "fuel_type",
        "transmission",
        "city",
        "total_owners",
        "body_type",
        "price_inr",
    ]
    df = df[canonical_columns]

    # -----------------------------------------------------------------------
    # Comprehensive Quality Validations
    # -----------------------------------------------------------------------
    print("\n--- Running Final Data Validations ---")
    assert len(df) == 8384, f"Final count mismatch: {len(df)} vs 8,384"
    assert df["listing_id"].nunique() == 8384, "listing_id values are not strictly unique!"
    assert df.duplicated().sum() == 0, "Exact duplicate rows detected!"
    assert df["city"].nunique() == 18, f"Expected 18 unique cities, got {df['city'].nunique()}"
    assert df["price_inr"].min() >= 100000, f"Unusually low price detected: {df['price_inr'].min()}"
    assert df["price_inr"].max() <= 50000000, f"Unusually high price detected: {df['price_inr'].max()}"
    assert df["yr_mfr"].min() >= 2010 and df["yr_mfr"].max() <= 2023, "Manufacturing years outside 2010-2023 range!"
    assert df["kms_run"].min() >= 0, "Negative kms_run detected!"

    # Essential fields must have 0 missing values
    essential_fields = ["yr_mfr", "vehicle_age", "make", "variant_raw", "kms_run", "fuel_type", "transmission", "city", "price_inr"]
    missing_essentials = df[essential_fields].isna().sum()
    for col, count in missing_essentials.items():
        assert count == 0, f"Essential column '{col}' has {count} missing values!"

    print("All validation assertions passed successfully!")

    # -----------------------------------------------------------------------
    # Save Clean Dataset
    # -----------------------------------------------------------------------
    df.to_csv(OUTPUT_CSV_PATH, index=False, encoding="utf-8")
    print(f"\nClean dataset saved to: {OUTPUT_CSV_PATH} ({len(df):,} rows x {len(df.columns)} columns)")

    # -----------------------------------------------------------------------
    # Generate Audit Report
    # -----------------------------------------------------------------------
    generate_audit_report(
        df=df,
        city_counts=city_counts,
        master_count=master_records_count,
        ambiguous_count=ambiguous_count,
        ambiguous_samples=ambiguous_samples,
    )

    return df


def generate_audit_report(
    df: pd.DataFrame,
    city_counts: dict,
    master_count: int,
    ambiguous_count: int,
    ambiguous_samples: list,
):
    """Generate Markdown audit report summarizing Stage 1 ingestion results."""
    lines = []
    lines.append("# Stage 1 Audit Report: 2024 Cars24 Dataset Ingestion")
    lines.append("")
    lines.append(f"**Generated:** 2026-11-30  ")
    lines.append(f"**Raw File:** `data/external/Cars24_15012024.xlsx`  ")
    lines.append(f"**Clean Output:** `data/processed/cars24_2024_clean.csv`  ")
    lines.append(f"**Total Records Ingested:** {len(df):,} rows x {len(df.columns)} columns  ")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append("Stage 1 of the dataset ingestion successfully processed all 18 individual city worksheets from `Cars24_15012024.xlsx`. The incomplete `Mastersheet` tab (8,239 records) was intentionally bypassed as the primary source, successfully recovering **145 valid records from Lucknow** that had been omitted during the workbook's original compilation.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Sheet Ingestion & Lucknow Reconciliation")
    lines.append("")
    lines.append(f"- **Mastersheet Row Count:** {master_count:,}")
    lines.append(f"- **Combined City Sheets Row Count:** {len(df):,}")
    lines.append(f"- **Recovered Records (Lucknow):** +{len(df) - master_count:,} (100% recovered)")
    lines.append("")
    lines.append("### City-Level Breakdown (18 Cities):")
    lines.append("")
    lines.append("| City Worksheet | Row Count | % of Ingested |")
    lines.append("| :--- | :---: | :---: |")
    for city, count in sorted(city_counts.items(), key=lambda x: x[1], reverse=True):
        pct = (count / len(df)) * 100.0
        recovered_note = " *(Recovered cohort)*" if city == "Lucknow" else ""
        lines.append(f"| {city}{recovered_note} | {count:,} | {pct:.2f}% |")
    lines.append(f"| **Total** | **{len(df):,}** | **100.00%** |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Data Transformations & Unit Normalization")
    lines.append("")
    lines.append("1. **Price Conversion:**")
    lines.append("   - Source `Price` is recorded in Indian Rupee Lakhs (e.g. `5.34` = ₹5.34 Lakhs).")
    lines.append("   - Converted to integer Indian Rupees: `price_inr = round(Price * 100,000)`.")
    lines.append(f"   - Min Price: ₹{df['price_inr'].min():,} (₹{df['price_inr'].min()/1e5:.2f} L)")
    lines.append(f"   - Median Price: ₹{df['price_inr'].median():,} (₹{df['price_inr'].median()/1e5:.2f} L)")
    lines.append(f"   - Max Price: ₹{df['price_inr'].max():,} (₹{df['price_inr'].max()/1e5:.2f} L)")
    lines.append("")
    lines.append("2. **Vehicle Age Derivation:**")
    lines.append("   - The source `Year` column represents **vehicle manufacturing year (`yr_mfr`)**, spanning **2010 to 2023**.")
    lines.append("   - Inferred snapshot collection date: **January 15, 2024** (derived from file metadata and author documentation).")
    lines.append("   - `vehicle_age` is calculated as `2024 - yr_mfr`.")
    lines.append("   - *Crucial Finding:* The presence of 2022–2023 cars reflects 1–2 year old pre-owned vehicles listed in January 2024, **NOT continuous temporal market data**.")
    lines.append("")
    lines.append("3. **Model Extraction & Ambiguity Reporting:**")
    lines.append(f"   - Total successfully matched models: **{len(df) - ambiguous_count:,} ({(len(df) - ambiguous_count) / len(df) * 100:.2f}%)**.")
    lines.append(f"   - Ambiguous / unmapped listings: **{ambiguous_count} ({ambiguous_count / len(df) * 100:.2f}%)**.")
    lines.append("   - Unmapped listings have `model` set to `NaN` to avoid inaccurate guesses.")
    if ambiguous_samples:
        lines.append("   - Sample unmapped raw listings:")
        for smk, sraw in ambiguous_samples[:5]:
            lines.append(f"     - `[{smk}]` {sraw}")
    lines.append("")
    lines.append("4. **Handling of Missing Source Attributes:**")
    lines.append("   - `total_owners`: Workbook contains no ownership information. Retained strictly as `NaN` (never fabricated).")
    lines.append("   - `body_type`: Not explicitly labeled. Retained strictly as `NaN` to prevent guessing.")
    lines.append("")
    lines.append("5. **Deterministic Pipeline ID:**")
    lines.append("   - `listing_id` generated as `c24_2024_{city_slug}_{index:05d}`.")
    lines.append("   - Clearly documented as an internal synthetic key, not an original Cars24 ID.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Final Output Schema")
    lines.append("")
    lines.append("| Column Name | Data Type | Null Count | Description |")
    lines.append("| :--- | :--- | :---: | :--- |")
    for col in df.columns:
        dtype_str = str(df[col].dtype)
        null_count = int(df[col].isna().sum())
        lines.append(f"| `{col}` | `{dtype_str}` | {null_count} | Canonical feature |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Next Steps")
    lines.append("")
    lines.append("1. Keep `data/processed/cars24_2024_clean.csv` strictly isolated as an **Out-of-Time Validation Set**.")
    lines.append("2. Do not merge with 2019–2021 historical training data without temporal tagging.")
    lines.append("3. Use this dataset to evaluate 3-year market inflation and depreciation shift between the 2021 baseline and 2024 retail asking prices.")

    with open(AUDIT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Audit report generated at: {AUDIT_MD_PATH}")


if __name__ == "__main__":
    ingest_cars24_2024()
