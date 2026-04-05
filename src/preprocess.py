"""
preprocess.py
-------------

Purpose
-------
Prepare the raw dealership service dataset for downstream feature engineering.

What this module does
---------------------
This module is the first structured data-preparation step in the project.
It reads the raw CSV file, performs essential record-level cleaning, and
writes out a cleaned dataset that is safer and more consistent for later
stages such as feature engineering, clustering, tuning, and deployment.

Why this module exists
----------------------
Raw business data is rarely ready for modeling as-is. In this project, the
source data can contain:
- duplicate rows
- inconsistent date values
- cost values stored as text ranges instead of numbers
- inconsistent vehicle make labels
- missing values in fields that later steps depend on

Without a dedicated preprocessing stage, those problems would leak into
feature engineering and model training, making the pipeline harder to debug
and less reproducible.

How this module fits into the pipeline
--------------------------------------
The project workflow is designed as a sequence of distinct stages:

1. preprocess.py
   Clean raw source data and save a consistent processed dataset

2. feature_engineering.py
   Build model-ready clustering features from the processed dataset

3. train.py / tune.py / promote_models.py
   Train, evaluate, and deploy versioned clustering models

4. app.py
   Serve promoted models through a Flask API

Design choice
-------------
This module intentionally focuses on "core cleaning" only.
It does not perform feature engineering or model encoding.
That separation keeps responsibilities clear across the project.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

try:
    from src.utils.config import load_config #removed try/except to stardardize imports for Docker.

except ModuleNotFoundError:
    from utils.config import load_config


def parse_cost(value) -> float:
    """
    Convert the raw `cost` value into a numeric float.

    What this function handles
    --------------------------
    The source dataset may store cost in different formats, such as:
    - "100-150"
    - "$250"
    - 300
    - "300.00"

    This helper standardizes those values into a single numeric format.

    Why this matters
    ----------------
    Later stages of the pipeline compute cost-based features such as:
    - total spend
    - average spend
    - payment-type-specific spend

    Those calculations require numeric values, so cost must be parsed
    consistently here.

    Parsing rule used
    -----------------
    - For a range like "100-150", the midpoint is used
    - For a single numeric value, that value is returned
    - For invalid or empty values, NaN is returned

    Parameters
    ----------
    value : any
        Raw value from the input `cost` column.

    Returns
    -------
    float
        Parsed numeric cost, or NaN when parsing fails.
    """
    if pd.isna(value):
        return np.nan

    # If the value is already numeric, keep it as a float.
    if isinstance(value, (int, float, np.number)):
        return float(value)

    # Normalize common formatting characters.
    text = str(value).strip().replace("$", "").replace(",", "")
    if not text:
        return np.nan

    # Example handled here: "100-150" -> midpoint = 125.0
    range_match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*$", text)
    if range_match:
        low = float(range_match.group(1))
        high = float(range_match.group(2))
        return (low + high) / 2.0

    # Example handled here: "250" or "250.5"
    num_match = re.search(r"\d+(?:\.\d+)?", text)
    if num_match:
        return float(num_match.group())

    return np.nan


def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load the raw CSV file and apply project-level cleaning rules.

    What this function does
    -----------------------
    This is the main preprocessing function. It:
    1. reads the raw CSV file
    2. removes duplicate records
    3. coerces date columns into proper datetime format
    4. converts the `cost` field into numeric values
    5. standardizes vehicle make labels
    6. filters the study period to the project date window
    7. removes rows missing fields required by downstream steps

    Why this matters
    ----------------
    This function creates the cleaned dataset that the rest of the project
    depends on. It acts as the boundary between:
    - messy source data
    - reproducible pipeline-ready data

    Parameters
    ----------
    path : str
        Path to the raw CSV file.

    Returns
    -------
    pandas.DataFrame
        Cleaned dataframe ready for feature engineering.

    Raises
    ------
    KeyError
        If required raw-data columns are missing.
    """
    # Read the raw data exactly as provided by the source.
    df = pd.read_csv(path)

    # Remove exact duplicate rows to avoid double-counting records.
    df = df.drop_duplicates(ignore_index=True)

    # These columns are required because later pipeline stages rely on them.
    required_cols = [
        "vin",
        "dealer_name",
        "service_date",
        "sale_date",
        "cost",
        "loyalty_card",
        "make",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required raw-data columns: {missing}")

    # Convert date-like fields into datetime format.
    # Invalid values are converted to NaT instead of crashing the script.
    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce")
    df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")

    # Standardize the cost column into numeric values.
    df["cost"] = df["cost"].apply(parse_cost)

    # Normalize make labels before applying specific corrections.
    df["make"] = df["make"].astype(str).str.upper().str.strip()

    # Map known inconsistencies in vehicle make naming to a standard code.
    fixes = {
        "RAMT": "DODG",
        "MLT": "MB",
        "ROVE": "LAND",
        "LROVER": "LAND",
        "MERCE": "MB",
        "LANDRO": "LAND",
        "SUBARU": "SUBA",
        "MERC": "MB",
        "VOLVO": "VOLV",
        "LANDR": "LAND",
        "DODGE": "DODG",
        "HONDA": "HOND",
        "GENE": "GEN",
        "GENES": "GEN",
    }
    df["make"] = df["make"].replace(fixes)

    # Restrict the dataset to the project's analysis window.
    # This keeps the training data aligned with the study period used in the project.
    df = df[
        (df["service_date"] >= pd.Timestamp("2020-01-01"))
        & (df["service_date"] <= pd.Timestamp("2024-12-31"))
    ].copy()

    # Drop rows missing core values required by downstream logic.
    # These fields are used later in loyalty, cost, time-based, and grouping features.
    df = df.dropna(
        subset=[
            "vin",
            "dealer_name",
            "service_date",
            "cost",
            "loyalty_card",
        ]
    ).reset_index(drop=True)

    return df


def parse_args():
    """
    Parse command-line arguments for the preprocessing script.

    Why this exists
    ---------------
    The project is designed to be runnable from the command line.
    This allows teammates to:
    - use the default project config
    - override file locations when testing
    - reuse the script across environments without editing source code

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Preprocess raw data.")
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--input",
        default=None,
        help="Override raw data path",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Override processed data path",
    )
    return parser.parse_args()


def main():
    """
    Run the preprocessing workflow from the command line.

    Workflow
    --------
    1. Read CLI arguments
    2. Load project configuration
    3. Resolve input and output paths
    4. Load and clean raw data
    5. Save the cleaned dataset to disk

    Why this structure is useful
    ----------------------------
    Keeping the execution logic inside `main()` makes the script easier to:
    - read
    - test
    - import into other modules without automatically running it
    """
    args = parse_args()
    cfg = load_config(args.config)

    # Use command-line overrides when provided; otherwise use config defaults.
    raw_path = args.input or cfg["paths"]["raw_data"]
    out_path = args.output or cfg["paths"]["processed_data"]

    print(f"Loading raw data from {raw_path} ...")
    df = load_and_clean(raw_path)

    print(f"Saving processed data to {out_path} ...")
    df.to_csv(out_path, index=False)

    print(f"Done. {len(df)} rows written.")


if __name__ == "__main__":
    main()