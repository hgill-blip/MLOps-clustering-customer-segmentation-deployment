"""
feature_engineering.py
----------------------

Purpose
-------
Transform the cleaned dealership service dataset into a model-ready
feature table for clustering.

What this module does
---------------------
This module takes the cleaned output from `preprocess.py` and creates
aggregated customer-level features that describe service behavior,
payment patterns, loyalty signals, and dealer-brand alignment.

The result is a single feature table where each row represents one
VIN-owner sequence and each column is intended to help the clustering
model group similar customer/service patterns together.

Why this module exists
----------------------
The raw service dataset is event-based, meaning one customer or vehicle
can appear across many service records over time. Clustering directly on
those raw rows would not reflect stable customer behavior very well.

This module solves that by:
- grouping repeated service events into a customer/VIN-owner sequence
- aggregating activity across that sequence
- calculating interpretable behavioral features
- keeping only one final row per sequence for modeling

Without this step, the training pipeline would be forced to learn from
messy row-level events rather than meaningful customer-level summaries.

How this module fits into the pipeline
--------------------------------------
The project workflow is organized into distinct stages:

1. preprocess.py
   Clean raw source data

2. feature_engineering.py
   Convert cleaned event-level records into clustering features

3. train.py / tune.py / promote_models.py
   Train, evaluate, and deploy dealer-specific clustering models

4. app.py
   Serve promoted clustering models through the API

Design choice
-------------
This module performs feature engineering only.
It does not train models, tune hyperparameters, or serve predictions.

That separation keeps the project easier to:
- understand
- maintain
- debug
- explain to teammates and stakeholders
"""

from __future__ import annotations

import argparse

import pandas as pd

try:
    from src.utils.config import load_config #removed try/except to stardardize imports for Docker.
except ModuleNotFoundError:
    from utils.config import load_config



def coerce_binary(series: pd.Series) -> pd.Series:
    """
    Convert yes/no, true/false, and 1/0 style values into numeric 0/1.

    What this function handles
    --------------------------
    Business data can store binary-style values in inconsistent forms such as:
    - True / False
    - "true" / "false"
    - "Yes" / "No"
    - "Y" / "N"
    - 1 / 0

    Why this matters
    ----------------
    Several engineered features in this project depend on binary fields,
    including:
    - customer_pay
    - warranty_pay
    - appointment
    - loyalty_card

    To compute frequencies and counts correctly, these fields need to be
    standardized into numeric values.

    Parameters
    ----------
    series : pandas.Series
        Input column containing binary-like values.

    Returns
    -------
    pandas.Series
        Numeric series of 0/1 values stored as float.
    """
    mapping = {
        True: 1,
        False: 0,
        "true": 1,
        "false": 0,
        "True": 1,
        "False": 0,
        "yes": 1,
        "no": 0,
        "Yes": 1,
        "No": 0,
        "Y": 1,
        "N": 0,
        "1": 1,
        "0": 0,
        1: 1,
        0: 0,
    }

    out = series.map(mapping)
    out = out.fillna(pd.to_numeric(series, errors="coerce"))
    return out.astype("float")


def build_features(
    df: pd.DataFrame,
    feature_cols: list[str],
    id_cols: list[str],
    dealer_col: str = "dealer_name",
) -> pd.DataFrame:
    """
    Build clustering features from the cleaned dataset.

    What this function does
    -----------------------
    This is the core feature engineering step in the project.
    It transforms event-level dealership records into one row per
    VIN-owner sequence and calculates behavioral features that summarize:

    - service frequency
    - payment behavior
    - car age
    - dealer-brand alignment
    - cost patterns
    - travel distance patterns
    - loyalty indicators

    Why a VIN-owner sequence is used
    --------------------------------
    A VIN alone is not always enough to represent one stable customer unit,
    because a vehicle can change owners over time.

    To handle that, this function creates a sequence identifier like:
        vin-1, vin-2, vin-3

    where each new ownership period becomes a separate analytical unit.

    This helps the clustering model learn from more realistic customer
    behavior segments rather than mixing records across different owners.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned dataframe from `preprocess.py`.
    feature_cols : list[str]
        List of final clustering feature columns expected by the project config.
    id_cols : list[str]
        Identifier columns to preserve in the final output.
    dealer_col : str, default="dealer_name"
        Name of the dealer column.

    Returns
    -------
    pandas.DataFrame
        Final engineered feature table ready for clustering.

    Raises
    ------
    KeyError
        If required source columns or final feature columns are missing.
    """
    # These columns are needed to calculate the project features correctly.
    required_source_cols = [
        "vin",
        dealer_col,
        "service_date",
        "sale_date",
        "customer_pay",
        "warranty_pay",
        "appointment",
        "loyalty_card",
        "cost",
        "distance",
        "make",
        "year",
        "model",
        "mileage",
    ]
    missing = [c for c in required_source_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required processed-data columns: {missing}")

    df = df.copy()

    # Standardize types before building features.
    df["service_date"] = pd.to_datetime(df["service_date"], errors="coerce")
    df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["cost"] = pd.to_numeric(df["cost"], errors="coerce")
    df["distance"] = pd.to_numeric(df["distance"], errors="coerce")
    df["mileage"] = pd.to_numeric(df["mileage"], errors="coerce")

    # Normalize binary-style fields into numeric 0/1 values.
    binary_cols = ["customer_pay", "warranty_pay", "appointment", "loyalty_card"]
    for col in binary_cols:
        df[col] = coerce_binary(df[col])

    # Remove rows that would break downstream feature calculations.
    df = df.dropna(subset=["vin", dealer_col, "service_date", "year", "cost"]).copy()

    # ------------------------------------------------------------------
    # Step 1: Create a VIN-owner sequence identifier
    # ------------------------------------------------------------------
    # Sort records chronologically within each VIN so ownership changes
    # can be identified in order.
    df = df.sort_values(["vin", "service_date"], ascending=[True, True]).copy()

    # Each time sale_date changes within a VIN, treat that as a new owner period.
    df["owner_change"] = df.groupby("vin")["sale_date"].transform(
        lambda x: x.ne(x.shift()).cumsum()
    )

    # Combine VIN + owner sequence into one analytical key.
    df["vin"] = df["vin"].astype(str) + "-" + df["owner_change"].astype(int).astype(str)
    df = df.drop(columns=["owner_change"])

    # ------------------------------------------------------------------
    # Step 2: Activity count features
    # ------------------------------------------------------------------
    # Number of service events within the VIN-owner sequence.
    df["appointment_count"] = df.groupby("vin")["vin"].transform("size")

    # Relative frequencies for payment and booking behavior.
    df["cust_pay_freq"] = df.groupby("vin")["customer_pay"].transform("sum") / df["appointment_count"]
    df["warr_pay_freq"] = df.groupby("vin")["warranty_pay"].transform("sum") / df["appointment_count"]
    df["app_freq"] = df.groupby("vin")["appointment"].transform("sum") / df["appointment_count"]

    # ------------------------------------------------------------------
    # Step 3: Vehicle age feature
    # ------------------------------------------------------------------
    # Measure vehicle age relative to the latest service year in the sequence.
    latest_service_year = df.groupby("vin")["service_date"].transform("max").dt.year
    df["car_age"] = (latest_service_year - df["year"]).clip(lower=0)

    # ------------------------------------------------------------------
    # Step 4: Dealer-brand alignment feature
    # ------------------------------------------------------------------
    # Business assumption:
    # Some dealers primarily align with specific vehicle makes.
    # This feature indicates whether the customer's make matches the dealer's brand.
    dealer_make_map = {
        "Jaguar Land Rover Edmonton": ["LAND", "JAGU"],
        "Go Honda": ["HOND"],
        "Toyota on the Trail": ["TOYO"],
        "Go Nissan South": ["NISS"],
        "Kentwood Ford": ["FORD"],
        "Norden Volkswagen": ["VW"],
        "Porsche Centre Edmonton": ["PORS"],
    }

    make_match_per_vin = (
        df.groupby("vin")[["make", dealer_col]]
        .apply(
            lambda g: g["make"].iloc[0] in dealer_make_map.get(str(g[dealer_col].iloc[0]), [])
        )
        .astype(int)
    )
    df["make_match"] = df["vin"].map(make_match_per_vin).astype(float)

    # ------------------------------------------------------------------
    # Step 5: Cost aggregation features
    # ------------------------------------------------------------------
    # Break cost down by payment pattern.
    df["cust_pay_cost"] = df["cost"] * ((df["customer_pay"] == 1) & (df["warranty_pay"] == 0))
    df["warr_pay_cost"] = df["cost"] * ((df["customer_pay"] == 0) & (df["warranty_pay"] == 1))
    df["both_pay_cost"] = df["cost"] * ((df["customer_pay"] == 1) & (df["warranty_pay"] == 1))

    # Aggregate spend across the VIN-owner sequence.
    df["cust_pay_sum"] = df.groupby("vin")["cust_pay_cost"].transform("sum")
    df["warr_pay_sum"] = df.groupby("vin")["warr_pay_cost"].transform("sum")
    df["both_pay_sum"] = df.groupby("vin")["both_pay_cost"].transform("sum")
    df["cost_sum"] = df.groupby("vin")["cost"].transform("sum")

    # Convert sums into per-appointment averages.
    df["cust_pay_mean"] = df["cust_pay_sum"] / df["appointment_count"]
    df["warr_pay_mean"] = df["warr_pay_sum"] / df["appointment_count"]
    df["both_pay_mean"] = df["both_pay_sum"] / df["appointment_count"]
    df["cost_mean"] = df["cost_sum"] / df["appointment_count"]

    # ------------------------------------------------------------------
    # Step 6: Distance behavior features
    # ------------------------------------------------------------------
    # Capture how far customers typically travel for service.
    df["median_distance"] = df.groupby("vin")["distance"].transform("median")
    df["mean_distance"] = df.groupby("vin")["distance"].transform("mean")

    # ------------------------------------------------------------------
    # Step 7: Loyalty feature
    # ------------------------------------------------------------------
    # This indicates whether the customer was ever loyal at any point
    # during the VIN-owner sequence.
    df["anytime_loyal"] = (
        df.groupby("vin")["loyalty_card"]
        .transform("max")
        .astype(float)
    )

    # ------------------------------------------------------------------
    # Step 8: Keep only one final row per VIN-owner sequence
    # ------------------------------------------------------------------
    # Sort so the latest service event comes first.
    df = df.sort_values(["vin", "service_date"], ascending=[True, False]).copy()

    # Keep one final row per sequence.
    df = df.groupby("vin").head(1).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Step 9: Remove row-level columns no longer needed for clustering
    # ------------------------------------------------------------------
    drop_cols = [
        "service_date",
        "sale_date",
        "customer_pay",
        "warranty_pay",
        "loyalty_card",
        "cost",
        "appointment",
        "distance",
        "model",
        "year",
        "mileage",
        "cust_pay_cost",
        "warr_pay_cost",
        "both_pay_cost",
    ]
    existing_drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=existing_drop_cols)

    # Ensure the final feature set matches project expectations from config.
    missing_engineered = [c for c in feature_cols if c not in df.columns]
    if missing_engineered:
        raise KeyError(f"Missing engineered clustering features: {missing_engineered}")

    # Keep only the identifiers and required final feature columns.
    ordered_cols = list(dict.fromkeys(id_cols + [dealer_col] + feature_cols))
    final_df = df[ordered_cols].copy()

    return final_df


def parse_args():
    """
    Parse command-line arguments for feature engineering.

    Why this exists
    ---------------
    This allows the script to be run flexibly across environments.
    Teammates can:
    - use the default config
    - override file locations
    - rerun the feature build step without modifying code

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(description="Build features for clustering.")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config")
    parser.add_argument("--input", default=None, help="Override processed data path")
    parser.add_argument("--output", default=None, help="Override features output path")
    return parser.parse_args()


def main():
    """
    Run the feature engineering workflow from the command line.

    Workflow
    --------
    1. Read CLI arguments
    2. Load project configuration
    3. Read the processed dataset
    4. Build clustering features
    5. Save the feature table to disk

    Why this structure is useful
    ----------------------------
    Keeping the execution logic inside `main()` makes the script easier to:
    - run as a standalone stage
    - reuse in a pipeline
    - import without side effects
    """
    args = parse_args()
    cfg = load_config(args.config)

    in_path = args.input or cfg["paths"]["processed_data"]
    out_path = args.output or cfg["paths"]["features_data"]
    feature_cols = cfg["features"]["clustering"]
    id_cols = cfg["features"]["id_cols"]
    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")

    print(f"Loading processed data from {in_path} ...")
    df = pd.read_csv(in_path)

    print("Building features ...")
    features_df = build_features(
        df=df,
        feature_cols=feature_cols,
        id_cols=id_cols,
        dealer_col=dealer_col,
    )

    print(f"Saving features to {out_path} ...")
    features_df.to_csv(out_path, index=False)

    print(f"Done. {len(features_df)} rows written.")


if __name__ == "__main__":
    main()