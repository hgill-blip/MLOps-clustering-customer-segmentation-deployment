"""
train.py
--------

Purpose
-------
Train dealer-specific clustering models from the engineered feature table,
save them locally, and log results to MLflow.

What this module does
---------------------
This module is the main model-training stage in the project.
It reads the output from `feature_engineering.py`, splits the dataset by dealer,
trains one clustering pipeline per dealer, evaluates each clustering result,
saves the trained pipelines as `.pkl` files, and writes prediction artifacts.

In addition, it logs metrics and artifacts to MLflow so the team can review:
- which dealer models were trained
- what cluster quality metrics were observed
- which model files and prediction outputs were created

Why this module exists
----------------------
Customer behavior can vary meaningfully from one dealership to another.
A single clustering model trained across all dealers may blur those differences.

This module addresses that by training one model per dealer, which helps keep:
- customer segmentation more locally relevant
- dealer-level analysis easier to explain
- deployment more modular, since each dealer gets its own trained pipeline

How this module fits into the pipeline
--------------------------------------
The project workflow is organized into stages:

1. preprocess.py
   Clean the raw source data

2. feature_engineering.py
   Build customer/VIN-owner clustering features

3. train.py
   Train one clustering pipeline per dealer

4. tune.py
   Compare candidate `k` values across dealers

5. promote_models.py
   Select and package deployment-ready model versions

6. app.py
   Serve promoted models through the API

Design choices
--------------
This module intentionally focuses on training and evaluation only.

It does not:
- choose deployment versions
- expose models through an API
- generate final promoted version folders

That separation keeps responsibilities clear and makes the project easier
to debug, test, and explain to teammates.
"""

from __future__ import annotations

import argparse
import os
import pickle

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

try:
    from src.utils.config import load_config
    from src.utils.monitoring import TrainingMonitor
except ModuleNotFoundError:
    from utils.config import load_config
    from utils.monitoring import TrainingMonitor

import time



def safe_name(text: str) -> str:
    """
    Convert a dealer name into a filesystem-safe string.

    Why this exists
    ---------------
    Dealer names often contain spaces and mixed capitalization, which is less
    convenient for filenames. This helper creates a consistent file-safe form.

    Example
    -------
    "Toyota on the Trail" -> "toyota_on_the_trail"

    Where this is used
    ------------------
    - model filenames
    - prediction filenames
    - deployment artifacts

    Parameters
    ----------
    text : str
        Dealer name or similar label.

    Returns
    -------
    str
        Lowercase, underscore-separated version of the input text.
    """
    return str(text).strip().replace(" ", "_").lower()


def build_pipeline(k: int, random_state: int, quantile_n: int = 1000) -> Pipeline:
    """
    Build the clustering pipeline used for dealer-specific training.

    What this pipeline contains
    ---------------------------
    1. QuantileTransformer
       Scales features into a more standardized distribution

    2. KMeans
       Assigns each record to one of `k` clusters

    Why this structure is used
    --------------------------
    The engineered feature set contains values on different numeric scales,
    such as:
    - frequencies
    - counts
    - average costs
    - summed costs
    - distances
    - car age

    KMeans is sensitive to feature scale, so we standardize the feature space
    before clustering. Using a pipeline keeps preprocessing and modeling
    together in one reusable object.

    Parameters
    ----------
    k : int
        Number of clusters to form.
    random_state : int
        Random seed for reproducibility.
    quantile_n : int, default=1000
        Initial number of quantiles for the QuantileTransformer.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Pipeline containing a scaler and KMeans model.
    """
    scaler = QuantileTransformer(
        n_quantiles=quantile_n,
        output_distribution="normal",
        random_state=random_state,
    )

    model = KMeans(
        n_clusters=k,
        n_init="auto",
        random_state=random_state,
    )

    return Pipeline(
        [
            ("scaler", scaler),
            ("kmeans", model),
        ]
    )


def prepare_feature_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare the numeric feature matrix used for clustering.

    What this function does
    -----------------------
    This helper:
    1. checks that the required feature columns exist
    2. coerces those columns to numeric values
    3. removes rows with missing feature values
    4. returns both the clean feature matrix and the matching filtered dataframe

    Why this matters
    ----------------
    Clustering algorithms require numeric input with no missing values.
    This function creates a clean training matrix while preserving row
    alignment with the original dataframe, which is useful when saving
    predictions and identifiers later.

    Parameters
    ----------
    df : pandas.DataFrame
        Dealer-specific slice of the feature table.
    feature_cols : list[str]
        Final clustering features expected by the model.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        X_valid:
            Numeric feature matrix with missing rows removed
        df_valid:
            Matching dataframe rows corresponding to X_valid

    Raises
    ------
    KeyError
        If required feature columns are missing.
    """
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    valid_mask = ~X.isna().any(axis=1)

    X_valid = X.loc[valid_mask].copy()
    df_valid = df.loc[valid_mask].copy()

    return X_valid, df_valid


def compute_metrics(X_scaled, labels) -> dict:
    """
    Compute clustering evaluation metrics safely.

    Metrics used
    ------------
    - Silhouette Score
    - Calinski-Harabasz Score
    - Davies-Bouldin Score

    Why this helper exists
    ----------------------
    Some clustering outcomes are not valid for these metrics.
    For example:
    - only one cluster is produced
    - every point effectively becomes its own cluster

    In those cases, this function returns NaN values instead of crashing
    the training script.

    Parameters
    ----------
    X_scaled : array-like
        Scaled feature matrix used for metric calculation.
    labels : array-like
        Cluster assignments returned by the model.

    Returns
    -------
    dict
        Dictionary containing clustering metrics.
    """
    metrics = {}
    uniq = pd.Series(labels).nunique()
    n_samples = len(labels)

    if uniq < 2 or uniq >= n_samples:
        metrics["silhouette"] = float("nan")
        metrics["calinski_harabasz"] = float("nan")
        metrics["davies_bouldin"] = float("nan")
        return metrics

    metrics["silhouette"] = float(silhouette_score(X_scaled, labels))
    metrics["calinski_harabasz"] = float(calinski_harabasz_score(X_scaled, labels))
    metrics["davies_bouldin"] = float(davies_bouldin_score(X_scaled, labels))
    return metrics


def parse_args():
    """
    Parse command-line arguments for the training script.

    Why this exists
    ---------------
    This script may be run by different teammates in different contexts.
    Command-line arguments allow the team to:
    - swap in different config files
    - override data or output locations
    - train a single dealer for debugging
    - temporarily override `k` for testing

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train dealer-specific clustering pipelines."
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Override engineered features data path",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Override models output directory",
    )
    parser.add_argument(
        "--preds-dir",
        default=None,
        help="Override predictions output directory",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Override number of clusters",
    )
    parser.add_argument(
        "--dealer",
        default=None,
        help="Train only one dealer (exact match)",
    )
    return parser.parse_args()


def main():
    """
    Run the full training workflow.

    Workflow
    --------
    1. Read command-line arguments
    2. Load the project configuration
    3. Read the engineered feature dataset
    4. Split the data by dealer
    5. Train one clustering pipeline per dealer
    6. Evaluate each dealer clustering result
    7. Save model files and prediction outputs
    8. Log parameters, metrics, and artifacts to MLflow

    Why this structure is useful
    ----------------------------
    Keeping the training workflow in `main()` makes the script easier to:
    - run from the command line
    - reuse in a larger pipeline
    - import into other modules without immediately executing training
    """
    args = parse_args()
    cfg = load_config(args.config)

    monitor = TrainingMonitor(port=8002)
    monitor.start()
    training_start = time.time()



    # ------------------------------------------------------------------
    # Resolve paths and config values
    # ------------------------------------------------------------------
    data_path = args.data or cfg["paths"]["features_data"]
    models_dir = args.models_dir or cfg["paths"].get("models_dir", "models")
    preds_dir = args.preds_dir or cfg["paths"].get(
        "predictions_dir",
        "outputs/predictions",
    )

    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    id_cols = cfg["features"]["id_cols"]
    feature_cols = cfg["features"]["clustering"]

    k = int(args.k or cfg["training"]["k"])
    random_state = int(cfg["training"]["random_state"])
    quantile_n = int(cfg["training"].get("quantile_n", 1000))
 
    # Create output dirs
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Configure MLflow tracking
    # ------------------------------------------------------------------
 

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    # ------------------------------------------------------------------
    # Load engineered feature data
    # ------------------------------------------------------------------
    print(f"Loading features data from {data_path} ...")
    df = pd.read_csv(data_path)

    if dealer_col not in df.columns:
        raise KeyError(f"Dealer column '{dealer_col}' not found in {data_path}")

    # Optional debug mode: train only one dealer if requested.
    if args.dealer is not None:
        df = df[df[dealer_col].astype(str) == str(args.dealer)]
        if df.empty:
            raise ValueError(f"No rows found for dealer='{args.dealer}'")

    dealers = sorted(df[dealer_col].astype(str).unique().tolist())
    print(f"Dealers to train: {dealers}")

    # ------------------------------------------------------------------
    # Parent MLflow run
    # ------------------------------------------------------------------
    # One parent run tracks the overall training job,
    # while each dealer gets a nested run.
    with mlflow.start_run(run_name=f"all_dealers_k={k}"):
        mlflow.log_param("k", k)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("dealer_col", dealer_col)
        mlflow.log_param("n_feature_cols", len(feature_cols))
        mlflow.log_param("feature_cols", ",".join(feature_cols))

        all_preds = []
        all_metrics = []
        skipped_dealers = []

        # ------------------------------------------------------------------
        # Train one clustering pipeline per dealer
        # ------------------------------------------------------------------
        for dealer in dealers:
            ddf = df[df[dealer_col].astype(str) == dealer].copy()
            if ddf.empty:
                continue

            # Prepare a clean numeric feature matrix for this dealer.
            X, ddf_valid = prepare_feature_matrix(ddf, feature_cols)

            # KMeans requires at least k rows, and clustering metrics need
            # at least a small valid sample to be meaningful.
            if len(X) < max(2, k):
                skipped_dealers.append(dealer)
                print(
                    f"Skipping dealer '{dealer}' because valid rows={len(X)} "
                    f"is less than required={max(2, k)}"
                )
                continue

            d_safe = safe_name(dealer)
            print(f"\nTraining dealer '{dealer}' (rows={len(ddf_valid)}) ...")

            pipeline = build_pipeline(
                k=k,
                random_state=random_state,
                quantile_n=quantile_n,
            )

            # QuantileTransformer requires n_quantiles <= number of samples.
            # This adjustment keeps the scaler valid for smaller dealer datasets.
            pipeline.named_steps["scaler"].n_quantiles = max(
                2,
                min(quantile_n, len(X)),
            )

            # Fit the pipeline and generate cluster assignments.
            labels = pipeline.fit_predict(X)

            # Transform the same inputs to compute clustering metrics.
            X_scaled = pipeline.named_steps["scaler"].transform(X)
            metrics = compute_metrics(X_scaled, labels)
            # Record one training step worth of monitoring metrics
            silhouette_val = metrics.get("silhouette")
            calinski_val = metrics.get("calinski_harabasz")
            davies_val = metrics.get("davies_bouldin")


            monitor.record_clustering_metrics(
            silhouette=0.0 if pd.isna(silhouette_val) else float(silhouette_val),
            calinski_harabasz=0.0 if pd.isna(calinski_val) else float(calinski_val),
            davies_bouldin=0.0 if pd.isna(davies_val) else float(davies_val),
            )
            
           
            all_metrics.append(metrics)

            # ------------------------------------------------------------------
            # Nested MLflow run for one dealer
            # ------------------------------------------------------------------
            with mlflow.start_run(run_name=f"dealer={dealer}", nested=True):
                mlflow.log_param("dealer", dealer)
                mlflow.log_param("dealer_rows", int(len(ddf_valid)))
                mlflow.log_param("k", k)

                for metric_name, metric_value in metrics.items():
                    mlflow.log_metric(metric_name, metric_value)

                # Save cluster predictions with identifiers so results can be traced back.
                preds = ddf_valid[id_cols].copy()
                if dealer_col not in preds.columns:
                    preds[dealer_col] = dealer
                preds["cluster"] = labels

                pred_path = os.path.join(preds_dir, f"predictions_{d_safe}_k{k}.csv")
                preds.to_csv(pred_path, index=False)
                mlflow.log_artifact(pred_path, artifact_path="predictions")

                # Log the trained pipeline to MLflow.
                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    artifact_path="model",
                )

                # Save the same pipeline locally for later use by promotion or analysis scripts.
                model_path = os.path.join(models_dir, f"pipeline_{d_safe}_k{k}.pkl")
                with open(model_path, "wb") as f:
                    pickle.dump(pipeline, f)

                print(f"Saved pipeline to {model_path}")
                print(f"Logged MLflow run for dealer '{dealer}'")

                all_preds.append(preds)

        # ------------------------------------------------------------------
        # Parent-run summary outputs
        # ------------------------------------------------------------------
        mlflow.log_param("skipped_dealers_count", len(skipped_dealers))
        if skipped_dealers:
            mlflow.log_param("skipped_dealers", ",".join(skipped_dealers))

        if not all_preds:
            raise ValueError(
                "No dealer models were trained successfully. "
                "Check dealer sample sizes and feature validity."
            )

        # Log overall average metrics across dealers.
        if all_metrics:
            avg_silhouette = pd.Series([m["silhouette"] for m in all_metrics]).mean()
            avg_calinski = pd.Series([m["calinski_harabasz"] for m in all_metrics]).mean()
            avg_davies = pd.Series([m["davies_bouldin"] for m in all_metrics]).mean()

            mlflow.log_metric("silhouette", float(avg_silhouette))
            mlflow.log_metric("calinski_harabasz", float(avg_calinski))
            mlflow.log_metric("davies_bouldin", float(avg_davies))

        # Save one combined predictions file across all trained dealers.
        combined = pd.concat(all_preds, ignore_index=True)
        combined_path = os.path.join(preds_dir, f"predictions_all_dealers_k{k}.csv")
        combined.to_csv(combined_path, index=False)
        mlflow.log_artifact(combined_path, artifact_path="predictions")
        monitor.training_duration.set(time.time() - training_start)
        print(f"\nMLflow runs logged to {cfg['mlflow']['tracking_uri']}")
        print("Done.")
        print("Waiting 30 seconds so Prometheus can scrape training metrics...")
        time.sleep(30)
        monitor.stop()


if __name__ == "__main__":
    main()