"""
train.py
--------

Train dealer-specific clustering pipelines, save them locally, and log results to MLflow.

Purpose
-------
This script reads the engineered feature dataset, splits the data by dealer,
trains one clustering pipeline per dealer, saves each trained pipeline as a
`.pkl` file, and logs metrics and artifacts to MLflow.

Why this matters
----------------
In this project, each dealer can have different customer behavior patterns.
Training one clustering model per dealer helps keep the segmentation more
relevant to each dealership.

Main tasks performed
--------------------
1. Load the engineered feature dataset
2. Read training settings from `config/default.yaml`
3. Train one KMeans pipeline per dealer
4. Compute clustering metrics
5. Save predictions and trained pipelines
6. Log runs, metrics, and artifacts to MLflow


What changed from origin main
-----------------------------

What changed
1. X.values was removed

Before:

labels = pipeline.fit_predict(X.values)
X_scaled = pipeline.named_steps["scaler"].transform(X.values)

Now:

labels = pipeline.fit_predict(X)
X_scaled = pipeline.named_steps["scaler"].transform(X)

Why:

X.values removes the column names

Our API predicts using a DataFrame with feature names

training with a DataFrame keeps the feature names consistent

this should remove the sklearn warning about:

X has feature names, but QuantileTransformer was fitted without feature names

"""

import os
import argparse
import pickle

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

try:
    from src.utils.config import load_config
except ModuleNotFoundError:
    from utils.config import load_config


# -------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------

def safe_name(text: str) -> str:
    """
    Convert a dealer name into a file-safe string.

    Example:
        "Toyota on the Trail" -> "toyota_on_the_trail"

    This is useful when saving model and prediction files.
    """
    return str(text).strip().replace(" ", "_").lower()


def build_pipeline(k: int, random_state: int, quantile_n: int = 1000) -> Pipeline:
    """
    Build a clustering pipeline using:
    1. QuantileTransformer for scaling
    2. KMeans for clustering

    Parameters
    ----------
    k : int
        Number of clusters
    random_state : int
        Random seed for reproducibility
    quantile_n : int
        Number of quantiles used by QuantileTransformer

    Returns
    -------
    Pipeline
        A scikit-learn pipeline with a scaler and KMeans model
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


def parse_args():
    """
    Parse command-line arguments.

    This allows the script to be run with custom paths and settings
    without changing the code directly.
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


def compute_metrics(X_scaled, labels) -> dict:
    """
    Compute common clustering metrics safely.

    Metrics used
    ------------
    - Silhouette Score
    - Calinski-Harabasz Score
    - Davies-Bouldin Score

    Why 'safely'?
    -------------
    Some clustering results are not valid for these metrics,
    for example if:
    - only one cluster is found
    - every point becomes its own cluster

    In such cases, return NaN instead of crashing the script.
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


# -------------------------------------------------------------------
# Main training workflow
# -------------------------------------------------------------------

def main():
    """
    Main training function.

    Workflow
    --------
    1. Read command-line arguments
    2. Load config file
    3. Read the engineered features dataset
    4. Split data by dealer
    5. Train one clustering pipeline per dealer
    6. Save predictions and model files
    7. Log results to MLflow
    """
    args = parse_args()
    cfg = load_config(args.config)

    # ---------------------------------------------------------------
    # Config values and paths
    # ---------------------------------------------------------------

    data_path = args.data or cfg["paths"]["features_data"]
    models_dir = args.models_dir or cfg["paths"].get("models_dir", "models")
    preds_dir = args.preds_dir or cfg["paths"].get("predictions_dir", "outputs/predictions")

    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    id_cols = cfg["features"]["id_cols"]
    feature_cols = cfg["features"]["clustering"]

    k = int(args.k or cfg["training"]["k"])
    random_state = int(cfg["training"]["random_state"])
    quantile_n = int(cfg["training"].get("quantile_n", 1000))

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)

    # ---------------------------------------------------------------
    # MLflow setup
    # ---------------------------------------------------------------

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    # ---------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------

    print(f"Loading features data from {data_path} ...")
    df = pd.read_csv(data_path)

    if dealer_col not in df.columns:
        raise KeyError(f"Dealer column '{dealer_col}' not found in {data_path}")

    if args.dealer is not None:
        df = df[df[dealer_col].astype(str) == str(args.dealer)]
        if df.empty:
            raise ValueError(f"No rows found for dealer='{args.dealer}'")

    dealers = sorted(df[dealer_col].astype(str).unique().tolist())
    print(f"Dealers to train: {dealers}")

    # ---------------------------------------------------------------
    # Parent MLflow run
    # ---------------------------------------------------------------

    with mlflow.start_run(run_name=f"all_dealers_k={k}"):
        mlflow.log_param("k", k)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("dealer_col", dealer_col)
        mlflow.log_param("n_feature_cols", len(feature_cols))
        mlflow.log_param("feature_cols", ",".join(feature_cols))

        all_preds = []
        all_metrics = []

        # -----------------------------------------------------------
        # Train one model per dealer
        # -----------------------------------------------------------

        for dealer in dealers:
            ddf = df[df[dealer_col].astype(str) == dealer].copy()
            if ddf.empty:
                continue

            d_safe = safe_name(dealer)
            print(f"\nTraining dealer '{dealer}' (rows={len(ddf)}) ...")

            # Build X as a DataFrame, not X.values
            # This keeps feature names attached to the data, which helps
            # avoid sklearn warnings later when predicting with DataFrames.
            X = ddf[feature_cols].copy().astype(float)

            pipeline = build_pipeline(
                k=k,
                random_state=random_state,
                quantile_n=quantile_n,
            )

            # QuantileTransformer requires n_quantiles <= number of samples.
            # We cap it here to avoid warnings or errors for smaller dealers.
            n_samples = len(X)
            pipeline.named_steps["scaler"].n_quantiles = min(
                pipeline.named_steps["scaler"].n_quantiles,
                max(10, n_samples),
            )

            # Train pipeline and predict cluster labels.
            # Important: use X, not X.values.
            labels = pipeline.fit_predict(X)

            # Transform the same DataFrame for metric calculation.
            X_scaled = pipeline.named_steps["scaler"].transform(X)
            metrics = compute_metrics(X_scaled, labels)
            all_metrics.append(metrics)

            # -------------------------------------------------------
            # Nested MLflow run for this dealer
            # -------------------------------------------------------

            with mlflow.start_run(run_name=f"dealer={dealer}", nested=True):
                mlflow.log_param("dealer", dealer)
                mlflow.log_param("dealer_rows", int(len(ddf)))
                mlflow.log_param("k", k)

                for metric_name, metric_value in metrics.items():
                    mlflow.log_metric(metric_name, metric_value)

                # Save cluster predictions for this dealer
                preds = ddf[id_cols].copy()
                preds["dealer"] = dealer
                preds["cluster"] = labels

                pred_path = os.path.join(preds_dir, f"predictions_{d_safe}_k{k}.csv")
                preds.to_csv(pred_path, index=False)
                mlflow.log_artifact(pred_path, artifact_path="predictions")

                # Log model to MLflow
                mlflow.sklearn.log_model(pipeline, name="model")

                # Save model locally as a pickle file
                model_path = os.path.join(models_dir, f"pipeline_{d_safe}_k{k}.pkl")
                with open(model_path, "wb") as f:
                    pickle.dump(pipeline, f)

                print(f"Saved pipeline to {model_path}")
                print(f"Logged MLflow run for dealer '{dealer}'")

                all_preds.append(preds)

        # -----------------------------------------------------------
        # Parent-run summary outputs
        # -----------------------------------------------------------

        if all_metrics:
            avg_silhouette = pd.Series([m["silhouette"] for m in all_metrics]).mean()
            avg_calinski = pd.Series([m["calinski_harabasz"] for m in all_metrics]).mean()
            avg_davies = pd.Series([m["davies_bouldin"] for m in all_metrics]).mean()

            mlflow.log_metric("silhouette", float(avg_silhouette))
            mlflow.log_metric("calinski_harabasz", float(avg_calinski))
            mlflow.log_metric("davies_bouldin", float(avg_davies))

        if all_preds:
            combined = pd.concat(all_preds, ignore_index=True)
            combined_path = os.path.join(preds_dir, f"predictions_all_dealers_k{k}.csv")
            combined.to_csv(combined_path, index=False)
            mlflow.log_artifact(combined_path, artifact_path="predictions")

        print(f"\nMLflow runs logged to {cfg['mlflow']['tracking_uri']}")
        print("Done.")


if __name__ == "__main__":
    main()