"""
train.py — Load processed data, split, train a pipeline, save it, and log to MLflow.
"""

import pandas as pd
import os 

# Preprocessing & clustering
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.cluster import KMeans
# from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

import argparse
import pickle
import mlflow
import mlflow.sklearn

from utils.config import load_config

# Changes the dealer names to lower case and no spaces -> helpful when saving the pkl files 
def safe_name(s: str) -> str:
    return str(s).strip().replace(" ", "_").lower()


def build_pipeline(k: int, random_state: int, quantile_n: int = 1000):
    """Construct clustering pipeline using QuantileTransformer + KMeans."""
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

    return Pipeline([
        ("scaler", scaler),
        ("kmeans", model),
    ])

# function for CLI arguments; allows us to specify config file path, data path, models output dir, predictions output dir, number of clusters, and dealer name when running the script from the command line
def parse_args():
    # Create argument parser for command-line options
    parser = argparse.ArgumentParser(description="Train per-dealer clustering pipelines.")
    # defauly config file path; if you run --config with a different path, it will override this default path
    parser.add_argument("--config", default="config/default.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--data", default=None, help="Override features data path")
    parser.add_argument("--models-dir", default=None, help="Override models output dir")
    parser.add_argument("--preds-dir", default=None, help="Override predictions output dir")
    # --k means the number of clusters; if you run --k with a different number, it will override the number of clusters specified in the config file
    parser.add_argument("--k", type=int, default=None, help="Override number of clusters")
    # can choose to train only one dealer by specifying the dealer name; if you run --dealer with a different name, it will override the dealer name specified in the config file
    parser.add_argument("--dealer", default=None, help="Train only one dealer (exact match)")
    return parser.parse_args()


def compute_metrics(X_scaled, labels):
    """Compute common clustering metrics safely."""
    metrics = {}
    uniq = pd.Series(labels).nunique()
    n_samples = len(labels)

    # If clustering is invalid for these metrics, return NaN instead of crashing
    if uniq < 2 or uniq >= n_samples:
        metrics["silhouette"] = float("nan")
        metrics["calinski_harabasz"] = float("nan")
        metrics["davies_bouldin"] = float("nan")
        return metrics

    metrics["silhouette"] = float(silhouette_score(X_scaled, labels))
    metrics["calinski_harabasz"] = float(calinski_harabasz_score(X_scaled, labels))
    metrics["davies_bouldin"] = float(davies_bouldin_score(X_scaled, labels))

    return metrics

def main():
    # read the command line arguments and config file
    args = parse_args()
    cfg = load_config(args.config)

    # gets features_data csv path
    data_path = args.data or cfg["paths"]["features_data"]
    # pick where to save models and predictions 
    models_dir = args.models_dir or cfg["paths"].get("models_dir", "models")
    preds_dir = args.preds_dir or cfg["paths"].get("predictions_dir", "outputs/predictions")

    # decides which column is dealer name 
    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    # id and features from yaml file 
    id_cols = cfg["features"]["id_cols"]    
    # numeric features to cluster on in yaml file 
    feature_cols = cfg["features"]["clustering"]

    # load hyperparameters from config file, allowing for command line overrides (e.g., --k to override number of clusters)
    k = int(args.k or cfg["training"]["k"])
    random_state = int(cfg["training"]["random_state"])
    quantile_n = int(cfg["training"].get("quantile_n", 1000))
 
    # Create output dirs
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)

    # ML FLOW
    # set up mlflow tracking and experiment name 
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    print(f"Loading features data from {data_path} ...")
    df = pd.read_csv(data_path)

    # Check that dealer column exists
    if dealer_col not in df.columns:
        raise KeyError(f"Dealer column '{dealer_col}' not found in {data_path}")

    # Optionally train only one dealer is specified in CLI args
    if args.dealer is not None:
        df = df[df[dealer_col].astype(str) == str(args.dealer)]
        if df.empty:
            raise ValueError(f"No rows found for dealer='{args.dealer}'")

    # define dealers 
    dealers = sorted(df[dealer_col].astype(str).unique().tolist())
    print(f"Dealers to train: {dealers}")

    # run training and prediction inside an MLflow run to log parameters, metrics, and artifacts
    with mlflow.start_run(run_name=f"all_dealers_k={k}"):
        # Log global parameters 
        mlflow.log_param("k", k)
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("dealer_col", dealer_col)
        mlflow.log_param("n_feature_cols", len(feature_cols))
        mlflow.log_param("feature_cols", ",".join(feature_cols))

        all_preds = []
        all_metrics = []

        # loop over dealers build a pipeline for each one 
        for dealer in dealers:
            ddf = df[df[dealer_col].astype(str) == dealer].copy()
            if ddf.empty:
                continue

            # obtain safe name to name dealer files 
            d_safe = safe_name(dealer)
            print(f"\nTraining dealer '{dealer}' (rows={len(ddf)}) ...")

            # Build X for this dealer
            X = ddf[feature_cols].astype(float)

            # Build pipeline 
            pipeline = build_pipeline(
                k=k,
                random_state=random_state,
                quantile_n=quantile_n,
            )

            # Cap QuantileTransformer n_quantiles to <= n_samples for this dealer
            n_samples = len(X)
            pipeline.named_steps["scaler"].n_quantiles = min(
                pipeline.named_steps["scaler"].n_quantiles,
                max(10, n_samples)
            )

            # Train + predict clusters
            labels = pipeline.fit_predict(X.values)

            # Metrics need scaled X
            X_scaled = pipeline.named_steps["scaler"].transform(X.values)
            metrics = compute_metrics(X_scaled, labels)
            all_metrics.append(metrics)

            # Log dealer-specific metrics & params (child run in mlflow - ie. per dealer params)
            with mlflow.start_run(run_name=f"dealer={dealer}", nested=True):
                mlflow.log_param("dealer", dealer)
                mlflow.log_param("dealer_rows", int(len(ddf)))
                mlflow.log_param("k", k)

                for mk, mv in metrics.items():
                    mlflow.log_metric(mk, mv)

                # Predictions artifact
                preds = ddf[id_cols].copy()
                preds["dealer"] = dealer
                preds["cluster"] = labels

                # save predictions to csv using safe dealer name 
                pred_path = os.path.join(preds_dir, f"predictions_{d_safe}_k{k}.csv")
                preds.to_csv(pred_path, index=False)
                # log predictions artificat 
                mlflow.log_artifact(pred_path, artifact_path="predictions")

                # Log model artifact to MLflow (like professor)
                mlflow.sklearn.log_model(pipeline, "model")

                # Save locally 
                model_path = os.path.join(models_dir, f"pipeline_{d_safe}_k{k}.pkl")
                with open(model_path, "wb") as f:
                    pickle.dump(pipeline, f)

                print(f"Saved pipeline to {model_path}")
                print(f"Logged MLflow run for dealer '{dealer}'")

                all_preds.append(preds)

        # Log average metrics to parent run so the main MLflow table shows scores too
        if all_metrics:
            avg_silhouette = pd.Series([m["silhouette"] for m in all_metrics]).mean()
            avg_calinski = pd.Series([m["calinski_harabasz"] for m in all_metrics]).mean()
            avg_davies = pd.Series([m["davies_bouldin"] for m in all_metrics]).mean()

            mlflow.log_metric("silhouette", float(avg_silhouette))
            mlflow.log_metric("calinski_harabasz", float(avg_calinski))
            mlflow.log_metric("davies_bouldin", float(avg_davies))

        # Save combined predictions 
        if all_preds:
            combined = pd.concat(all_preds, ignore_index=True)
            combined_path = os.path.join(preds_dir, f"predictions_all_dealers_k{k}.csv")
            combined.to_csv(combined_path, index=False)
            mlflow.log_artifact(combined_path, artifact_path="predictions")

        print(f"\nMLflow runs logged to {cfg['mlflow']['tracking_uri']}")
        print("Done.")


if __name__ == "__main__":
    main()