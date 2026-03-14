### we need to tune model with diffrent settings of hyperparameters and log the results to mlflow##


"""
tune.py — Try multiple k values for clustering and log results to MLflow.
"""

import os
import argparse
import pandas as pd
import mlflow

from utils.config import load_config
from train import build_pipeline, compute_metrics  # reuse your functions


def parse_args():
    parser = argparse.ArgumentParser(description="Tune clustering hyperparameters (k).")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config")
    parser.add_argument("--data", default=None, help="Override features data path")
    parser.add_argument("--k-list", default="2,3,4,5,6", help="Comma-separated k values, e.g. 2,3,4,5")
    parser.add_argument("--dealer", default=None, help="Tune using only one dealer (optional)")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    data_path = args.data or cfg["paths"]["features_data"]
    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    feature_cols = cfg["features"]["clustering"]

    random_state = int(cfg["training"]["random_state"])
    quantile_n = int(cfg["training"].get("quantile_n", 1000))

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]

    # MLflow setup
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    print(f"Loading features data from {data_path} ...")
    df = pd.read_csv(data_path)

    if args.dealer is not None:
        df = df[df[dealer_col].astype(str) == str(args.dealer)]
        if df.empty:
            raise ValueError(f"No rows found for dealer='{args.dealer}'")

    dealers = sorted(df[dealer_col].astype(str).unique().tolist())
    print(f"Dealers used for tuning: {dealers}")

    results = []

    for k in k_list:
        print(f"\n=== Tuning k={k} ===")

        with mlflow.start_run(run_name=f"tune_k={k}"):
            mlflow.log_param("k", k)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("quantile_n", quantile_n)
            mlflow.log_param("n_feature_cols", len(feature_cols))

            all_metrics = []

            for dealer in dealers:
                ddf = df[df[dealer_col].astype(str) == dealer].copy()
                if ddf.empty:
                    continue

                X = ddf[feature_cols].astype(float)

                pipeline = build_pipeline(k=k, random_state=random_state, quantile_n=quantile_n)

                # cap n_quantiles
                n_samples = len(X)
                pipeline.named_steps["scaler"].n_quantiles = min(
                    pipeline.named_steps["scaler"].n_quantiles,
                    max(10, n_samples)
                )

                labels = pipeline.fit_predict(X.values)
                X_scaled = pipeline.named_steps["scaler"].transform(X.values)
                metrics = compute_metrics(X_scaled, labels)

                all_metrics.append(metrics)

            # average across dealers (parent run metrics)
            avg_sil = pd.Series([m["silhouette"] for m in all_metrics]).mean()
            avg_cal = pd.Series([m["calinski_harabasz"] for m in all_metrics]).mean()
            avg_dav = pd.Series([m["davies_bouldin"] for m in all_metrics]).mean()

            mlflow.log_metric("silhouette", float(avg_sil))
            mlflow.log_metric("calinski_harabasz", float(avg_cal))
            mlflow.log_metric("davies_bouldin", float(avg_dav))

            results.append({
                "k": k,
                "silhouette": float(avg_sil),
                "calinski_harabasz": float(avg_cal),
                "davies_bouldin": float(avg_dav),
                "dealers_used": len(dealers),
            })

    # Save results table
    out_dir = cfg["paths"].get("tuning_dir", "outputs/tuning")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "tuning_results.csv")
    pd.DataFrame(results).sort_values("silhouette", ascending=False).to_csv(out_path, index=False)

    # log artifact once (outside runs is okay, but easiest is just print path)
    print(f"\nSaved tuning results to: {out_path}")
    print("Tip: sort by silhouette (higher is better), and check davies_bouldin (lower is better).")


if __name__ == "__main__":
    main() 