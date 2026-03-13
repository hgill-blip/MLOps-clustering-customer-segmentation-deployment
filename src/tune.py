"""
tune.py
-------

Tune clustering hyperparameters and save ranked tuning results.

Purpose
-------
This script evaluates multiple clustering settings, compares their
performance, and writes a ranked results table that can later be used
by `promote_models.py` to create deployment versions such as:

- v1
- v2
- v3

Why this exists
---------------
Tuning and deployment are related, but they are not the same step.

- `tune.py` explores candidate model settings
- `promote_models.py` chooses one candidate and promotes it into a
  deployment-ready version folder

Keeping these steps separate makes the project easier to understand,
test, and extend.

What changed from the previous version
--------------------------------------
Compared with the previous version of `tune.py`, this module now:


- keeps `X` as a pandas DataFrame instead of using `X.values`
   so feature names are preserved
- saves tuning results in a ranked table
- focuses only on tuning and ranking candidate `k` values
- no longer creates deployment folders such as `models/v1/` or `models/v2/`
- no longer trains and saves promoted version models
- no longer writes `deployment_versions.csv`
- keeps `X` as a pandas DataFrame instead of using `X.values`,
   so feature names are preserved and sklearn warnings are avoided
- saves a clean ranked `tuning_results.csv` for later use by
   `promote_models.py`
"""

import os
import argparse
import pandas as pd
import mlflow

try:
    from src.utils.config import load_config
except ModuleNotFoundError:
    from utils.config import load_config

try:
    from src.train import build_pipeline, compute_metrics
except ModuleNotFoundError:
    from train import build_pipeline, compute_metrics


def parse_args():
    """
    Parse command-line arguments for tuning.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments
    """
    parser = argparse.ArgumentParser(
        description="Tune clustering hyperparameters and save ranked results."
    )

    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Override features data path",
    )
    parser.add_argument(
        "--k-list",
        default=None,
        help="Comma-separated k values to evaluate, e.g. 4,5 or 3,4,5,6",
    )
    parser.add_argument(
        "--dealer",
        default=None,
        help="Tune using only one dealer (optional)",
    )

    return parser.parse_args()


def main():
    """
    Main tuning workflow.

    Steps
    -----
    1. Load engineered features data
    2. Try each k in the candidate list
    3. Train temporary dealer-specific pipelines for evaluation
    4. Compute average clustering metrics across dealers
    5. Save a ranked tuning results table
    """
    args = parse_args()
    cfg = load_config(args.config)

    # ---------------------------------------------------------------
    # Config values and paths
    # ---------------------------------------------------------------

    data_path = args.data or cfg["paths"]["features_data"]
    tuning_dir = cfg["paths"].get("tuning_dir", "outputs/tuning")

    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    feature_cols = cfg["features"]["clustering"]

    random_state = int(cfg["training"]["random_state"])
    quantile_n = int(cfg["training"].get("quantile_n", 1000))

    raw_k_list = args.k_list or cfg["tuning"]["candidate_k_list"]
    k_list = [int(x.strip()) for x in raw_k_list.split(",") if x.strip()]

    os.makedirs(tuning_dir, exist_ok=True)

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
    print(f"Dealers used for tuning: {dealers}")

    # ---------------------------------------------------------------
    # Evaluate candidate k values
    # ---------------------------------------------------------------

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

                # Keep X as a DataFrame so feature names are preserved.
                X = ddf[feature_cols].copy().astype(float)

                pipeline = build_pipeline(
                    k=k,
                    random_state=random_state,
                    quantile_n=quantile_n,
                )

                # QuantileTransformer requires n_quantiles <= n_samples.
                n_samples = len(X)
                pipeline.named_steps["scaler"].n_quantiles = min(
                    pipeline.named_steps["scaler"].n_quantiles,
                    max(10, n_samples),
                )

                # Fit and predict using the DataFrame directly.
                labels = pipeline.fit_predict(X)

                # Transform the same DataFrame for metric calculation.
                X_scaled = pipeline.named_steps["scaler"].transform(X)

                metrics = compute_metrics(X_scaled, labels)
                all_metrics.append(metrics)

            avg_sil = pd.Series([m["silhouette"] for m in all_metrics]).mean()
            avg_cal = pd.Series([m["calinski_harabasz"] for m in all_metrics]).mean()
            avg_dav = pd.Series([m["davies_bouldin"] for m in all_metrics]).mean()

            mlflow.log_metric("silhouette", float(avg_sil))
            mlflow.log_metric("calinski_harabasz", float(avg_cal))
            mlflow.log_metric("davies_bouldin", float(avg_dav))

            results.append(
                {
                    "k": k,
                    "silhouette": float(avg_sil),
                    "calinski_harabasz": float(avg_cal),
                    "davies_bouldin": float(avg_dav),
                    "dealers_used": len(dealers),
                }
            )

    # ---------------------------------------------------------------
    # Save ranked tuning results
    # ---------------------------------------------------------------

    if not results:
        raise ValueError("No tuning results were generated.")

    results_df = pd.DataFrame(results).sort_values(
        by=["silhouette", "davies_bouldin"],
        ascending=[False, True],
    )

    tuning_results_path = os.path.join(tuning_dir, "tuning_results.csv")
    results_df.to_csv(tuning_results_path, index=False)

    print(f"\nSaved tuning results to: {tuning_results_path}")
    print("Done.")
    print("Next step: use promote_models.py to promote a selected k into v1, v2, or v3.")


if __name__ == "__main__":
    main()