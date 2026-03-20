"""
tune.py
-------

Purpose
-------
Evaluate multiple clustering configurations and rank candidate values of `k`
before promotion into deployment versions.

What this module does
---------------------
This module reads the engineered feature table, tests a list of candidate
cluster counts, and measures how each candidate performs across the available
dealers.

For each candidate `k`, it:
- builds temporary dealer-specific clustering pipelines
- trains them on the engineered feature data
- computes clustering quality metrics
- averages those metrics across dealers
- saves a ranked tuning results table for later decision-making

The output of this module is not a deployed model.
Its main artifact is a comparison table, usually saved as:
    outputs/tuning/tuning_results.csv

Why this module exists
----------------------
Training a clustering model requires choosing how many clusters to create.
That choice is represented by `k`.

If `k` is too small:
- important customer behavior groups may be merged together

If `k` is too large:
- clusters may become noisy, unstable, or hard to explain

Rather than guessing, this module provides a structured tuning step so the
team can compare several candidate values and choose from evidence instead
of intuition alone.

How this module fits into the pipeline
--------------------------------------
The project workflow is organized into stages:

1. preprocess.py
   Clean the raw source data

2. feature_engineering.py
   Build the clustering feature table

3. train.py
   Train dealer-specific clustering pipelines

4. tune.py
   Compare candidate `k` values across dealers

5. promote_models.py
   Select one tuning result and turn it into a deployment version

6. app.py
   Serve promoted models through the API

Design choices
--------------
This module intentionally focuses on model selection support.

It does not:
- save deployment version folders
- expose predictions through the API
- permanently register a chosen model version

That separation makes it easier for the team to:
- compare alternatives
- document why a value of `k` was chosen
- rerun tuning without changing deployment state
"""

from __future__ import annotations

import argparse
import os

import mlflow
import pandas as pd

try:
    from src.utils.config import load_config
except ModuleNotFoundError:
    from utils.config import load_config

try:
    from src.train import build_pipeline, compute_metrics, prepare_feature_matrix
except ModuleNotFoundError:
    from train import build_pipeline, compute_metrics, prepare_feature_matrix


def parse_args():
    """
    Parse command-line arguments for the tuning workflow.

    Why this exists
    ---------------
    Tuning is often rerun under slightly different conditions, so the team
    may want to:
    - point to a different engineered feature file
    - test a custom list of candidate `k` values
    - tune only one dealer for debugging or exploration

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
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
        help="Comma-separated k values or YAML-provided list",
    )
    parser.add_argument(
        "--dealer",
        default=None,
        help="Tune using only one dealer (optional)",
    )
    return parser.parse_args()


def parse_k_values(raw_k_list) -> list[int]:
    """
    Normalize the candidate `k` values into a list of integers.

    What this function handles
    --------------------------
    The project config or CLI may supply candidate values in different forms:
    - a Python/YAML list like [3, 4, 5]
    - a comma-separated string like "3,4,5"

    This helper converts either form into a consistent list of integers.

    Why this matters
    ----------------
    Keeping input parsing separate from the tuning logic makes the workflow
    easier to read and less error-prone.

    Parameters
    ----------
    raw_k_list : list or str
        Candidate cluster counts supplied by config or CLI.

    Returns
    -------
    list[int]
        Normalized list of candidate k values.

    Raises
    ------
    TypeError
        If the value is neither a list nor a comma-separated string.
    """
    if isinstance(raw_k_list, list):
        return [int(x) for x in raw_k_list]

    if isinstance(raw_k_list, str):
        return [int(x.strip()) for x in raw_k_list.split(",") if x.strip()]

    raise TypeError("candidate_k_list must be a list or comma-separated string")


def main():
    """
    Run the full tuning workflow.

    Workflow
    --------
    1. Read command-line arguments
    2. Load project configuration
    3. Read the engineered feature dataset
    4. Determine which candidate k values to evaluate
    5. Loop through each candidate k
    6. Train temporary dealer-specific pipelines
    7. Compute clustering metrics for each dealer
    8. Average metrics across dealers
    9. Save a ranked tuning results table

    Why this structure is useful
    ----------------------------
    This keeps tuning separate from deployment.
    The team can compare many candidates first, then later choose one
    intentionally in `promote_models.py`.
    """
    args = parse_args()
    cfg = load_config(args.config)

    # ------------------------------------------------------------------
    # Resolve paths and config values
    # ------------------------------------------------------------------
    data_path = args.data or cfg["paths"]["features_data"]
    tuning_dir = cfg["paths"].get("tuning_dir", "outputs/tuning")

    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    feature_cols = cfg["features"]["clustering"]

    random_state = int(cfg["training"]["random_state"])
    quantile_n = int(cfg["training"].get("quantile_n", 1000))

    raw_k_list = args.k_list or cfg["tuning"]["candidate_k_list"]
    k_list = parse_k_values(raw_k_list)

    os.makedirs(tuning_dir, exist_ok=True)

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

    # Optional debug mode: tune using only one dealer.
    if args.dealer is not None:
        df = df[df[dealer_col].astype(str) == str(args.dealer)]
        if df.empty:
            raise ValueError(f"No rows found for dealer='{args.dealer}'")

    dealers = sorted(df[dealer_col].astype(str).unique().tolist())
    print(f"Dealers used for tuning: {dealers}")

    # ------------------------------------------------------------------
    # Evaluate candidate k values
    # ------------------------------------------------------------------
    results = []

    for k in k_list:
        print(f"\n=== Tuning k={k} ===")

        with mlflow.start_run(run_name=f"tune_k={k}"):
            mlflow.log_param("k", k)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("quantile_n", quantile_n)
            mlflow.log_param("n_feature_cols", len(feature_cols))

            all_metrics = []
            dealers_used = 0
            skipped_dealers = []

            # ----------------------------------------------------------
            # Evaluate this candidate k across all dealers
            # ----------------------------------------------------------
            for dealer in dealers:
                ddf = df[df[dealer_col].astype(str) == dealer].copy()
                if ddf.empty:
                    continue

                # Reuse the same feature-cleaning logic from train.py
                # so tuning and training stay aligned.
                X, _ = prepare_feature_matrix(ddf, feature_cols)

                # Skip dealers that do not have enough valid rows for this k.
                if len(X) < max(2, k):
                    skipped_dealers.append(dealer)
                    continue

                pipeline = build_pipeline(
                    k=k,
                    random_state=random_state,
                    quantile_n=quantile_n,
                )

                # QuantileTransformer must not request more quantiles
                # than there are rows in the training sample.
                pipeline.named_steps["scaler"].n_quantiles = max(
                    2,
                    min(quantile_n, len(X)),
                )

                # Fit a temporary model for evaluation.
                labels = pipeline.fit_predict(X)

                # Transform the same inputs to compute clustering metrics.
                X_scaled = pipeline.named_steps["scaler"].transform(X)

                metrics = compute_metrics(X_scaled, labels)
                all_metrics.append(metrics)
                dealers_used += 1

            # ----------------------------------------------------------
            # Aggregate results for this candidate k
            # ----------------------------------------------------------
            avg_sil = (
                pd.Series([m["silhouette"] for m in all_metrics]).mean()
                if all_metrics else float("nan")
            )
            avg_cal = (
                pd.Series([m["calinski_harabasz"] for m in all_metrics]).mean()
                if all_metrics else float("nan")
            )
            avg_dav = (
                pd.Series([m["davies_bouldin"] for m in all_metrics]).mean()
                if all_metrics else float("nan")
            )

            mlflow.log_metric("silhouette", float(avg_sil))
            mlflow.log_metric("calinski_harabasz", float(avg_cal))
            mlflow.log_metric("davies_bouldin", float(avg_dav))
            mlflow.log_param("dealers_used", dealers_used)
            mlflow.log_param("skipped_dealers_count", len(skipped_dealers))

            # Save the summary row for this candidate.
            results.append(
                {
                    "k": k,
                    "silhouette": float(avg_sil),
                    "calinski_harabasz": float(avg_cal),
                    "davies_bouldin": float(avg_dav),
                    "dealers_used": dealers_used,
                    "skipped_dealers_count": len(skipped_dealers),
                }
            )

    # ------------------------------------------------------------------
    # Save ranked tuning results
    # ------------------------------------------------------------------
    if not results:
        raise ValueError("No tuning results were generated.")

    results_df = pd.DataFrame(results).sort_values(
        by=["silhouette", "davies_bouldin", "calinski_harabasz"],
        ascending=[False, True, False],
    )

    tuning_results_path = os.path.join(tuning_dir, "tuning_results.csv")
    results_df.to_csv(tuning_results_path, index=False)

    print(f"\nSaved tuning results to: {tuning_results_path}")
    print("Done.")
    print("Next step: use promote_models.py to promote a selected k into a deployment version.")


if __name__ == "__main__":
    main() 