"""
promote_models.py
-----------------

Promote a selected clustering configuration into a deployment version folder.

Purpose
-------
This script creates deployment-ready model versions such as:

- models/v1/
- models/v2/
- models/v3/

It is designed to sit between tuning and serving:

1. `tune.py` compares candidate hyperparameters and saves tuning results
2. `promote_models.py` selects one chosen candidate and turns it into a
   versioned deployed model set
3. `app.py` serves those versioned models through the API

Why this exists
---------------
Tuning and deployment are related, but they are not the same task.

- `tune.py` explores many candidate settings
- `promote_models.py` intentionally selects one candidate for deployment

This keeps experimentation separate from deployment, which is cleaner
and easier to maintain over time.

What this script does
---------------------
For a chosen version label and clustering setting, this script:

1. loads the engineered features data
2. determines which `k` value to promote
3. trains one dealer-specific pipeline per dealer
4. saves the pipelines into `models/<version>/`
5. writes a registry entry to `models/registry.csv`

Typical usage
-------------
Promote the best tuning result into v2:
    python src/promote_models.py --version v2 --rank 1

Promote the second-best tuning result into v1:
    python src/promote_models.py --version v1 --rank 2

Promote a specific k directly:
    python src/promote_models.py --version v3 --k 6

Overwrite an existing version folder if needed:
    python src/promote_models.py --version v2 --rank 1 --force
"""

import os
import csv
import shutil
import argparse
import pickle
from pathlib import Path

import pandas as pd

try:
    from src.utils.config import load_config
except ModuleNotFoundError:
    from utils.config import load_config

try:
    from src.train import build_pipeline, safe_name
except ModuleNotFoundError:
    from train import build_pipeline, safe_name


def parse_args():
    """
    Parse command-line arguments for model promotion.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments
    """
    parser = argparse.ArgumentParser(
        description="Promote a clustering configuration into a deployment version."
    )

    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file",
    )

    parser.add_argument(
        "--version",
        required=True,
        help="Deployment version label, e.g. v1, v2, v3",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Specific k value to promote. If omitted, uses tuning results.",
    )

    parser.add_argument(
        "--rank",
        type=int,
        default=1,
        help=(
            "1-based rank from tuning_results.csv to promote when --k is not "
            "provided. rank=1 means the top tuning result."
        ),
    )

    parser.add_argument(
        "--tuning-results",
        default=None,
        help="Override path to tuning_results.csv",
    )

    parser.add_argument(
        "--models-dir",
        default=None,
        help="Override root models directory",
    )

    parser.add_argument(
        "--dealer",
        default=None,
        help="Promote only one dealer (exact match), optional",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the target version folder if it already exists",
    )

    return parser.parse_args()


def resolve_k(args, cfg) -> tuple[int, str]:
    """
    Resolve the k value to promote.

    Priority
    --------
    1. Use --k if provided
    2. Otherwise, read tuning_results.csv and use the requested rank

    Returns
    -------
    tuple[int, str]
        (k_value, source_description)
    """
    if args.k is not None:
        return int(args.k), "manual"

    tuning_results_path = (
        args.tuning_results
        or cfg["paths"].get("tuning_results", "outputs/tuning/tuning_results.csv")
    )

    if not os.path.exists(tuning_results_path):
        raise FileNotFoundError(
            f"Tuning results file not found: {tuning_results_path}"
        )

    results_df = pd.read_csv(tuning_results_path)

    if results_df.empty:
        raise ValueError("Tuning results file is empty.")

    if args.rank < 1 or args.rank > len(results_df):
        raise ValueError(
            f"Requested rank {args.rank} is out of range. "
            f"Valid ranks are 1 to {len(results_df)}."
        )

    selected_row = results_df.iloc[args.rank - 1]
    selected_k = int(selected_row["k"])
    return selected_k, f"tuning_rank_{args.rank}"


def prepare_version_dir(version_dir: Path, force: bool) -> None:
    """
    Prepare the target version directory.

    Parameters
    ----------
    version_dir : Path
        Folder such as models/v1
    force : bool
        Whether to overwrite if the folder already exists
    """
    if version_dir.exists():
        if not force:
            raise FileExistsError(
                f"Target version folder already exists: {version_dir}\n"
                "Use --force to overwrite it."
            )
        shutil.rmtree(version_dir)

    version_dir.mkdir(parents=True, exist_ok=True)


def train_and_save_models(
    df: pd.DataFrame,
    dealer_col: str,
    feature_cols: list[str],
    version_dir: Path,
    k: int,
    random_state: int,
    quantile_n: int,
) -> list[dict]:
    """
    Train and save one dealer-specific pipeline per dealer.

    Parameters
    ----------
    df : pandas.DataFrame
        Engineered features dataset
    dealer_col : str
        Name of the dealer column
    feature_cols : list[str]
        Clustering feature columns
    version_dir : Path
        Output folder such as models/v2
    k : int
        Number of clusters to use
    random_state : int
        Random seed
    quantile_n : int
        QuantileTransformer setting

    Returns
    -------
    list[dict]
        Summary rows for the saved models
    """
    summary_rows = []

    dealers = sorted(df[dealer_col].astype(str).unique().tolist())

    for dealer in dealers:
        ddf = df[df[dealer_col].astype(str) == dealer].copy()
        if ddf.empty:
            continue

        X = ddf[feature_cols].copy().astype(float)

        pipeline = build_pipeline(
            k=k,
            random_state=random_state,
            quantile_n=quantile_n,
        )

        n_samples = len(X)
        pipeline.named_steps["scaler"].n_quantiles = min(
            pipeline.named_steps["scaler"].n_quantiles,
            max(10, n_samples),
        )

        pipeline.fit(X)

        dealer_safe = safe_name(dealer)
        model_file = f"pipeline_{dealer_safe}_k{k}.pkl"
        model_path = version_dir / model_file

        with open(model_path, "wb") as f:
            pickle.dump(pipeline, f)

        print(f"Saved {model_path}")

        summary_rows.append(
            {
                "dealer_name": dealer,
                "dealer_safe": dealer_safe,
                "k": k,
                "model_file": model_file,
                "rows_used": len(ddf),
            }
        )

    return summary_rows


def update_registry(
    registry_path: Path,
    version: str,
    k: int,
    source: str,
    dealers_count: int,
    notes: str = "",
) -> None:
    """
    Append or replace a version entry in models/registry.csv.

    Parameters
    ----------
    registry_path : Path
        Path to registry CSV
    version : str
        Version label, e.g. v1, v2, v3
    k : int
        Selected cluster count
    source : str
        Where the selection came from, e.g. manual or tuning_rank_1
    dealers_count : int
        Number of dealer models saved
    notes : str
        Optional free-text notes
    """
    columns = ["version", "k", "source", "dealers_count", "notes"]

    existing = []
    if registry_path.exists():
        existing = pd.read_csv(registry_path).to_dict(orient="records")

    # Remove any existing row for the same version
    existing = [row for row in existing if row.get("version") != version]

    existing.append(
        {
            "version": version,
            "k": k,
            "source": source,
            "dealers_count": dealers_count,
            "notes": notes,
        }
    )

    registry_df = pd.DataFrame(existing, columns=columns)
    registry_df = registry_df.sort_values("version")
    registry_df.to_csv(registry_path, index=False)

    print(f"Updated registry: {registry_path}")


def save_version_summary(summary_rows: list[dict], version_dir: Path) -> None:
    """
    Save a summary CSV inside the version folder.

    Parameters
    ----------
    summary_rows : list[dict]
        Per-dealer saved model summary
    version_dir : Path
        Target version folder
    """
    summary_path = version_dir / "deployment_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved deployment summary: {summary_path}")


def main():
    """
    Main promotion workflow.

    Steps
    -----
    1. Load config
    2. Resolve which k value to promote
    3. Load engineered feature data
    4. Optionally filter to one dealer
    5. Create/replace version folder
    6. Train and save dealer-specific pipelines
    7. Write deployment summary
    8. Update registry.csv
    """
    args = parse_args()
    cfg = load_config(args.config)

    data_path = cfg["paths"]["features_data"]
    models_root = Path(args.models_dir or cfg["paths"].get("models_dir", "models"))
    version_dir = models_root / args.version
    registry_path = models_root / "registry.csv"

    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    feature_cols = cfg["features"]["clustering"]

    random_state = int(cfg["training"]["random_state"])
    quantile_n = int(cfg["training"].get("quantile_n", 1000))

    k, source = resolve_k(args, cfg)

    print(f"Loading features data from {data_path} ...")
    df = pd.read_csv(data_path)

    if dealer_col not in df.columns:
        raise KeyError(f"Dealer column '{dealer_col}' not found in {data_path}")

    if args.dealer is not None:
        df = df[df[dealer_col].astype(str) == str(args.dealer)]
        if df.empty:
            raise ValueError(f"No rows found for dealer='{args.dealer}'")

    print(f"Preparing version folder: {version_dir}")
    prepare_version_dir(version_dir, force=args.force)

    print(f"Promoting version '{args.version}' using k={k} (source={source}) ...")
    summary_rows = train_and_save_models(
        df=df,
        dealer_col=dealer_col,
        feature_cols=feature_cols,
        version_dir=version_dir,
        k=k,
        random_state=random_state,
        quantile_n=quantile_n,
    )

    save_version_summary(summary_rows, version_dir)

    update_registry(
        registry_path=registry_path,
        version=args.version,
        k=k,
        source=source,
        dealers_count=len(summary_rows),
        notes="Promoted deployment version",
    )

    print("Promotion complete.")


if __name__ == "__main__":
    main()