"""
promote_models.py
-----------------

Purpose
-------
Turn a selected clustering configuration into a deployment-ready model version.

What this module does
---------------------
This module sits between model tuning and model serving.

It takes either:
- a chosen value of `k`, or
- a ranked tuning result from `tuning_results.csv`

and converts that selection into a versioned deployment folder such as:
- models/v1/
- models/v2/
- models/v3/

For each promoted version, it:
- loads the engineered feature dataset
- trains one dealer-specific clustering pipeline per dealer
- saves those pipelines into the selected version folder
- writes a deployment summary CSV
- updates a central registry file so the team can track what each version contains

Why this module exists
----------------------
Tuning and deployment are related, but they are not the same thing.

`tune.py` answers:
- "Which candidate values of `k` performed best?"

`promote_models.py` answers:
- "Which one are we actually choosing to deploy?"
- "What should that deployment be called?"
- "Which dealer models belong to that deployment version?"

Separating these responsibilities helps the team:
- compare candidate models without changing deployment state
- intentionally choose what becomes a deployed version
- keep a clean record of version history

How this module fits into the pipeline
--------------------------------------
The project workflow is organized into stages:

1. preprocess.py
   Clean the raw source data

2. feature_engineering.py
   Build the clustering feature table

3. train.py
   Train dealer-specific clustering pipelines for experimentation

4. tune.py
   Compare candidate `k` values

5. promote_models.py
   Select one candidate and package it as a versioned deployment

6. app.py
   Load promoted versions and serve them through the API

Design choices
--------------
This module focuses on deployment packaging and version management.

It does not:
- expose endpoints
- return API predictions
- compare many candidates at once like tune.py

Instead, it creates the deployment artifacts that `app.py` will later serve.
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
import shutil
from pathlib import Path

import pandas as pd

try:
    from src.utils.config import load_config
except ModuleNotFoundError:
    from utils.config import load_config

try:
    from src.train import build_pipeline, prepare_feature_matrix, safe_name
except ModuleNotFoundError:
    from train import build_pipeline, prepare_feature_matrix, safe_name


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for model promotion.

    Why this exists
    ---------------
    The team may promote models in several different ways, for example:
    - choose a specific deployment version name
    - promote a manually selected `k`
    - promote the top-ranked tuning result
    - overwrite an existing version during testing
    - promote only one dealer for debugging

    This CLI makes those workflows possible without editing source code.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Promote clustering configurations into deployment versions."
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Optional explicit deployment version label, e.g. v1, v2.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Specific k value to promote.",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=1,
        help="1-based rank from tuning_results.csv to promote.",
    )
    parser.add_argument(
        "--tuning-results",
        default=None,
        help="Override path to tuning_results.csv.",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Override root models directory.",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Override features dataset path.",
    )
    parser.add_argument(
        "--dealer",
        default=None,
        help="Promote only one dealer (exact match), optional.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the target version folder if it already exists.",
    )
    return parser.parse_args()


def get_tuning_results_path(args: argparse.Namespace, cfg: dict) -> str:
    """
    Resolve the path to the tuning results CSV.

    Resolution order
    ----------------
    1. Use the CLI override if provided
    2. Otherwise use the config value
    3. Otherwise fall back to the default project location

    Why this helper exists
    ----------------------
    Keeping path resolution in one place makes the rest of the module easier
    to read and avoids repeating the same logic in multiple functions.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.
    cfg : dict
        Loaded project configuration.

    Returns
    -------
    str
        Path to `tuning_results.csv`.
    """
    return args.tuning_results or cfg["paths"].get(
        "tuning_results",
        "outputs/tuning/tuning_results.csv",
    )


def get_existing_versions(models_root: Path) -> list[int]:
    """
    Find the numeric deployment versions already present in the models folder.

    Example
    -------
    If the models folder contains:
        models/v1
        models/v2
        models/v5

    this function returns:
        [1, 2, 5]

    Why this matters
    ----------------
    The project supports chronological versioning. To create the next version
    automatically, the script first needs to know which versions already exist.

    Parameters
    ----------
    models_root : pathlib.Path
        Root models directory.

    Returns
    -------
    list[int]
        Sorted numeric version list.
    """
    existing_versions: list[int] = []

    if models_root.exists():
        for item in models_root.iterdir():
            if item.is_dir():
                match = re.fullmatch(r"v(\d+)", item.name)
                if match:
                    existing_versions.append(int(match.group(1)))

    return sorted(existing_versions)


def resolve_next_version_label(models_root: Path) -> str:
    """
    Determine the next chronological deployment label.

    Behavior
    --------
    - If no versions exist, return `v1`
    - Otherwise return one higher than the current maximum

    Why this exists
    ---------------
    This allows the project to grow versions over time without manually
    specifying every new label.

    Parameters
    ----------
    models_root : pathlib.Path
        Root models directory.

    Returns
    -------
    str
        Next version label such as `v1`, `v2`, or `v3`.
    """
    existing_versions = get_existing_versions(models_root)
    if not existing_versions:
        return "v1"
    return f"v{max(existing_versions) + 1}"


def resolve_k_from_rank(rank: int, tuning_results_path: str) -> tuple[int, str]:
    """
    Select a k value from the ranked tuning results table.

    What this does
    --------------
    Reads `tuning_results.csv` and picks the row corresponding to the
    requested 1-based rank.

    Example
    -------
    - rank=1 -> top row
    - rank=2 -> second row

    Why this matters
    ----------------
    This allows the team to promote a model configuration based on the
    evidence generated by `tune.py` rather than entering `k` manually.

    Parameters
    ----------
    rank : int
        1-based rank to select.
    tuning_results_path : str
        Path to the tuning results table.

    Returns
    -------
    tuple[int, str]
        Selected k value and a human-readable source label.

    Raises
    ------
    FileNotFoundError
        If the tuning results file does not exist.
    ValueError
        If the file is empty or the rank is invalid.
    """
    if not os.path.exists(tuning_results_path):
        raise FileNotFoundError(f"Tuning results file not found: {tuning_results_path}")

    results_df = pd.read_csv(tuning_results_path)
    if results_df.empty:
        raise ValueError("Tuning results file is empty.")

    if rank < 1 or rank > len(results_df):
        raise ValueError(
            f"Requested rank {rank} is out of range. Valid ranks are 1 to {len(results_df)}."
        )

    selected_row = results_df.iloc[rank - 1]
    return int(selected_row["k"]), f"tuning_rank_{rank}"


def resolve_k(args: argparse.Namespace, cfg: dict) -> tuple[int, str]:
    """
    Resolve the k value to promote.

    Resolution order
    ----------------
    1. Use `--k` if provided
    2. Otherwise look up the chosen rank in `tuning_results.csv`

    Why this helper exists
    ----------------------
    It separates selection logic from promotion logic, which makes the
    workflow easier to read and maintain.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.
    cfg : dict
        Loaded project configuration.

    Returns
    -------
    tuple[int, str]
        Selected k value and a label describing where it came from.
    """
    if args.k is not None:
        return int(args.k), "manual"

    tuning_results_path = get_tuning_results_path(args, cfg)
    return resolve_k_from_rank(args.rank, tuning_results_path)


def prepare_version_dir(version_dir: Path, force: bool) -> None:
    """
    Create or reset the target deployment version directory.

    Behavior
    --------
    - If the folder does not exist, create it
    - If it exists and `force=False`, raise an error
    - If it exists and `force=True`, delete and recreate it

    Why this matters
    ----------------
    Deployment versions should be explicit and reproducible.
    This helper prevents accidental overwrites unless the user intentionally
    requests one.

    Parameters
    ----------
    version_dir : pathlib.Path
        Version folder such as `models/v2`.
    force : bool
        Whether to overwrite an existing folder.

    Raises
    ------
    FileExistsError
        If the folder exists and overwrite is not allowed.
    """
    if version_dir.exists():
        if not force:
            raise FileExistsError(
                f"Target version folder already exists: {version_dir}\nUse --force to overwrite it."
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
    Train and save one dealer-specific pipeline per dealer for a deployment version.

    What this function does
    -----------------------
    For each dealer in the input dataset, this helper:
    1. filters the dataset to that dealer
    2. prepares the numeric feature matrix
    3. skips dealers without enough valid rows
    4. trains a clustering pipeline using the chosen `k`
    5. saves the pipeline into the target version folder
    6. records a summary row describing the saved artifact

    Why this matters
    ----------------
    The deployment version is not a single global model in this project.
    It is a collection of dealer-specific models grouped under one version label.

    Parameters
    ----------
    df : pandas.DataFrame
        Engineered feature dataset.
    dealer_col : str
        Name of the dealer column.
    feature_cols : list[str]
        Clustering feature columns used for model input.
    version_dir : pathlib.Path
        Target deployment folder such as `models/v1`.
    k : int
        Cluster count to use for every dealer model in this promotion.
    random_state : int
        Random seed for reproducibility.
    quantile_n : int
        Initial quantile count for the scaler.

    Returns
    -------
    list[dict]
        Summary rows describing the saved dealer models.
    """
    summary_rows: list[dict] = []

    dealers = sorted(df[dealer_col].astype(str).unique().tolist())

    for dealer in dealers:
        ddf = df[df[dealer_col].astype(str) == dealer].copy()
        if ddf.empty:
            continue

        X, ddf_valid = prepare_feature_matrix(ddf, feature_cols)

        # Skip dealers that do not have enough usable data for this k.
        if len(X) < max(2, k):
            print(
                f"Skipping dealer '{dealer}' because valid rows={len(X)} "
                f"is less than required={max(2, k)}"
            )
            continue

        pipeline = build_pipeline(
            k=k,
            random_state=random_state,
            quantile_n=quantile_n,
        )

        # Keep the scaler compatible with the actual number of rows.
        pipeline.named_steps["scaler"].n_quantiles = max(2, min(quantile_n, len(X)))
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
                "rows_used": len(ddf_valid),
            }
        )

    return summary_rows


def save_version_summary(summary_rows: list[dict], version_dir: Path) -> None:
    """
    Save a summary table describing the dealer models included in one deployment version.

    What this file contains
    -----------------------
    The summary CSV records, for each dealer:
    - original dealer name
    - file-safe dealer key
    - chosen k
    - saved model filename
    - number of rows used in training

    Why this matters
    ----------------
    This gives the team a human-readable record of what a version contains
    without needing to inspect pickle files manually.

    Parameters
    ----------
    summary_rows : list[dict]
        Per-dealer model summary rows.
    version_dir : pathlib.Path
        Target version folder.
    """
    summary_path = version_dir / "deployment_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"Saved deployment summary: {summary_path}")


def update_registry(
    registry_path: Path,
    version: str,
    k: int,
    source: str,
    dealers_count: int,
    notes: str = "",
) -> None:
    """
    Update the central deployment registry.

    What this registry tracks
    -------------------------
    The registry provides a compact version history, including:
    - version label
    - selected k
    - where that choice came from
    - how many dealer models were included
    - optional notes

    Why this matters
    ----------------
    Over time, the project may accumulate several deployment versions.
    The registry makes it easier to answer questions such as:
    - What does v2 contain?
    - Was v3 promoted manually or from tuning results?
    - How many dealers were successfully included?

    Parameters
    ----------
    registry_path : pathlib.Path
        Path to `registry.csv`.
    version : str
        Deployment version label.
    k : int
        Selected cluster count.
    source : str
        Source of the selection, such as `manual` or `tuning_rank_1`.
    dealers_count : int
        Number of dealer models saved in this version.
    notes : str, default=""
        Optional description or comment.
    """
    columns = ["version", "k", "source", "dealers_count", "notes"]

    existing: list[dict] = []
    if registry_path.exists():
        existing = pd.read_csv(registry_path).to_dict(orient="records")

    # Replace any prior row for the same version label.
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

    # Sort numerically by version number instead of alphabetically.
    registry_df["_version_num"] = (
        registry_df["version"].astype(str).str.extract(r"(\d+)").fillna(0).astype(int)
    )
    registry_df = registry_df.sort_values("_version_num").drop(columns="_version_num")
    registry_df.to_csv(registry_path, index=False)

    print(f"Updated registry: {registry_path}")


def promote_one_version(
    *,
    df: pd.DataFrame,
    dealer_col: str,
    feature_cols: list[str],
    models_root: Path,
    registry_path: Path,
    version: str,
    k: int,
    source: str,
    random_state: int,
    quantile_n: int,
    force: bool,
) -> None:
    """
    Promote one selected clustering configuration into one deployment version.

    What this function does
    -----------------------
    This is the core deployment step. It:
    1. prepares the target version folder
    2. trains and saves one dealer model per dealer
    3. writes the deployment summary
    4. updates the central registry

    Why this helper exists
    ----------------------
    It encapsulates the complete workflow for one deployment version,
    making it reusable for:
    - normal chronological promotion
    - explicit version promotion
    - bootstrap creation of v1 and v2

    Parameters
    ----------
    df : pandas.DataFrame
        Engineered feature dataset.
    dealer_col : str
        Dealer column name.
    feature_cols : list[str]
        Model input feature columns.
    models_root : pathlib.Path
        Root models directory.
    registry_path : pathlib.Path
        Path to registry.csv.
    version : str
        Deployment version label such as `v1`.
    k : int
        Selected cluster count.
    source : str
        Description of how k was chosen.
    random_state : int
        Random seed.
    quantile_n : int
        Initial scaler quantile setting.
    force : bool
        Whether to overwrite an existing version folder.
    """
    version_dir = models_root / version

    print(f"Preparing version folder: {version_dir}")
    prepare_version_dir(version_dir, force=force)

    print(f"Promoting version '{version}' using k={k} (source={source}) ...")
    summary_rows = train_and_save_models(
        df=df,
        dealer_col=dealer_col,
        feature_cols=feature_cols,
        version_dir=version_dir,
        k=k,
        random_state=random_state,
        quantile_n=quantile_n,
    )

    if not summary_rows:
        raise ValueError(
            f"No dealer models were saved for version '{version}'. "
            "Check dealer sample sizes and features."
        )

    save_version_summary(summary_rows, version_dir)

    update_registry(
        registry_path=registry_path,
        version=version,
        k=k,
        source=source,
        dealers_count=len(summary_rows),
        notes="Promoted deployment version",
    )


def bootstrap_initial_versions(
    *,
    df: pd.DataFrame,
    dealer_col: str,
    feature_cols: list[str],
    models_root: Path,
    registry_path: Path,
    tuning_results_path: str,
    random_state: int,
    quantile_n: int,
    force: bool,
    bootstrap_v1_rank: int,
    bootstrap_v2_rank: int,
) -> None:
    """
    Create the first two deployment versions in a single run.

    Why bootstrap exists
    --------------------
    In this project, the first deployment setup may intentionally create:
    - v1 from one ranked tuning result
    - v2 from another ranked tuning result

    This allows the team to stand up two API versions immediately and compare
    them through the serving layer.

    Example behavior
    ----------------
    If the config defines:
        bootstrap_v1_rank: 2
        bootstrap_v2_rank: 1

    then:
    - v1 uses the second-best tuning result
    - v2 uses the top-ranked tuning result

    Parameters
    ----------
    df : pandas.DataFrame
        Engineered feature dataset.
    dealer_col : str
        Dealer column name.
    feature_cols : list[str]
        Clustering feature columns.
    models_root : pathlib.Path
        Root models directory.
    registry_path : pathlib.Path
        Path to registry.csv.
    tuning_results_path : str
        Path to tuning_results.csv.
    random_state : int
        Random seed.
    quantile_n : int
        Initial scaler quantile setting.
    force : bool
        Whether to overwrite existing folders.
    bootstrap_v1_rank : int
        Ranked result to use for v1.
    bootstrap_v2_rank : int
        Ranked result to use for v2.
    """
    v1_k, v1_source = resolve_k_from_rank(bootstrap_v1_rank, tuning_results_path)
    v2_k, v2_source = resolve_k_from_rank(bootstrap_v2_rank, tuning_results_path)

    print("No existing deployment versions found.")
    print("Bootstrapping initial deployment versions:")
    print(f"  v1 -> k={v1_k} ({v1_source})")
    print(f"  v2 -> k={v2_k} ({v2_source})")

    promote_one_version(
        df=df,
        dealer_col=dealer_col,
        feature_cols=feature_cols,
        models_root=models_root,
        registry_path=registry_path,
        version="v1",
        k=v1_k,
        source=v1_source,
        random_state=random_state,
        quantile_n=quantile_n,
        force=force,
    )

    promote_one_version(
        df=df,
        dealer_col=dealer_col,
        feature_cols=feature_cols,
        models_root=models_root,
        registry_path=registry_path,
        version="v2",
        k=v2_k,
        source=v2_source,
        random_state=random_state,
        quantile_n=quantile_n,
        force=force,
    )


def main() -> None:
    """
    Run the full promotion workflow.

    Promotion behavior
    ------------------
    This script supports three main modes:

    1. Bootstrap mode
       If no version folders exist and no explicit version is supplied,
       create both v1 and v2 in one run.

    2. Chronological mode
       If versions already exist and no explicit version is supplied,
       create the next version automatically, such as v3 or v4.

    3. Explicit mode
       If `--version` is supplied, create or overwrite that specific version.

    Workflow
    --------
    1. Read CLI arguments
    2. Load project configuration
    3. Read engineered feature data
    4. Determine the target version label
    5. Determine which k value to promote
    6. Train and save dealer-specific models for that version
    7. Write summary and registry artifacts
    """
    args = parse_args()
    cfg = load_config(args.config)

    data_path = args.data or cfg["paths"]["features_data"]
    models_root = Path(args.models_dir or cfg["paths"].get("models_dir", "models"))
    models_root.mkdir(parents=True, exist_ok=True)

    registry_path = models_root / "registry.csv"
    tuning_results_path = get_tuning_results_path(args, cfg)

    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    feature_cols = cfg["features"]["clustering"]

    random_state = int(cfg["training"]["random_state"])
    quantile_n = int(cfg["training"].get("quantile_n", 1000))

    bootstrap_v1_rank = int(cfg.get("tuning", {}).get("bootstrap_v1_rank", 2))
    bootstrap_v2_rank = int(cfg.get("tuning", {}).get("bootstrap_v2_rank", 1))

    print(f"Loading features data from {data_path} ...")
    df = pd.read_csv(data_path)

    if dealer_col not in df.columns:
        raise KeyError(f"Dealer column '{dealer_col}' not found in {data_path}")

    # Optional debug mode: promote only one dealer.
    if args.dealer is not None:
        df = df[df[dealer_col].astype(str) == str(args.dealer)]
        if df.empty:
            raise ValueError(f"No rows found for dealer='{args.dealer}'")

    existing_versions = get_existing_versions(models_root)

    # First-time bootstrap behavior.
    if args.version is None and not existing_versions:
        bootstrap_initial_versions(
            df=df,
            dealer_col=dealer_col,
            feature_cols=feature_cols,
            models_root=models_root,
            registry_path=registry_path,
            tuning_results_path=tuning_results_path,
            random_state=random_state,
            quantile_n=quantile_n,
            force=args.force,
            bootstrap_v1_rank=bootstrap_v1_rank,
            bootstrap_v2_rank=bootstrap_v2_rank,
        )
        print("Promotion complete.")
        return

    # Standard single-version promotion.
    version = args.version or resolve_next_version_label(models_root)
    k, source = resolve_k(args, cfg)

    promote_one_version(
        df=df,
        dealer_col=dealer_col,
        feature_cols=feature_cols,
        models_root=models_root,
        registry_path=registry_path,
        version=version,
        k=k,
        source=source,
        random_state=random_state,
        quantile_n=quantile_n,
        force=args.force,
    )

    print("Promotion complete.")


if __name__ == "__main__":
    main()
    