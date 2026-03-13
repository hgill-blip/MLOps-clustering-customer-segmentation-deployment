"""
promote_models.py
-----------------

Promote selected clustering configurations into deployment version folders.

Purpose
-------
This module takes tuning results or a manually chosen `k` value and turns that
selection into deployment-ready model versions such as:

- models/v1/
- models/v2/
- models/v3/

It sits between tuning and serving:

1. `tune.py` compares candidate hyperparameters and saves ranked results
2. `promote_models.py` selects one or more candidates for deployment
3. `app.py` serves those versioned models through the API

Why this exists
---------------
Tuning and deployment are related, but they are not the same task.

- `tune.py` explores many candidate settings
- `promote_models.py` intentionally selects and labels deployed versions

Separating these steps makes the workflow easier to understand, maintain,
and extend.

Versioning behavior
-------------------
This module supports two deployment patterns:

1. Bootstrap mode
   If no version folders exist yet and you do not pass `--version`,
   the script creates the first two deployment versions in one run using
   ranks defined in `config/default.yaml`:

   - v1 uses `bootstrap_v1_rank`
   - v2 uses `bootstrap_v2_rank`

2. Chronological mode
   After bootstrap, running the script again without `--version` creates
   the next version automatically:

   - next run -> v3
   - next run -> v4
   - and so on

You can still override this behavior with an explicit label such as
`--version v2`.

What this script does
---------------------
For each promoted deployment version, this script:

1. loads the engineered features data
2. determines which `k` value to promote
3. determines which version label to create
4. trains one dealer-specific pipeline per dealer
5. saves the pipelines into `models/<version>/`
6. writes a deployment summary CSV into that version folder
7. updates `models/registry.csv`

Config values used
------------------
This module expects the YAML config to define values such as:

paths:
  features_data: data/features/go_auto_features.csv
  models_dir: models
  tuning_results: outputs/tuning/tuning_results.csv

tuning:
  bootstrap_v1_rank: 2
  bootstrap_v2_rank: 1

Typical usage
-------------
Bootstrap the first two deployment versions:
    python src/promote_models.py

Create the next chronological version from the top-ranked tuning result:
    python src/promote_models.py --rank 1

Create the next chronological version from a manual k value:
    python src/promote_models.py --k 6

Promote into a specific version explicitly:
    python src/promote_models.py --version v3 --k 6

Overwrite an existing version:
    python src/promote_models.py --version v2 --rank 1 --force

What changed from the earlier version
-------------------------------------
Compared with the earlier version of this module, this version now:

1. supports bootstrap creation of both v1 and v2 in a single first run
2. reads bootstrap ranks from YAML instead of hard-coding them
3. defaults to chronological versioning after bootstrap
4. keeps explicit `--version` support for manual overrides
5. includes clearer function-level documentation and student-friendly comments
"""

from __future__ import annotations

import os
import re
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


# -------------------------------------------------------------------
# Argument parsing
# -------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for model promotion.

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
        help=(
            "Optional explicit deployment version label, e.g. v1, v2, v3. "
            "If omitted, bootstrap or chronological versioning is used."
        ),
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
        help="Override path to tuning_results.csv.",
    )

    parser.add_argument(
        "--models-dir",
        default=None,
        help="Override root models directory.",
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


# -------------------------------------------------------------------
# Resolution helpers
# -------------------------------------------------------------------

def get_tuning_results_path(args: argparse.Namespace, cfg: dict) -> str:
    """
    Resolve the path to the tuning results CSV.

    Priority
    --------
    1. Use --tuning-results if provided
    2. Otherwise use cfg['paths']['tuning_results']
    3. Fall back to outputs/tuning/tuning_results.csv

    Returns
    -------
    str
        Path to tuning_results.csv.
    """
    return args.tuning_results or cfg["paths"].get(
        "tuning_results",
        "outputs/tuning/tuning_results.csv",
    )


def get_existing_versions(models_root: Path) -> list[int]:
    """
    Return all numeric deployment versions currently present.

    Example
    -------
    If models_root contains:
        models/v1
        models/v2

    this function returns:
        [1, 2]

    Parameters
    ----------
    models_root : Path
        Root models directory.

    Returns
    -------
    list[int]
        Sorted list of existing version numbers.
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
    Determine the next chronological version label.

    Rules
    -----
    - If no versions exist, return v1
    - If v1 exists, return v2
    - If v1 and v2 exist, return v3
    - and so on

    Parameters
    ----------
    models_root : Path
        Root models directory.

    Returns
    -------
    str
        Next version label such as v1, v2, v3.
    """
    existing_versions = get_existing_versions(models_root)

    if not existing_versions:
        return "v1"

    return f"v{max(existing_versions) + 1}"


def resolve_k_from_rank(rank: int, tuning_results_path: str) -> tuple[int, str]:
    """
    Resolve a k value directly from a given tuning rank.

    Parameters
    ----------
    rank : int
        1-based tuning rank.
    tuning_results_path : str
        Path to tuning_results.csv.

    Returns
    -------
    tuple[int, str]
        Selected k value and a text label describing the source.
    """
    if not os.path.exists(tuning_results_path):
        raise FileNotFoundError(
            f"Tuning results file not found: {tuning_results_path}"
        )

    results_df = pd.read_csv(tuning_results_path)

    if results_df.empty:
        raise ValueError("Tuning results file is empty.")

    if rank < 1 or rank > len(results_df):
        raise ValueError(
            f"Requested rank {rank} is out of range. "
            f"Valid ranks are 1 to {len(results_df)}."
        )

    selected_row = results_df.iloc[rank - 1]
    return int(selected_row["k"]), f"tuning_rank_{rank}"


def resolve_k(args: argparse.Namespace, cfg: dict) -> tuple[int, str]:
    """
    Resolve the k value to promote.

    Priority
    --------
    1. Use --k if provided
    2. Otherwise, read tuning_results.csv and use --rank

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.
    cfg : dict
        Loaded YAML configuration.

    Returns
    -------
    tuple[int, str]
        (k_value, source_description)
    """
    if args.k is not None:
        return int(args.k), "manual"

    tuning_results_path = get_tuning_results_path(args, cfg)
    return resolve_k_from_rank(args.rank, tuning_results_path)


# -------------------------------------------------------------------
# Filesystem and training helpers
# -------------------------------------------------------------------

def prepare_version_dir(version_dir: Path, force: bool) -> None:
    """
    Prepare the target version directory.

    Parameters
    ----------
    version_dir : Path
        Folder such as models/v1.
    force : bool
        Whether to overwrite the folder if it already exists.

    Raises
    ------
    FileExistsError
        If the folder already exists and force=False.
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
        Engineered features dataset.
    dealer_col : str
        Name of the dealer column.
    feature_cols : list[str]
        Clustering feature columns.
    version_dir : Path
        Output folder such as models/v2.
    k : int
        Number of clusters to use.
    random_state : int
        Random seed.
    quantile_n : int
        QuantileTransformer setting.

    Returns
    -------
    list[dict]
        Summary rows describing the saved models.
    """
    summary_rows: list[dict] = []

    dealers = sorted(df[dealer_col].astype(str).unique().tolist())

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


def save_version_summary(summary_rows: list[dict], version_dir: Path) -> None:
    """
    Save a deployment summary CSV inside the version folder.

    Parameters
    ----------
    summary_rows : list[dict]
        Per-dealer model summary rows.
    version_dir : Path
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
    Append or replace a version entry in models/registry.csv.

    Parameters
    ----------
    registry_path : Path
        Path to the registry CSV.
    version : str
        Version label, e.g. v1, v2, v3.
    k : int
        Selected cluster count.
    source : str
        Where the selection came from, e.g. manual or tuning_rank_1.
    dealers_count : int
        Number of dealer models saved.
    notes : str
        Optional free-text notes.
    """
    columns = ["version", "k", "source", "dealers_count", "notes"]

    existing: list[dict] = []
    if registry_path.exists():
        existing = pd.read_csv(registry_path).to_dict(orient="records")

    # Replace any existing row for the same version.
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


# -------------------------------------------------------------------
# Promotion workflows
# -------------------------------------------------------------------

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
    Promote one selected configuration into one deployment version.

    This function is the core deployment step for a single version label.

    Parameters
    ----------
    df : pandas.DataFrame
        Engineered features dataset.
    dealer_col : str
        Name of the dealer column.
    feature_cols : list[str]
        Clustering feature columns.
    models_root : Path
        Root models directory.
    registry_path : Path
        Path to registry.csv.
    version : str
        Deployment version label such as v1 or v3.
    k : int
        Chosen number of clusters.
    source : str
        Where the selected k came from.
    random_state : int
        Random seed.
    quantile_n : int
        QuantileTransformer setting.
    force : bool
        Whether to overwrite an existing version directory.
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
    Bootstrap the first two deployment versions in one run.

    Rules
    -----
    The ranks used for bootstrap come from YAML config, for example:

    tuning:
      bootstrap_v1_rank: 2
      bootstrap_v2_rank: 1

    Parameters
    ----------
    df : pandas.DataFrame
        Engineered features dataset.
    dealer_col : str
        Name of the dealer column.
    feature_cols : list[str]
        Clustering feature columns.
    models_root : Path
        Root models directory.
    registry_path : Path
        Path to registry.csv.
    tuning_results_path : str
        Path to tuning_results.csv.
    random_state : int
        Random seed.
    quantile_n : int
        QuantileTransformer setting.
    force : bool
        Whether to overwrite existing folders.
    bootstrap_v1_rank : int
        Rank to use for v1 during bootstrap.
    bootstrap_v2_rank : int
        Rank to use for v2 during bootstrap.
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


# -------------------------------------------------------------------
# Main workflow
# -------------------------------------------------------------------

def main() -> None:
    """
    Main promotion workflow.

    Behavior
    --------
    - If no version folders exist and no explicit --version is provided:
      bootstrap both v1 and v2 in one run using YAML-defined ranks.
    - If versions already exist and no explicit --version is provided:
      create the next chronological version.
    - If --version is provided:
      create or overwrite that exact version.
    """
    args = parse_args()
    cfg = load_config(args.config)

    data_path = cfg["paths"]["features_data"]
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

    if args.dealer is not None:
        df = df[df[dealer_col].astype(str) == str(args.dealer)]
        if df.empty:
            raise ValueError(f"No rows found for dealer='{args.dealer}'")

    existing_versions = get_existing_versions(models_root)

    # First run with no explicit version: create v1 and v2 together.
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