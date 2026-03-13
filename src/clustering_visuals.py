"""
clustering_visuals.py
---------------------

Purpose
-------
Generate visual and tabular artifacts that help the team interpret the
dealer-specific clustering results for a promoted deployment version.

What this module does
---------------------
This module reads the engineered feature table and a promoted deployment
version, loads each dealer-specific clustering model, generates cluster
assignments, and creates several interpretation artifacts for each dealer:

- a 2D UMAP scatter plot colored by cluster
- a cluster summary table showing average feature values by cluster
- a feature-importance table using a decision tree to approximate which
  features best separate the cluster labels

These artifacts are saved as CSV and PNG files and also logged to MLflow.

Why this module exists
----------------------
Clustering models do not come with a simple “accuracy” interpretation like
many supervised models. That makes post-training inspection especially
important.

This module helps the team answer questions such as:
- Do the clusters visually separate in reduced feature space?
- How do the average feature values differ across clusters?
- Which engineered features appear most important for distinguishing groups?

Without this layer, the clustering results would be much harder to explain
to teammates, instructors, or stakeholders.

How this module fits into the pipeline
--------------------------------------
The project workflow is organized into stages:

1. preprocess.py
   Clean raw source data

2. feature_engineering.py
   Build the clustering feature table

3. train.py / tune.py / promote_models.py
   Train, compare, and package deployment-ready clustering versions

4. app.py
   Serve promoted versions through the API

5. clustering_visuals.py
   Create interpretation artifacts for promoted dealer-specific models

Design choices
--------------
This module focuses on interpretation and communication.

It does not:
- create new deployment versions
- expose predictions through the API
- tune hyperparameters

Instead, it helps the team inspect and explain what an already-promoted
version is doing.
"""

from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import umap
from sklearn.tree import DecisionTreeClassifier

try:
    from src.train import prepare_feature_matrix
except ModuleNotFoundError:
    from train import prepare_feature_matrix

try:
    from src.utils.config import load_config
except ModuleNotFoundError:
    from utils.config import load_config


def safe_name(text: str) -> str:
    """
    Convert a dealer name into a filesystem-safe key.

    Why this exists
    ---------------
    Dealer names are often human-readable, but output files and model files
    are easier to manage when they use a consistent lowercase underscore style.

    Example
    -------
    "Toyota on the Trail" -> "toyota_on_the_trail"

    Parameters
    ----------
    text : str
        Raw dealer name.

    Returns
    -------
    str
        File-safe dealer key.
    """
    return str(text).strip().replace(" ", "_").lower()


def parse_args():
    """
    Parse command-line arguments for the clustering visuals workflow.

    Why this exists
    ---------------
    The team may want to visualize a specific promoted version rather than
    always using the latest one. Command-line arguments make that flexible.

    Returns
    -------
    argparse.Namespace
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Generate per-dealer clustering visuals from promoted deployment models."
    )
    parser.add_argument(
        "--config",
        default="config/default.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Deployment version to visualize, e.g. v1 or v2",
    )
    return parser.parse_args()


def resolve_latest_version(models_root: Path) -> str:
    """
    Find the most recent promoted deployment version.

    What this function does
    -----------------------
    Scans the models directory for folders named like:
    - v1
    - v2
    - v3

    and returns the highest version number.

    Why this matters
    ----------------
    If the user does not specify a version explicitly, the visuals workflow
    should use the latest promoted version by default.

    Parameters
    ----------
    models_root : pathlib.Path
        Root models directory.

    Returns
    -------
    str
        Latest version label, such as "v3".

    Raises
    ------
    FileNotFoundError
        If no version folders are found.
    """
    versions = []

    for item in models_root.iterdir():
        if item.is_dir():
            match = re.fullmatch(r"v(\d+)", item.name)
            if match:
                versions.append(int(match.group(1)))

    if not versions:
        raise FileNotFoundError(f"No version folders found in {models_root}")

    return f"v{max(versions)}"


def plot_umap(X_scaled: np.ndarray, labels: np.ndarray, dealer: str, outpath: str):
    """
    Create a 2D UMAP scatter plot of clustered feature data.

    What this function does
    -----------------------
    UMAP reduces the scaled feature matrix to two dimensions so the team
    can visually inspect how the clustering behaves.

    Each point represents one record and is colored by its assigned cluster.

    Why this matters
    ----------------
    Clustering happens in a higher-dimensional feature space, which is hard
    to inspect directly. UMAP gives a visual approximation of cluster
    separation and overlap.

    Parameters
    ----------
    X_scaled : numpy.ndarray
        Scaled feature matrix.
    labels : numpy.ndarray
        Cluster assignments.
    dealer : str
        Dealer name used in the plot title.
    outpath : str
        Destination path for the saved PNG.
    """
    reducer = umap.UMAP(random_state=42)
    embedding = reducer.fit_transform(X_scaled)

    n_clusters = len(np.unique(labels))
    cmap = plt.cm.tab10
    norm = mcolors.BoundaryNorm(
        boundaries=[-0.5 + i for i in range(n_clusters + 1)],
        ncolors=n_clusters,
    )

    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        embedding[:, 0],
        embedding[:, 1],
        c=labels,
        cmap=cmap,
        norm=norm,
        s=50,
        alpha=0.7,
    )
    plt.title(f"{dealer} Customer Clusters Visualized with UMAP")
    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    plt.colorbar(scatter, ticks=range(n_clusters), label="Cluster")
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()


def render_table_png(
    df: pd.DataFrame,
    title: str,
    outpath: str,
    cmap_name: str = "coolwarm",
    value_format: str = "{:.2f}",
):
    """
    Render a dataframe as a color-coded PNG table.

    What this function does
    -----------------------
    Converts a dataframe into a heatmap-style table image where values are:
    - printed inside cells
    - color-coded column-wise

    Why this matters
    ----------------
    Tables saved as images are easier to view quickly in reports, shared docs,
    or MLflow artifacts than raw CSV files alone.

    Parameters
    ----------
    df : pandas.DataFrame
        Table to render.
    title : str
        Plot title.
    outpath : str
        Destination path for the PNG.
    cmap_name : str, default="coolwarm"
        Matplotlib colormap name.
    value_format : str, default="{:.2f}"
        Display formatting for numeric values.
    """
    display_df = df.copy()
    normalized_df = display_df.copy()

    for col in normalized_df.columns:
        if col.lower() == "count":
            normalized_df[col] = 0.5
            continue

        values = normalized_df[col].astype(float).values
        vmin, vmax = np.nanmin(values), np.nanmax(values)

        if vmax > vmin:
            normalized_df[col] = (normalized_df[col] - vmin) / (vmax - vmin)
        else:
            normalized_df[col] = 0.5

    cmap = plt.get_cmap(cmap_name)

    n_rows, n_cols = display_df.shape
    fig_w = max(8, 0.6 * n_cols)
    fig_h = max(2.5, 0.55 * n_rows)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(title, pad=12, fontsize=16, fontweight="bold")

    cell_text = []
    for _, row in display_df.iterrows():
        row_values = []
        for col in display_df.columns:
            val = row[col]
            if col.lower() == "count":
                row_values.append(str(int(val)))
            else:
                row_values.append(value_format.format(float(val)))
        cell_text.append(row_values)

    table = ax.table(
        cellText=cell_text,
        rowLabels=[str(i) for i in display_df.index],
        colLabels=list(display_df.columns),
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)

    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#222222")
            continue

        if c == -1:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
            continue

        col_name = display_df.columns[c]
        if col_name.lower() == "count":
            cell.set_facecolor("white")
        else:
            cell.set_facecolor(cmap(float(normalized_df.iloc[r - 1, c])))

    plt.tight_layout()
    plt.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    """
    Run the clustering visualization workflow.

    Workflow
    --------
    1. Read CLI arguments
    2. Load project configuration
    3. Resolve the target deployment version
    4. Read the engineered feature table and deployment summary
    5. Loop through each dealer model in the selected version
    6. Recreate cluster assignments from the promoted model
    7. Generate interpretation artifacts
    8. Save artifacts locally and log them to MLflow

    Why this structure is useful
    ----------------------------
    This keeps interpretation as a separate, reusable stage that can be run
    after deployment packaging without modifying the serving code.
    """
    args = parse_args()
    cfg = load_config(args.config)

    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    feature_cols = cfg["features"]["clustering"]

    features_path = cfg["paths"]["features_data"]
    models_root = Path(cfg["paths"].get("models_dir", "models"))

    # Use the requested version if provided, otherwise default to the most recent one.
    version = args.version or resolve_latest_version(models_root)
    version_dir = models_root / version
    summary_path = version_dir / "deployment_summary.csv"

    if not summary_path.exists():
        raise FileNotFoundError(f"Missing deployment summary: {summary_path}")

    outdir = Path(cfg["paths"].get("predictions_dir", "outputs/predictions")) / f"viz_{version}"
    outdir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    # Load the full engineered feature table and the promoted version summary.
    df_features = pd.read_csv(features_path)
    summary_df = pd.read_csv(summary_path)

    for _, row in summary_df.iterrows():
        dealer = str(row["dealer_name"])
        dealer_safe = str(row["dealer_safe"])
        model_file = str(row["model_file"])
        model_path = version_dir / model_file

        if not model_path.exists():
            print(f"Skipping {dealer}: missing model file {model_path}")
            continue

        # Filter feature data to the current dealer.
        dealer_df = df_features[df_features[dealer_col].astype(str) == dealer].copy()
        if dealer_df.empty:
            print(f"Skipping {dealer}: no feature rows found")
            continue

        # Reuse the training-side feature preparation logic so visualization
        # stays aligned with the actual model inputs.
        X, dealer_df_valid = prepare_feature_matrix(dealer_df, feature_cols)
        if X.empty:
            print(f"Skipping {dealer}: no valid feature rows after coercion")
            continue

        # Load the promoted clustering pipeline for this dealer.
        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)

        # Transform and predict using the promoted model.
        X_scaled = pipeline.named_steps["scaler"].transform(X)
        labels = pipeline.predict(X)

        # --------------------------------------------------------------
        # Artifact 1: UMAP cluster scatter plot
        # --------------------------------------------------------------
        umap_png = outdir / f"umap_{dealer_safe}_{version}.png"
        plot_umap(X_scaled, labels, dealer, str(umap_png))

        # --------------------------------------------------------------
        # Artifact 2: cluster summary table
        # --------------------------------------------------------------
        scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)
        scaled_df["cluster"] = labels

        summary = scaled_df.groupby("cluster")[feature_cols].mean().sort_index()
        counts = scaled_df["cluster"].value_counts().sort_index()
        summary.insert(0, "count", counts.astype(int))

        summary_csv = outdir / f"cluster_summary_{dealer_safe}_{version}.csv"
        summary.to_csv(summary_csv, index=True)

        summary_png = outdir / f"cluster_summary_{dealer_safe}_{version}.png"
        render_table_png(
            summary,
            title=f"{dealer} Cluster Summary ({version})",
            outpath=str(summary_png),
        )

        # --------------------------------------------------------------
        # Artifact 3: approximate feature importance table
        # --------------------------------------------------------------
        # Clustering models do not provide standard supervised feature importances,
        # so we fit a simple decision tree to predict the cluster labels and use
        # that as an interpretation aid.
        tree = DecisionTreeClassifier(random_state=42)
        tree.fit(scaled_df[feature_cols], scaled_df["cluster"])

        feature_importance = pd.Series(
            tree.feature_importances_,
            index=feature_cols,
        ).sort_values(ascending=False)

        fi_df = feature_importance.to_frame("Importance")

        fi_csv = outdir / f"feature_importance_{dealer_safe}_{version}.csv"
        fi_df.to_csv(fi_csv, index=True)

        fi_png = outdir / f"feature_importance_{dealer_safe}_{version}.png"
        render_table_png(
            fi_df,
            title=f"{dealer} Feature Importances ({version})",
            outpath=str(fi_png),
            cmap_name="viridis",
            value_format="{:.6f}",
        )

        # --------------------------------------------------------------
        # Log all artifacts to MLflow
        # --------------------------------------------------------------
        with mlflow.start_run(run_name=f"viz_{version}_dealer={dealer_safe}"):
            mlflow.log_param("version", version)
            mlflow.log_param("dealer", dealer)
            mlflow.log_artifact(str(umap_png), artifact_path="plots")
            mlflow.log_artifact(str(summary_png), artifact_path="plots")
            mlflow.log_artifact(str(fi_png), artifact_path="plots")
            mlflow.log_artifact(str(summary_csv), artifact_path="tables")
            mlflow.log_artifact(str(fi_csv), artifact_path="tables")

        print(f"Logged visuals for dealer='{dealer}' in version='{version}'")

    print("\nDone.")
    

if __name__ == "__main__":
    main()