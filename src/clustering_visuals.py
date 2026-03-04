 """
clustering_visuals.py — Create per-dealer clustering visuals and log them to MLflow.

Creates per dealer:
- UMAP scatter plot colored by cluster 
- Cluster summary table (count + mean of each feature per cluster) as CSV + PNG
- Feature importance table (DecisionTree to determine importance) as CSV + PNG
"""

import argparse
import os
import re
import pickle
from typing import Optional, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

import mlflow
from mlflow.tracking import MlflowClient

from sklearn.tree import DecisionTreeClassifier
import umap

from utils.config import load_config


# Changes the dealer names to lower case and no spaces -> helpful when saving the pkl files 
def safe_name(s: str) -> str:
    return str(s).strip().replace(" ", "_").lower()

# CLI arguments 
def parse_args():
    # create argument parser 
    p = argparse.ArgumentParser(
        description="Generate per-dealer clustering visuals from train.py outputs and log to MLflow.")
    
    p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config file")
    return p.parse_args()

# find the MLflow run ID for the dealer’s training run, so your visuals can be logged into the same run
# return either a string (the run ID) or None if no run is found
def find_dealer_run_id(client: MlflowClient, experiment_id: str, dealer: str, k: int) -> Optional[str]:
    # mlflow search query 
    filt = f'params.dealer = "{dealer}" and params.k = "{k}"'
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=filt,
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0].info.run_id if runs else None

# umap viz function that takes the scaled features, cluster labels, dealer name, and output path for the PNG file; creates a UMAP scatter plot colored by cluster and saves it to the specified path
def plot_umap(X_scaled: np.ndarray, labels: np.ndarray, dealer: str, outpath: str):
    #creates the UMAP dimensionality reduction model
    reducer = umap.UMAP(random_state=42)
    #fits the UMAP model to the scaled features and transforms them into a 2D embedding
    emb = reducer.fit_transform(X_scaled)
    # determine the number of unique clusters for coloring
    n_clusters = len(np.unique(labels))
    # color map from matplotlib (tab10)
    cmap = plt.cm.tab10
    # ensure that each cluster gets a distinct color 
    norm = mcolors.BoundaryNorm(boundaries=[-0.5 + i for i in range(n_clusters + 1)], ncolors=n_clusters)
    # plot fig
    plt.figure(figsize=(10, 6))
    sc = plt.scatter(emb[:, 0], emb[:, 1], c=labels, cmap=cmap, norm=norm, s=50, alpha=0.7)
    plt.title(f"{dealer} Customer Clusters Visualized with UMAP")
    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    plt.colorbar(sc, ticks=range(n_clusters), label="Cluster")
    plt.tight_layout()
    plt.savefig(outpath, dpi=220)
    plt.close()

# create png of cluster summary table as we want to see colors 
def render_table_png(df: pd.DataFrame, title: str, outpath: str,
                     cmap_name: str = "coolwarm",
                     value_format: str = "{:.2f}"):
    """
    Render a dataframe as a heatmap-table PNG.
    Colors cells per-column based on min/max and prints values in cells.
    'count' column is kept uncolored.
    """
    # 
    disp = df.copy()

    # Normalize for coloring (per column)
    normed = disp.copy()
    for col in normed.columns:
        # don't color code the cluster count 
        if col.lower() == "count":
            normed[col] = 0.5
            continue
        v = normed[col].astype(float).values
        vmin, vmax = np.nanmin(v), np.nanmax(v)
        if vmax > vmin:
            normed[col] = (normed[col] - vmin) / (vmax - vmin)
        else:
            normed[col] = 0.5
    # load colormap
    cmap = plt.get_cmap(cmap_name)

    # fig size based on number of rows and columns (with some min size)
    n_rows, n_cols = disp.shape
    fig_w = max(8, 0.6 * n_cols)
    fig_h = max(2.5, 0.55 * n_rows)
    # create figure 
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(title, pad=12, fontsize=16, fontweight="bold")

    cell_text = []
    for _, row in disp.iterrows():
        r = []
        for col in disp.columns:
            val = row[col]
            if col.lower() == "count":
                r.append(str(int(val)))
            else:
                r.append(value_format.format(float(val)))
        cell_text.append(r)

    table = ax.table(
        cellText=cell_text,
        rowLabels=[str(i) for i in disp.index],
        colLabels=list(disp.columns),
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.3)

    for (r, c), cell in table.get_celld().items():
        if r == 0:  # header
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#222222")
            continue
        if c == -1:  # row labels
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
            continue

        col_name = disp.columns[c]
        if col_name.lower() == "count":
            cell.set_facecolor("white")
        else:
            cell.set_facecolor(cmap(float(normed.iloc[r - 1, c])))

    plt.tight_layout()
    plt.savefig(outpath, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # read everything from YAML 
    dealer_col = cfg.get("data", {}).get("dealer_col", "dealer_name")
    id_cols: List[str] = cfg["features"]["id_cols"]
    feature_cols: List[str] = cfg["features"]["clustering"]

    # obtain k value 
    k = int(cfg["training"]["k"])

    # paths from YAML
    features_path = cfg["paths"]["features_data"]
    preds_dir = cfg["paths"].get("predictions_dir", "outputs/predictions")
    preds_path = os.path.join(preds_dir, f"predictions_all_dealers_k{k}.csv")

    models_dir = cfg["paths"].get("models_dir", "models")
    outdir = os.path.join(preds_dir, f"viz_k{k}")

    # Ensure output folder exists
    os.makedirs(outdir, exist_ok=True)

    # MLflow setup from YAML 
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    client = MlflowClient()
    exp = client.get_experiment_by_name(cfg["mlflow"]["experiment_name"])
    if exp is None:
        raise RuntimeError("MLflow experiment not found.")
    experiment_id = exp.experiment_id

    # load data written by pipeline 
    df_feat = pd.read_csv(features_path)
    df_pred = pd.read_csv(preds_path)

    if "cluster" not in df_pred.columns:
        raise KeyError(f"Predictions file missing 'cluster' column: {preds_path}")

    merge_cols = [c for c in id_cols if c in df_feat.columns and c in df_pred.columns]
    if not merge_cols:
        raise KeyError("No common id_cols between features and predictions for merging.")
    df = df_pred.merge(df_feat, on=merge_cols, how="inner")

    dealers = sorted(df[dealer_col].astype(str).unique().tolist())
    print(f"Found dealers: {dealers}")

    for dealer in dealers:
        ddf = df[df[dealer_col].astype(str) == dealer].copy()
        if ddf.empty:
            continue

        d_safe = safe_name(dealer)

        # Load the exact pipeline used in train.py for this dealer (so scaling matches)
        model_path = os.path.join(models_dir, f"pipeline_{d_safe}_k{k}.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Missing model file for dealer '{dealer}': {model_path}")

        with open(model_path, "rb") as f:
            pipeline = pickle.load(f)

        if "scaler" not in pipeline.named_steps:
            raise KeyError("Expected pipeline to have a 'scaler' step (QuantileTransformer).")

        X_raw = ddf[feature_cols].astype(float).values
        X_scaled = pipeline.named_steps["scaler"].transform(X_raw)
        labels = ddf["cluster"].astype(int).values

        # create artifacts 
        umap_png = os.path.join(outdir, f"umap_{d_safe}_k{k}.png")
        plot_umap(X_scaled, labels, dealer, umap_png)

        # Cluster summary (scaled features)
        scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)
        scaled_df["cluster"] = labels

        summary = scaled_df.groupby("cluster")[feature_cols].mean().sort_index()
        counts = scaled_df["cluster"].value_counts().sort_index()
        summary.insert(0, "count", counts.astype(int))

        summary_csv = os.path.join(outdir, f"cluster_summary_{d_safe}_k{k}.csv")
        summary.to_csv(summary_csv, index=True)

        summary_png = os.path.join(outdir, f"cluster_summary_{d_safe}_k{k}.png")
        render_table_png(summary, title=f"{dealer} Cluster Summary", outpath=summary_png, cmap_name="coolwarm")

        # Feature importance using Decision Tree to predict cluster labels from features (scaled)
        tree = DecisionTreeClassifier(random_state=42)
        tree.fit(scaled_df[feature_cols], scaled_df["cluster"])

        fi = pd.Series(tree.feature_importances_, index=feature_cols).sort_values(ascending=False)
        fi_df = fi.to_frame("Importance")

        fi_csv = os.path.join(outdir, f"feature_importance_{d_safe}_k{k}.csv")
        fi_df.to_csv(fi_csv, index=True)

        fi_png = os.path.join(outdir, f"feature_importance_{d_safe}_k{k}.png")
        render_table_png(
            fi_df,
            title=f"{dealer} Feature Importances",
            outpath=fi_png,
            cmap_name="viridis",
            value_format="{:.6f}",
        )

        # log only artifacts to the existing training run if possible 
        run_id = find_dealer_run_id(client, experiment_id, dealer, k)

        if run_id:
            with mlflow.start_run(run_id=run_id):
                mlflow.log_artifact(umap_png, artifact_path="plots")
                mlflow.log_artifact(summary_png, artifact_path="plots")
                mlflow.log_artifact(fi_png, artifact_path="plots")
                mlflow.log_artifact(summary_csv, artifact_path="tables")
                mlflow.log_artifact(fi_csv, artifact_path="tables")
        else:
            # fallback: create a viz run so you still see the visuals in MLflow
            with mlflow.start_run(run_name=f"viz_dealer={dealer}_k{k}"):
                mlflow.log_artifact(umap_png, artifact_path="plots")
                mlflow.log_artifact(summary_png, artifact_path="plots")
                mlflow.log_artifact(fi_png, artifact_path="plots")
                mlflow.log_artifact(summary_csv, artifact_path="tables")
                mlflow.log_artifact(fi_csv, artifact_path="tables")

        print(f"Logged visuals for dealer='{dealer}'")

    print("\nDone. Open MLflow -> dealer run -> Artifacts -> plots/ and tables/.")


if __name__ == "__main__":
    main()
