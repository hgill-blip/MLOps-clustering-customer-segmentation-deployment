"""
app.py
------

Flask API for the customer clustering project.

Purpose
-------
This module provides a REST API that allows the team to:

1. confirm the service is running
2. load deployment-ready clustering models from `models/v1/` and `models/v2/`
3. accept customer feature data as JSON
4. return a cluster prediction from the correct dealer-specific model

Why this exists
---------------
Training a machine learning model is only one part of deployment.
A project also needs a serving layer so another system, teammate,
or user can send data to the model and receive a prediction in a
consistent format.

This file is that serving layer.

What changed from the previous app version
------------------------------------------
Compared with the previous version of `app.py`, this module now:

1. supports two API versions:
   - `/v1/predict`
   - `/v2/predict`
2. loads models from versioned folders:
   - `models/v1/`
   - `models/v2/`
3. selects dealer-specific models within each version automatically
4. removes the need to hard-code one model filename such as `model_v1.pkl`
5. keeps the required feature list aligned with `config/default.yaml`
6. normalizes boolean-like payload fields using `map()` instead of `replace()`
   to avoid the pandas downcasting warning
7. returns version-aware prediction responses including:
   - `api_version`
   - `dealer_name`
   - `cluster`
   - `model_file`
"""

from pathlib import Path
import os
import pickle
import re

import pandas as pd
from flask import Flask, jsonify, request

try:
    from src.utils.config import load_config
except ModuleNotFoundError:
    from utils.config import load_config


# -------------------------------------------------------------------
# Flask application setup
# -------------------------------------------------------------------

app = Flask(__name__)


# -------------------------------------------------------------------
# Project paths and configuration
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

# Versioned model folders created by tune.py
VERSION_MODEL_DIRS = {
    "v1": PROJECT_ROOT / "models" / "v1",
    "v2": PROJECT_ROOT / "models" / "v2",
}

cfg = load_config(str(CONFIG_PATH))
REQUIRED_FEATURES = cfg["features"]["clustering"]


# -------------------------------------------------------------------
# Helper functions
# -------------------------------------------------------------------

def safe_name(text: str) -> str:
    """
    Convert a dealer name into the same file-safe format used in training.

    Example
    -------
    "Toyota on the Trail" -> "toyota_on_the_trail"
    """
    return str(text).strip().replace(" ", "_").lower()


def parse_model_filename(file_name: str) -> tuple[str, int] | None:
    """
    Parse a model filename of the form:

        pipeline_<dealer_safe_name>_k<k>.pkl

    Example
    -------
    pipeline_toyota_on_the_trail_k4.pkl

    Returns
    -------
    tuple[str, int] | None
        (dealer_safe_name, k) if the pattern matches, otherwise None
    """
    match = re.match(r"^pipeline_(.+)_k(\d+)\.pkl$", file_name)
    if not match:
        return None

    dealer_safe = match.group(1)
    k_value = int(match.group(2))
    return dealer_safe, k_value


def load_models_for_version(model_dir: Path) -> dict:
    """
    Load all models for one deployment version.

    Returns
    -------
    dict
        A dictionary keyed by dealer-safe name, where each value contains:
        - model: loaded pipeline object
        - file_name: the .pkl filename
        - k: number of clusters used for that model
    """
    loaded_models = {}

    if not model_dir.exists():
        print(f"Model directory not found: {model_dir}")
        return loaded_models

    for file_name in os.listdir(model_dir):
        if not file_name.endswith(".pkl"):
            continue

        parsed = parse_model_filename(file_name)
        if parsed is None:
            print(f"Skipping unrecognized model filename: {file_name}")
            continue

        dealer_safe, k_value = parsed
        model_path = model_dir / file_name

        with open(model_path, "rb") as f:
            loaded_models[dealer_safe] = {
                "model": pickle.load(f),
                "file_name": file_name,
                "k": k_value,
            }

    return loaded_models


def load_all_versioned_models() -> dict:
    """
    Load all deployment-ready models for every API version.

    Returns
    -------
    dict
        Example structure:
        {
            "v1": {
                "toyota_on_the_trail": {
                    "model": <pipeline>,
                    "file_name": "pipeline_toyota_on_the_trail_k4.pkl",
                    "k": 4
                },
                ...
            },
            "v2": {
                ...
            }
        }
    """
    all_models = {}

    for version, model_dir in VERSION_MODEL_DIRS.items():
        all_models[version] = load_models_for_version(model_dir)

    return all_models


def normalize_payload(json_data: dict) -> pd.DataFrame:
    """
    Convert the incoming JSON payload into a single-row pandas DataFrame.

    Why this is needed
    ------------------
    The trained scikit-learn pipeline expects tabular input.
    A one-row DataFrame allows the request body to be shaped like the
    data used during training.

    This function also normalizes boolean-like fields such as:
    - True / False
    - "Yes" / "No"
    - "true" / "false"
    """
    input_df = pd.DataFrame([json_data])

    boolean_map = {
        True: 1,
        False: 0,
        "true": 1,
        "false": 0,
        "True": 1,
        "False": 0,
        "yes": 1,
        "no": 0,
        "Yes": 1,
        "No": 0,
    }

    boolean_like_columns = ["make_match", "anytime_loyal"]

    for col in boolean_like_columns:
        if col in input_df.columns:
            input_df[col] = (
                input_df[col]
                .map(boolean_map)
                .fillna(input_df[col])
                .astype(float)
            )

    input_df[REQUIRED_FEATURES] = input_df[REQUIRED_FEATURES].astype(float)
    return input_df


def predict_for_version(version: str):
    """
    Shared prediction logic used by both /v1/predict and /v2/predict.

    Parameters
    ----------
    version : str
        API version, such as "v1" or "v2"
    """
    json_data = request.get_json()

    if not json_data:
        return jsonify({"error": "No input data provided"}), 400

    dealer_name = json_data.get("dealer_name")
    if not dealer_name:
        return jsonify({"error": "dealer_name is required"}), 400

    missing_features = [col for col in REQUIRED_FEATURES if col not in json_data]
    if missing_features:
        return jsonify(
            {"error": f"Missing required features: {missing_features}"}
        ), 400

    dealer_safe = safe_name(dealer_name)

    if version not in models_by_version:
        return jsonify({"error": f"Unknown API version '{version}'"}), 404

    version_models = models_by_version[version]
    if dealer_safe not in version_models:
        return jsonify(
            {
                "error": f"No model found for dealer '{dealer_name}' in {version}",
                "dealer_key": dealer_safe,
            }
        ), 404

    model_info = version_models[dealer_safe]
    model = model_info["model"]

    try:
        input_df = normalize_payload(json_data)
        X = input_df[REQUIRED_FEATURES]

        yhat = model.predict(X)
        cluster = yhat[0]
        if hasattr(cluster, "item"):
            cluster = cluster.item()

        return jsonify(
            {
                "api_version": version,
                "dealer_name": dealer_name,
                "cluster": cluster,
                "model_file": model_info["file_name"],
                "k": model_info["k"],
            }
        )

    except (ValueError, TypeError, KeyError) as e:
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# -------------------------------------------------------------------
# Load models once when the app starts
# -------------------------------------------------------------------

models_by_version = load_all_versioned_models()

print("Loaded versioned models:")
for version, version_models in models_by_version.items():
    print(f"  {version}: {len(version_models)} dealer models")


# -------------------------------------------------------------------
# API endpoints
# -------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint.

    Example response
    ----------------
    {
        "status": "ok",
        "versions_loaded": {
            "v1": 7,
            "v2": 7
        }
    }
    """
    version_counts = {
        version: len(version_models)
        for version, version_models in models_by_version.items()
    }

    return jsonify(
        {
            "status": "ok",
            "versions_loaded": version_counts,
        }
    )


@app.route("/v1/predict", methods=["POST"])
def predict_v1():
    """Prediction endpoint for API version v1."""
    return predict_for_version("v1")


@app.route("/v2/predict", methods=["POST"])
def predict_v2():
    """Prediction endpoint for API version v2."""
    return predict_for_version("v2")


# -------------------------------------------------------------------
# Run the development server
# -------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host="0.0.0.0", port=port)