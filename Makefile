# Makefile
# --------
#
# Purpose
# -------
# Provide simple command shortcuts for the main project workflow.
#
# What this file does
# -------------------
# This Makefile helps the team run common tasks consistently, including:
# - creating the virtual environment
# - running pipeline stages
# - launching the API
# - running tests
# - launching MLflow
# - using DVC commands
#
# Why this file exists
# --------------------
# A Makefile gives the team one shared set of commands so everyone can run
# the project in a consistent way without memorizing long terminal commands.

.PHONY: venv preprocess feature_engineering train tune promote clustering_visuals tests api mlflow-ui dvc-push dvc-pull all clean clean-all

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------

# Create a local virtual environment and install dependencies
venv:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

# ------------------------------------------------------------------
# Pipeline stages
# ------------------------------------------------------------------

# Step 1: Clean the raw dataset
preprocess:
	.venv/bin/python src/preprocess.py

# Step 2: Build engineered clustering features
feature_engineering:
	.venv/bin/python src/feature_engineering.py

# Step 3: Train dealer-specific clustering models
train:
	.venv/bin/python src/train.py

# Step 4: Tune candidate k values
tune:
	.venv/bin/python src/tune.py --config config/default.yaml

# Step 5: Promote selected tuning results into deployment versions
promote:
	.venv/bin/python src/promote_models.py --config config/default.yaml

# Step 6: Generate visual interpretation artifacts for promoted models
clustering_visuals:
	.venv/bin/python src/clustering_visuals.py --config config/default.yaml

# ------------------------------------------------------------------
# Testing and serving
# ------------------------------------------------------------------

# Run API tests
tests:
	.venv/bin/python -m pytest tests/test_api.py -v

# Launch the Flask API
api:
	.venv/bin/python src/app.py

# Launch MLflow UI
mlflow-ui:
	.venv/bin/mlflow ui --backend-store-uri mlruns

# ------------------------------------------------------------------
# DVC commands
# ------------------------------------------------------------------

# Push tracked data/artifacts to remote storage
dvc-push:
	.venv/bin/dvc push

# Pull tracked data/artifacts from remote storage
dvc-pull:
	.venv/bin/dvc pull

# ------------------------------------------------------------------
# End-to-end workflows
# ------------------------------------------------------------------

# Full deployment-oriented workflow
all:
	.venv/bin/python src/preprocess.py
	.venv/bin/python src/feature_engineering.py
	.venv/bin/python src/tune.py --config config/default.yaml
	.venv/bin/python src/promote_models.py --config config/default.yaml
	.venv/bin/python src/clustering_visuals.py --config config/default.yaml

# ------------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------------

.PHONY: clean clean-all

# Remove generated caches and pipeline artifacts, but keep the venv
clean:
	rm -rf __pycache__
	rm -rf .pytest_cache
	rm -rf mlruns
	rm -rf outputs
	rm -rf models/v*
	rm -f models/*.pkl
	rm -f models/registry.csv
	rm -f data/processed/*.csv
	rm -f data/features/*.csv

# Remove everything, including the virtual environment
clean-all: clean
	rm -rf .venv