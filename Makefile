.PHONY: venv preprocess feature_engineering train tune promote clustering_visuals tests api mlflow-ui dvc-push dvc-pull all check clean clean-all

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------

venv:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

# ------------------------------------------------------------------
# Pipeline stages
# ------------------------------------------------------------------

preprocess:
	.venv/bin/python src/preprocess.py

feature_engineering:
	.venv/bin/python src/feature_engineering.py

train:
	.venv/bin/python src/train.py

tune:
	.venv/bin/python src/tune.py --config config/default.yaml

promote:
	.venv/bin/python src/promote_models.py --config config/default.yaml

clustering_visuals:
	.venv/bin/python src/clustering_visuals.py --config config/default.yaml

# ------------------------------------------------------------------
# Testing and serving
# ------------------------------------------------------------------

tests:
	.venv/bin/python -m pytest tests/test_api.py -v

api:
	.venv/bin/python src/app.py

mlflow-ui:
	.venv/bin/mlflow ui --backend-store-uri mlruns

# ------------------------------------------------------------------
# DVC commands
# ------------------------------------------------------------------

dvc-push:
	.venv/bin/dvc push

dvc-pull:
	.venv/bin/dvc pull

# ------------------------------------------------------------------
# End-to-end workflows
# ------------------------------------------------------------------

all: preprocess feature_engineering train tune promote clustering_visuals

check: all tests

# ------------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------------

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

clean-all: clean
	rm -rf .venv