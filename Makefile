.PHONY: venv preprocess feature_engineering train clustering_visuals tests mlflow-ui clean dvc-push dvc-pull tune all

# Create virtual environment and install dependencies
venv:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

# Run individual pipeline steps
preprocess:
	.venv/bin/python src/preprocess.py

feature_engineering:
	.venv/bin/python src/feature_engineering.py

train:
	.venv/bin/python src/train.py

clustering_visuals:
	.venv/bin/python src/clustering_visuals.py

tune:
	.venv/bin/python src/tune.py --config config/default.yaml

# Run tests
tests:
	.venv/bin/python -m pytest tests/

# Run full pipeline
all:
	.venv/bin/python src/preprocess.py
	.venv/bin/python src/feature_engineering.py
	.venv/bin/python src/train.py
	.venv/bin/python src/clustering_visuals.py

# Launch MLflow UI
mlflow-ui:
	.venv/bin/mlflow ui --backend-store-uri mlruns

# DVC commands
dvc-push:
	.venv/bin/dvc push

dvc-pull:
	.venv/bin/dvc pull

# Run Flask API server
api:
	.venv/bin/python src/app.py

# Delete the virtual environment
clean:
	rm -rf .venv

.PHONY: clean-all

clean-all:
	rm -rf .venv __pycache__ .pytest_cache mlruns outputs models/*.pkl data/processed/*.csv data/features/*.csvve
