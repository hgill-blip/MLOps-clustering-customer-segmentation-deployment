.PHONY: venv preprocess feature_engineering train train-mlflow tune promote clustering_visuals tests api mlflow-ui dvc-push dvc-pull all check clean clean-all \
docker-build docker-run docker-stop docker-rm docker-logs docker-shell docker-rebuild \
mlflow-docker-build mlflow-docker-run mlflow-docker-stop mlflow-docker-rm mlflow-docker-logs \
docker-compose-up docker-compose-down docker-compose-logs api-logs mlflow-logs docker-compose-train docker-compose-tune \
deploy

# ------------------------------------------------------------------
# Variables
# ------------------------------------------------------------------

VENV_PYTHON = .venv/bin/python
VENV_PIP = .venv/bin/pip
VENV_DVC = .venv/bin/dvc
VENV_MLFLOW = .venv/bin/mlflow

API_IMAGE = goauto-api
API_CONTAINER = goauto-api
API_PORT = 5000

MLFLOW_IMAGE = goauto-mlflow
MLFLOW_CONTAINER = goauto-mlflow
MLFLOW_PORT = 5001

# ------------------------------------------------------------------
# Environment setup
# ------------------------------------------------------------------

venv:
	python3 -m venv .venv
	$(VENV_PIP) install --upgrade pip
	$(VENV_PIP) install -r requirements.txt

# ------------------------------------------------------------------
# Pipeline stages
# ------------------------------------------------------------------

preprocess:
	$(VENV_PYTHON) src/preprocess.py

feature_engineering:
	$(VENV_PYTHON) src/feature_engineering.py

train:
	$(VENV_PYTHON) src/train.py

train-mlflow:
	MLFLOW_TRACKING_URI=http://127.0.0.1:$(MLFLOW_PORT) $(VENV_PYTHON) src/train.py

tune:
	$(VENV_PYTHON) src/tune.py --config config/default.yaml

promote:
	$(VENV_PYTHON) src/promote_models.py --config config/default.yaml

clustering_visuals:
	$(VENV_PYTHON) src/clustering_visuals.py --config config/default.yaml

# ------------------------------------------------------------------
# Testing and serving
# ------------------------------------------------------------------

tests:
	$(VENV_PYTHON) -m pytest tests/test_api.py -v

api:
	$(VENV_PYTHON) src/app.py

mlflow-ui:
	$(VENV_MLFLOW) ui --backend-store-uri mlruns

# ------------------------------------------------------------------
# DVC commands
# ------------------------------------------------------------------

dvc-push:
	$(VENV_DVC) push

dvc-pull:
	$(VENV_DVC) pull

# ------------------------------------------------------------------
# Single-container Docker commands (API only)
# ------------------------------------------------------------------

docker-build:
	docker build -t $(API_IMAGE) .

docker-run:
	docker run -p $(API_PORT):$(API_PORT) --name $(API_CONTAINER) -d $(API_IMAGE)

docker-stop:
	-docker stop $(API_CONTAINER)

docker-rm:
	-docker rm $(API_CONTAINER)

docker-logs:
	docker logs $(API_CONTAINER)

docker-shell:
	docker exec -it $(API_CONTAINER) bash

docker-rebuild:
	-docker stop $(API_CONTAINER)
	-docker rm $(API_CONTAINER)
	docker build -t $(API_IMAGE) .
	docker run -p $(API_PORT):$(API_PORT) --name $(API_CONTAINER) -d $(API_IMAGE)

# ------------------------------------------------------------------
# Manual Docker commands for MLflow container
# ------------------------------------------------------------------

mlflow-docker-build:
	docker build -f Dockerfile.mlflow -t $(MLFLOW_IMAGE) .

mlflow-docker-run:
	docker run -p $(MLFLOW_PORT):$(MLFLOW_PORT) -v $(PWD)/mlruns:/app/mlruns --name $(MLFLOW_CONTAINER) -d $(MLFLOW_IMAGE)

mlflow-docker-stop:
	-docker stop $(MLFLOW_CONTAINER)

mlflow-docker-rm:
	-docker rm $(MLFLOW_CONTAINER)

mlflow-docker-logs:
	docker logs $(MLFLOW_CONTAINER)

# ------------------------------------------------------------------
# Docker Compose commands (API + MLflow together)
# ------------------------------------------------------------------

docker-compose-up:
	docker compose up --build -d

docker-compose-down:
	docker compose down

docker-compose-logs:
	docker compose logs -f

api-logs:
	docker compose logs -f api

mlflow-logs:
	docker compose logs -f mlflow

docker-compose-train:
	docker compose run --rm api python src/train.py --config config/default.yaml 

docker-compose-tune:
	docker compose run --rm api python src/tune.py --config config/default.yaml


# ------------------------------------------------------------------
# Cloud deployment
# ------------------------------------------------------------------
DOCKER_USER = scoobydinz
IMAGE_NAME = churn-api
SERVICE_NAME = clustering-prediction-api

deploy:
	gcloud run deploy $(SERVICE_NAME) \
		--image docker.io/$(DOCKER_USER)/$(IMAGE_NAME):latest \
		--platform managed \
		--region us-central1 \
		--port 5000 \
		--allow-unauthenticated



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