[![Open in Codespaces](https://classroom.github.com/assets/launch-codespace-2972f46106e565e64193e422d61a12cf1da4916b45550586e14ef0a7c637dd04.svg)](https://classroom.github.com/open-in-codespaces?assignment_repo_id=22521315)

# MLAD-2500 — ML Deployment / Software Development (Winter 2026)
## Team: Pipeline Pirates

This repository extends a previous machine learning project into a more operational, reproducible, and maintainable ML system. The project applies MLOps and software development practices so that a team can run, test, reproduce, interpret, and serve a clustering workflow more reliably.

The main business problem we are trying to solve is using unsupervised clustoring to identify loyalty driven car dealership performance over 7 dealerships. Our team substituted the clients data with a dummy datset to honor the privacy requirments.

---

# Team Members

- Navodhi Ranatunga
- Dharminder Singh
- Harlene Gill
- Sandin Dinsara Perera Galaboda Arachchilage

---

# Project Overview

This project is organized as a modular machine learning pipeline for dealer-specific customer clustering and segmentation.

The repository separates the workflow into clear stages:
- preprocessing
- feature engineering
- model training
- hyperparameter tuning
- deployment version promotion
- clustering interpretation
- configuration management
- automated testing
- local API serving

The goal is not only to produce model outputs, but also to make the workflow easier to understand, reproduce, validate, deploy, and maintain as a team.

---

# Project Goals

- Create a reproducible setup with pinned dependencies
- Organize the workflow into modular pipeline stages
- Support repeatable runs using scripts, config files, and a Makefile
- Improve maintainability through team-based version control practices
- Track model artifacts and experiment metadata
- Package promoted models into versioned deployment folders
- Serve promoted models through a local Flask API
- Add automated tests for the API and core project components

---

# Key Project Updates

| Update | Description |
|---|---|
| Modular workflow | The project is now structured into preprocessing, feature engineering, training, tuning, promotion, visualization, and serving stages. |
| Versioned deployment | Promoted models are packaged into version folders such as `models/v1/` and `models/v2/`. |
| API improvements | The Flask API now includes `/health`, `/info`, `/v1/predict`, `/v2/predict`, batch support, and Swagger docs. |
| Testing | API behavior is validated with `pytest`. |
| Reproducibility | Shared configuration, pinned dependencies, and Makefile commands make the workflow easier to rerun consistently. |

---

# Project Workflow

The project is designed as a staged pipeline:

1. **Preprocessing**
   - Clean the raw source dataset
   - Standardize key fields such as dates, costs, and makes

2. **Feature Engineering**
   - Build customer/VIN-owner clustering features from cleaned service records

3. **Training**
   - Train dealer-specific clustering pipelines

4. **Tuning**
   - Compare candidate values of `k` across dealers

5. **Promotion**
   - Select one tuning result and package it into deployment versions such as `v1` and `v2`

6. **Visualization**
   - Generate interpretation artifacts for promoted clustering models

7. **Serving**
   - Load promoted deployment versions into a Flask API and serve cluster predictions

---

# Repository Structure

```bash
.
├── .dvc/
├── config/
│   ├── .gitkeep
│   └── default.yaml
├── data/
│   ├── external/
│   ├── features/
│   ├── processed/
│   ├── raw/
│   ├── .gitignore
│   ├── processed.dvc
│   └── raw.dvc
├── docs/
│   └── .gitkeep
├── experiments/
│   └── .gitkeep
├── logs/
│   └── .gitkeep
├── models/
│   └── .gitkeep
├── monitoring/
│   ├── grafana/
│   │   ├── dashboards/
│   │   │   ├── api-dashboard.json
│   │   └── training-dashboard.json
│   │   └── provisioning/
│   │       ├── dashboards/
│   │       │   └── dashboards.yml
│   │       └── datasources/
│   │           └── prometheus.yml
│   ├── rules/
│   │   └── ml_alerts.yml
│   └── prometheus.yml
├── notebooks/
│   ├── GO_AUTO_EDA.ipynb
│   ├── GO_AUTO_ML.ipynb
│   └── YMCA_MODEL_final_sectioned.ipynb
├── outputs/
│   ├── predictions/
│   └── tuning/
├── src/
│   ├── utils/
│   │   ├── .gitkeep
│   │   ├── config.py
│   │   └── monitoring.py
│   ├── app.py
│   ├── clustering_visuals.py
│   ├── feature_engineering.py
│   ├── preprocess.py
│   ├── promote_models.py
│   ├── train.py
│   └── tune.py
├── tests/
│   ├── test_api.py
│   ├── test_config.py
│   ├── test_feature_engineering.py
│   ├── test_preprocess.py
│   └── test_train.py
├── .dvcignore
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── Dockerfile.mlflow
├── Makefile
├── Makefile.win
├── pytest.ini
├── README.md
└── requirements.txt

```

## Setup

### 1. Clone the repository (skip if using Codespaces)

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate

```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure DVC Remote (Dagshub)

- First, verify the remote name:
```bash
dvc remote list
```

- Then configure credentials (replace with your keys):
```bash
dvc remote modify origin access_key_id <your-access-key>
dvc remote modify origin secret_access_key <your-secret-key>
```

### 5. Pull data using DVC

```bash
make dvc-pull
```

## Running the Project

### 1. Run the full pipeline

```bash
make all
```

- This will:
   -preprocess data
   - generate features
   - train models
   - promote models into deployment versions


### 2. Run individually (Optional)

```bash
make preprocess
make feature_engineering
make train
make tune
make promote
make clustering_visuals
```

### 3. Run the API

```bash
make api
```

The API will be available at:

* **Local environment:**
  http://127.0.0.1:5000

* **GitHub Codespaces:**
  Use the forwarded URL shown in the Ports tab, for example:
  https://<your-codespace-name>-5000.app.github.dev

Swagger documentation:

* Local: http://127.0.0.1:5000/apidocs/
* Codespaces: https://<your-codespace-name>-5000.app.github.dev/apidocs/


### 4. Run tests

```bash
make tests
```

## Docker
This project can also be run using Docker for a portable and reproducible API setup.

The Docker image packages the Flask API, dependencies, and promoted model artifacts so the service can run consistently across environments. 

Note: Run your experiment first to train model before running docker container. 

### Docker image url

Docker Hub Images:
- https://hub.docker.com/r/scoobydinz/churn-api
- https://hub.docker.com/r/scoobydinz/churn-mlflow

### 1. Build the docker image 
```bash
docker build -t goauto-api .
```

### 2. Run Docker container
```bash
docker run -p 5000:5000 --name goauto-api -d goauto-api
```

### 3. Check running container
```bash
docker ps
```

### 4. View container logs
```bash
docker logs goauto-api
```

### 5. Train model 
```bash
docker compose run --rm api python src/train.py --config config/default.yaml 
```

### 6. Stop/remove docker container
```bash
docker stop goauto-api
docker rm goauto-api
```

## Deployment (Google Cloud)
This project is deployed on Google Cloud Platform. Specififcally, on a Google Cloud Run - a serverless container built ontop of Kubernetes. Cloud Run takes a Docker image, runs it, and gives back a URL (there is no need for servers, nor SSL certificates). When the traffic to the url stops, the container shuts down eveything so you aren't charged for usage in the cloud. 

Cloud run service link (ie. live API): https://clustering-prediction-api-860550709582.us-central1.run.app
Note: you can attach the endpoints just as you did with the flask api url. 

### 1. Deploy the API to Google Cloud Run
```bash
# can use 
make deploy

# or this if above doesn't work - note: test this out 
DOCKER_USER=scoobydinz make deploy
```

## Continuous Integration (CI) & Continuous Delivery (CD)
This project uses GitHub Actions to automate testing (CI) and deployment (CD) to Google Cloud Run.
- Deployment is triggered on push to main 
- Tests must pass before deplyoment
- No manual Google Cloud Platform (GCP) commands needed

CI workflow is defined in 
```bash
.github/workflows/ci.yml
```
Runs automatically on:
- every push to main
- every pull request

What CI does:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pytest
```
- Installs dependencies
- runs all unit tests
- fails if any test fails 
- pull requests trigger CI 

This ensures the code can be merged. 

CD Workflows defined in
The workflow is defined in 
```bash
.github/workflows/deploy.yml
```
runs only when code pushed to main.

Pipeline flow:
1. Run tests
2. Build Docker image
3. Push to Google Artifcat Registry 
4. Deploy to Google Cloud Run 



## Endpoint Table

| Endpoint | Method | Purpose | Input | Output |
|---|---|---|---|---|
| `/health` | `GET` | Confirm the API is running and show how many dealer models were loaded per version | None | JSON status response with loaded version counts |
| `/info` | `GET` | Describe the API contract, available endpoints, required input format, and example payload | None | JSON metadata about the API |
| `/v1/predict` | `POST` | Generate a cluster prediction using promoted models from `models/v1/` | Single JSON object or list of JSON objects | JSON prediction response or list of responses |
| `/v2/predict` | `POST` | Generate a cluster prediction using promoted models from `models/v2/` | Single JSON object or list of JSON objects | JSON prediction response or list of responses |
| `/apidocs/` | `GET` | Open Swagger UI generated by Flasgger | None | Interactive API documentation in the browser |

## Monitoring and Observability

This project includes monitoring for both the deployed API and the clustering training workflow.

### API Monitoring
The Flask API exposes Prometheus metrics at `/metrics`.

These metrics include:
- generic HTTP request metrics
- prediction request counts
- prediction latency
- active models loaded

Prometheus scrapes the API metrics endpoint, and Grafana is used to visualize the metrics through dashboards.

### Training Monitoring
A standalone training monitoring module is provided in `src/utils/monitoring.py`.

It is designed to expose clustering training metrics such as:
- dealer models trained total
- training duration
- clustering silhouette score
- clustering Calinski-Harabasz score
- clustering Davies-Bouldin index
- CPU usage
- memory usage

Prometheus is also configured with a training scrape target on port `8002`.

Note: the training target will only become active when the training monitoring server is started during a training run.

### Monitoring Services
The monitoring stack includes:
- API service
- MLflow
- Prometheus
- Grafana

### Docker Compose Monitoring Stack

The project also supports a local monitoring stack through Docker Compose.

Exposed local services:
- API: `http://localhost:5000`
- MLflow: `http://localhost:5001`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`