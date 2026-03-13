[![Open in Codespaces](https://classroom.github.com/assets/launch-codespace-2972f46106e565e64193e422d61a12cf1da4916b45550586e14ef0a7c637dd04.svg)](https://classroom.github.com/open-in-codespaces?assignment_repo_id=22521315)

# MLAD-2500 — ML Deployment / Software Development (Winter 2026)
## Team: Pipeline Pirates

This repository extends a previous machine learning project into a more operational, reproducible, and maintainable ML system. The main course objective is to apply MLOps and software development practices so that a team can run, test, reproduce, and improve the project more reliably.

---

## Team Members

- Navodhi Ranatunga
- Dharminder Singh
- Harlene Gill
- Sandin Dinsara Perera Galaboda Arachchilage

---

## Project Overview

This project is organized as a modular machine learning pipeline for clustering and segmentation work. The repository separates preprocessing, feature engineering, training, tuning, visualization, configuration, testing, and local API serving into clear components.

The goal is not only to produce model outputs, but also to make the workflow easier to understand, reproduce, validate, and maintain as a team.

---

## Project Goals

- Create a reproducible setup with pinned dependencies
- Organize the workflow into modular pipeline stages
- Support repeatable runs using scripts and configuration files
- Improve maintainability through team-based version control practices
- Track project artifacts and data-related changes
- Add basic local API functionality
- Add automated tests for core project components

---

## Repository Structure (last update: March 12 2026)

```bash
.
├── .dvc/
├── config/
│   ├── .gitkeep
│   └── default.yaml
├── data/
│   ├── external/
│   ├── features/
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
├── notebooks/
│   ├── GO_AUTO_EDA.ipynb
│   ├── GO_AUTO_ML.ipynb
│   └── YMCA_MODEL_final_sectioned.ipynb
├── src/
│   ├── utils/
│   │   ├── .gitkeep
│   │   └── config.py
│   ├── app.py
│   ├── clustering_visuals.py
│   ├── feature_engineering.py
│   ├── preprocess.py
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
├── Makefile
├── pytest.ini
├── README.md
└── requirements.txt
```

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd <your-repository-folder>
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

```bash
python -m venv .venv
source .venv/bin/activate


pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

- Run preprocessing

```bash
python src/preprocess.py
```

- Run feature engineering

```bash
python src/feature_engineering.py
```

- Run training

```bash
python src/train.py
```

- Run tuning

```bash
python src/tune.py
```

- Generate clustering visuals

```bash
python src/clustering_visuals.py
```

- Running the API

Start the API locally with:

```bash
make api
```

The server starts on:

http://127.0.0.1:5000


## Testing

- Testing

This project uses pytest for automated testing.

- Run all tests

```bash
python -m pytest -v
```

= Run one test file

```bash
python -m pytest tests/test_api.py -v
```

- Run one specific test

```bash
python -m pytest tests/test_api.py::test_health -v
```