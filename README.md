cre[![Open in Codespaces](https://classroom.github.com/assets/launch-codespace-2972f46106e565e64193e422d61a12cf1da4916b45550586e14ef0a7c637dd04.svg)](https://classroom.github.com/open-in-codespaces?assignment_repo_id=22521315)
# MLAD-2500 — ML Deployment / Software Development (Winter 2026)
## Team: Pipeline Pirates

This repository upgrades a previous machine learning project into a more **operational, reproducible, and maintainable** ML system. The course focus is **MLOps fundamentals**: turning a “working model” into something a team can reliably run, test, reproduce, and improve.

---

## Team Members
- Navodhi Ranatunga
- Dharminder Singh
- Harlene Gill
- Sandin Dinsara Perera Galaboda Arachchilage

---

## Project Goals
- **Reproducible setup** with pinned dependencies
- **Modular pipeline** (preprocess → train → evaluate → predict)
- **Repeatable runs** using scripts + configs
- **Maintainable collaboration** via branches + pull requests
- **Versioned artifacts** (processed data + models + experiment records)

---

## Project Structure (Course Standard)

```bash
ml_project/
├── data/
│   ├── raw/               # original/raw datasets (often not committed)
│   ├── processed/         # cleaned/feature-engineered outputs
│   └── external/          # third-party/reference data
├── models/                # saved trained models (.pkl, .joblib, .pt, etc.)
├── notebooks/             # exploration and demos (Jupyter/Colab)
├── src/
│   ├── preprocess.py      # preprocessing logic
│   ├── train.py           # training entrypoint
│   ├── evaluate.py        # evaluation entrypoint
│   ├── predict.py         # prediction/inference entrypoint
│   └── utils/             # helper functions/classes
├── configs/               # YAML/JSON configs (params, paths, hyperparams)
├── docs/                  # documentation (optional extra docs)
├── experiments/           # experiment notes/records (optional but recommended)
├── logs/                  # run logs (optional but recommended)
├── requirements.txt
├── Makefile
└── .gitignore             
