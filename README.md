[![Open in Codespaces](https://classroom.github.com/assets/launch-codespace-2972f46106e565e64193e422d61a12cf1da4916b45550586e14ef0a7c637dd04.svg)](https://classroom.github.com/open-in-codespaces?assignment_repo_id=22521315)
# MLAD-2500 : ML Deployment/Software Dev (Winter 2026)
## Team Name : Pipeline Pirates
## Team Members
Navodhi Ranatunga

Dharminder Singh

Harlene Gill

Sandin Dinsara Perera Galaboda Arachchilage

## Project Overview

This repository takes a previous machine learning project and upgrades it into a more **operational, reproducible, and maintainable** ML system. The purpose is to introduce our team to **MLOps** by turning a “working model” into a project that is easier to **run, test, reproduce, and improve** as a team.

### What “operationalize” means in this project

We will refactor and structure the original ML work so it can be executed consistently and collaboratively:

- **Reproducible setup**: clear dependencies (`requirements.txt`) and clean repo hygiene (`.gitignore`).
- **Modular codebase**: move logic out of notebooks into reusable Python modules (data loading, preprocessing, training, evaluation).
- **Repeatable runs**: introduce command-based workflows (later: a `Makefile`) so training/evaluation runs the same way every time.
- **Quality and reliability**: add basic checks and tests so changes don’t silently break the pipeline.
- **MLOps fundamentals**: practice an end-to-end workflow (data → train → evaluate → package), with clear documentation and versioned artifacts.

### High-level goals

- Make the ML project **easy for any teammate to set up and run**
- Reduce manual steps and “works on my machine” issues
- Build a foundation that can later support **automation and deployment** as the labs progress
