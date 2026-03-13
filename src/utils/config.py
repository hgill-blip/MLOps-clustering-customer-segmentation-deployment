"""
src/utils/config.py
-------------------

Purpose
-------
Load the project's YAML configuration file and return it as a Python dictionary.

What this module does
---------------------
This module provides one shared helper function, `load_config()`, which reads
a YAML file and converts its contents into a nested Python dictionary.

That dictionary is then used across the project by modules such as:
- preprocess.py
- feature_engineering.py
- train.py
- tune.py
- promote_models.py
- app.py

Why this module exists
----------------------
This project depends on many settings that may need to change over time, such as:
- file paths
- feature lists
- training parameters
- tuning settings
- MLflow settings
- deployment version settings

Keeping those values in `config/default.yaml` is better than hard-coding them
inside each Python module because it makes the project:
- easier to maintain
- easier to reuse across environments
- easier for teammates to update without editing code

How this module fits into the pipeline
--------------------------------------
This is a shared utility module rather than a pipeline stage.

It does not:
- clean data
- build features
- train models
- serve predictions

Instead, it supports all of those steps by giving them a consistent way to
read the central project configuration.

Design choice
-------------
This module is intentionally small.
Its job is not to validate every config field, but simply to:
1. locate the YAML file
2. open it safely
3. parse it with `yaml.safe_load()`
4. return the result as a dictionary

That keeps the utility easy to understand and reuse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str = "config/default.yaml") -> dict[str, Any]:
    """
    Load a YAML configuration file and return it as a dictionary.

    What this function does
    -----------------------
    This helper opens the given YAML file, parses it using `yaml.safe_load()`,
    and returns the parsed result as a Python dictionary.

    Why this matters
    ----------------
    Almost every major module in the project depends on shared configuration.
    Using one common loader helps keep the project consistent and avoids
    repeating YAML-reading logic in multiple files.

    Why `safe_load()` is used
    -------------------------
    `yaml.safe_load()` is the recommended safe parser for standard YAML files.
    It avoids the security risks associated with more permissive YAML loading
    methods.

    Parameters
    ----------
    path : str, default="config/default.yaml"
        Path to the YAML configuration file.

    Returns
    -------
    dict[str, Any]
        Parsed YAML content as a nested Python dictionary.

    Behavior notes
    --------------
    - If the YAML file is empty, this function returns an empty dictionary.
    - If the file does not exist, Python raises `FileNotFoundError`.
    - If the YAML syntax is invalid, PyYAML raises `yaml.YAMLError`.

    Raises
    ------
    FileNotFoundError
        If the configuration file cannot be found.
    yaml.YAMLError
        If the YAML file contains invalid syntax.
    """
    config_path = Path(path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config or {}