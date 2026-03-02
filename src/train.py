"""
train.py — Train per-dealer clustering pipelines, save them, and log runs to MLflow.
"""
import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from utils.config import load_config
