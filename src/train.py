import numpy as np
import pandas as pd
from utils.config import load_config

# Preprocessing & clustering
from sklearn.preprocessing import QuantileTransformer
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score, adjusted_rand_score
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier

# add code to scale and model per dealer; need args for which dealers, k value etc
