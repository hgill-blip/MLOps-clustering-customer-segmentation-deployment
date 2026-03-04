import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from train import build_pipeline, compute_metrics


def test_build_pipeline_has_expected_steps():
    #make sure the pipeline includes both the scaler and the kmeans model
    pipeline = build_pipeline(k=3, random_state=42)

    assert "scaler" in pipeline.named_steps
    assert "kmeans" in pipeline.named_steps


def test_pipeline_fit_predict_runs():
    #create random numeric data and check that clustering runs without errors
    X = np.random.rand(15, 4)

    pipeline = build_pipeline(k=2, random_state=42)
    labels = pipeline.fit_predict(X)

    #number of labels should match number of rows
    assert len(labels) == 15

    #labels should only contain valid cluster ids (0 or 1 since k=2)
    assert set(labels).issubset({0, 1})


def test_compute_metrics_returns_expected_keys():
    #verify that compute_metrics returns all expected clustering metrics
    X = np.random.rand(20, 3)

    pipeline = build_pipeline(k=2, random_state=42)
    labels = pipeline.fit_predict(X)

    X_scaled = pipeline.named_steps["scaler"].transform(X)
    metrics = compute_metrics(X_scaled, labels)

    #check that all main metrics are present
    assert "silhouette" in metrics
    assert "calinski_harabasz" in metrics
    assert "davies_bouldin" in metrics


def test_compute_metrics_handles_single_cluster():
    #if k=1 silhouette score should not crash and should still return a key
    X = np.random.rand(10, 2)

    pipeline = build_pipeline(k=1, random_state=42)
    labels = pipeline.fit_predict(X)

    X_scaled = pipeline.named_steps["scaler"].transform(X)
    metrics = compute_metrics(X_scaled, labels)

    #just confirm the silhouette key exists even if value is nan
    assert "silhouette" in metrics
