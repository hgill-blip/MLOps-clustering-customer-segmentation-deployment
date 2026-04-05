"""
monitoring.py — Prometheus metrics for clustering training processes.
"""

import os
import time
import threading
import psutil
from prometheus_client import start_http_server, Counter, Gauge


class TrainingMonitor:
    """Training monitor for clustering metrics and system usage."""

    def __init__(self, port=8002):
        self.port = port

        # Training progress
        self.models_trained = Counter(
            "dealer_models_trained_total",
            "Total dealer-specific clustering models trained",
        )
        self.training_duration = Gauge(
            "training_duration_seconds",
            "Time elapsed since training started",
        )

        # Clustering quality metrics
        self.silhouette_score = Gauge(
            "clustering_silhouette_score",
            "Silhouette score for clustering",
        )
        self.calinski_harabasz_score = Gauge(
            "clustering_calinski_harabasz_score",
            "Calinski-Harabasz score for clustering",
        )
        self.davies_bouldin_index = Gauge(
            "clustering_davies_bouldin_index",
            "Davies-Bouldin index for clustering",
        )

        # System resources
        self.cpu_usage = Gauge("training_cpu_usage_percent", "CPU usage")
        self.memory_usage = Gauge("training_memory_usage_bytes", "Memory usage (bytes)")
        self.memory_percent = Gauge("training_memory_usage_percent", "Memory %")

    def start(self):
        """Start the metrics HTTP server and resource monitoring."""
        start_http_server(self.port)
        print(f"Training metrics server started on port {self.port}")
        self._stop = threading.Event()
        threading.Thread(target=self._monitor_resources, daemon=True).start()

    def stop(self):
        self._stop.set()

    def _monitor_resources(self):
        process = psutil.Process(os.getpid())
        while not self._stop.is_set():
            self.cpu_usage.set(process.cpu_percent())
            mem = process.memory_info()
            self.memory_usage.set(mem.rss)
            self.memory_percent.set(process.memory_percent())
            time.sleep(5)

    def record_clustering_metrics(self, silhouette, calinski_harabasz, davies_bouldin):
        """Record one completed dealer-model training result."""
        self.models_trained.inc()
        self.silhouette_score.set(silhouette)
        self.calinski_harabasz_score.set(calinski_harabasz)
        self.davies_bouldin_index.set(davies_bouldin)