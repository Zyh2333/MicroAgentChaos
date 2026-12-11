"""Birch-based KPI anomaly detection adapted from MicroCERCA_release (Apache-2.0)."""
import numpy as np
from sklearn.cluster import Birch
from sklearn.metrics.pairwise import pairwise_distances

from .telemetry import normalize_series


def anomalous_timestamps(series, threshold):
    if series.empty:
        return []
    smoothed = normalize_series(series).rolling(window=6, min_periods=1).mean()
    readings = smoothed.fillna(-1).to_numpy().reshape(-1, 1)
    detector = Birch(branching_factor=50, n_clusters=None, threshold=threshold)
    detector.fit(readings)
    if np.unique(detector.labels_).size <= 1:
        return []
    centroid = readings.mean(axis=0, keepdims=True)
    distances = pairwise_distances(readings, centroid).ravel()
    return [int(series.index[i]) for i in np.argsort(distances)[-6:]]


def detect_anomalies(metrics, threshold):
    """Run the upstream detector on the five KPI families in one window."""
    anomalies = {}
    for name, frame in metrics.items():
        for column, series in frame.items():
            if name == "instance":
                node = column.rsplit("_", 1)[0]
                series = series[series != -1]
            else:
                if any(ignored in column for ignored in ("Unnamed", "node", "tcp")):
                    continue
                if name in ("call", "latency") and any(mask in column for mask in ("p50", "p99")):
                    continue
                node = column.split("&", 1)[0] if name in ("call", "latency") else column
                if name == "call":
                    _, _, node = node.partition("_")
            if not node or node == "istio-ingressgateway":
                continue
            timestamps = anomalous_timestamps(series, threshold)
            if timestamps:
                anomalies.setdefault(node, []).extend(timestamps)
    return anomalies
