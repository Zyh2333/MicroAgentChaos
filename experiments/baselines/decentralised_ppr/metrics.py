"""Extract the anomaly counts used by the source attribute graph."""

from functools import lru_cache
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import Birch
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler


# Inclusive, zero-based observation window from the source AD notebook.
ANOMALY_START = 79
ANOMALY_END = 138


@lru_cache(maxsize=4096)
def _is_anomalous(series: bytes) -> bool:
    values = np.frombuffer(series, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size < 2 or finite.min() == finite.max():
        return False
    imputed = np.where(np.isfinite(values), values, finite.mean())
    scaled = StandardScaler().fit_transform(imputed[:, None])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Number of subclusters found", ConvergenceWarning)
        labels = Birch(threshold=0.5, n_clusters=2).fit_predict(scaled)
    clusters, counts = np.unique(labels, return_counts=True)
    if len(clusters) < 2:
        return False
    minority = labels == clusters[counts.argmin()]
    return bool(2 * minority[ANOMALY_START : ANOMALY_END + 1].sum() > minority.sum())


def read_metrics(path):
    if not path.is_file():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if "timestamp" in frame:
        frame = frame.sort_values("timestamp", kind="stable").drop(columns="timestamp")
    return frame


def anomalous_columns(frame):
    if len(frame) <= ANOMALY_START:
        return []
    detected = []
    for column in frame.columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
        if _is_anomalous(values.tobytes()):
            detected.append(column)
    return detected
