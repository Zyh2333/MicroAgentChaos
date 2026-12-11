"""Offline defaults from WDCloudEdge/MicroCERCA_release (Apache-2.0)."""
from enum import Enum


class RnnType(Enum):
    LSTM = "lstm"
    GRU = "gru"


TIME_WINDOW = 15 * 60
STEP = 5
ANOMALY_THRESHOLD = 0.07
MAX_EPOCHS = 1000
MIN_EPOCH = 10
PATIENCE = 5
DELTA = 1e-5
