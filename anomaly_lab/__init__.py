"""anomaly-lab: anomaly detection on synthetic time series, from scratch.

Pure numpy + matplotlib (no scikit-learn). The package provides:

- :mod:`anomaly_lab.generator`  -- synthetic series + injected anomalies
- :mod:`anomaly_lab.detectors`  -- z-score, IQR and rolling z-score detectors
- :mod:`anomaly_lab.decompose`  -- STL-style seasonal decomposition
- :mod:`anomaly_lab.isolation`  -- isolation forest implemented from scratch
- :mod:`anomaly_lab.metrics`    -- precision / recall / F1 vs known truth
- :mod:`anomaly_lab.plot`       -- matplotlib visualisations
- :mod:`anomaly_lab.cli`        -- command-line interface
"""

from anomaly_lab.generator import generate_series, inject_anomalies
from anomaly_lab.detectors import zscore_detector, iqr_detector, rolling_zscore
from anomaly_lab.decompose import decompose
from anomaly_lab.isolation import IsolationForest
from anomaly_lab.metrics import confusion, precision_recall_f1

__all__ = [
    "generate_series",
    "inject_anomalies",
    "zscore_detector",
    "iqr_detector",
    "rolling_zscore",
    "decompose",
    "IsolationForest",
    "confusion",
    "precision_recall_f1",
]

__version__ = "0.1.0"
