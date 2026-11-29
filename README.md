# anomaly-lab

An anomaly-detection lab built **from scratch** in Python: synthetic
time-series generation, classical statistical detectors, an
STL-style seasonal decomposition, and an isolation forest implemented
without scikit-learn — plus precision/recall/F1 evaluation against
known injected anomalies, matplotlib plots, and a CLI that ties it all
together.

## What it does

1. **Generate** a synthetic series (trend + seasonality + Gaussian
   noise, seeded RNG) and inject ground-truth anomalies — single-point
   spikes or contextual plateaus.
2. **Detect** anomalies with four methods: global z-score, Tukey IQR
   fence, rolling (trailing-window) z-score, and an isolation forest
   written from scratch.
3. **Decompose** a series into trend / seasonal / residual with a
   classical moving-average decomposition.
4. **Evaluate** any detector against the injected truth
   (precision / recall / F1, TP/FP/FN/TN).
5. **Plot** the series with flagged anomalies, or a side-by-side
   comparison of two detectors.

## Install & run

```bash
pip install -r requirements.txt   # numpy 1.26.4, matplotlib 3.6.3
python -m unittest discover -s tests -v   # run the test suite
```

Python 3.12, numpy and matplotlib only — no scikit-learn, no other
dependencies.

## CLI

```bash
# 1. Generate a series with two injected spikes
python -m anomaly_lab.cli generate --n 500 --seed 42 \
    --anomalies 100,250 --magnitudes 8,-6 --out outputs/series.csv

# 2. Detect anomalies (zscore | iqr | rolling | isolation)
python -m anomaly_lab.cli detect --input outputs/series.csv \
    --method zscore --threshold 3.0

# 3. Evaluate the detector against the injected truth
python -m anomaly_lab.cli evaluate --input outputs/series.csv \
    --method isolation

# 4. Plot: series with flags, or z-score vs isolation forest
python -m anomaly_lab.cli plot --input outputs/series.csv \
    --compare --out outputs/comparison.png

# 5. Decompose into trend / seasonal / residual
python -m anomaly_lab.cli decompose --input outputs/series.csv \
    --period 24 --out outputs/components.csv
```

CSV format: `t,y,is_anomaly` (`is_anomaly` is 1 at injected truth).

## The math

### Synthetic series

```
y[t] = base + trend*t + seasonal_amp * sin(2*pi*t / seasonal_period)
       + noise[t],   noise[t] ~ N(0, noise_std^2)
```

### z-score detector

```
z = |y - mean(y)| / std(y)      flag if z > threshold (default 3)
```

The rolling variant replaces the global mean/std with the mean/std of
the trailing window of previous points, so it adapts to drift; the
point itself is excluded from its own baseline.

### IQR fence (Tukey)

```
Q1, Q3 = 25th / 75th percentiles,  IQR = Q3 - Q1
flag if y < Q1 - k*IQR  or  y > Q3 + k*IQR     (k = 1.5 by default)
```

Quartiles are barely moved by a few outliers, so the fence is robust to
the anomalies it is trying to find.

### Seasonal decomposition (classical, STL-style)

- **Trend**: centred moving average with window = seasonal period
  (adjusted to odd for symmetry). Averaging over exactly one period
  cancels the seasonal component. A symmetric moving average of a
  straight line is the line itself, so a pure linear trend is recovered
  exactly in the interior.
- **Seasonal**: for each phase, the mean of `y - trend` over all points
  with that phase, centred so the pattern sums to zero over one period.
- **Residual**: `y - trend - seasonal` — where anomalies live once
  trend and seasonality are removed.

### Isolation forest (Liu, Ting & Zhou 2008)

Each tree is built by recursively picking a random feature and a random
split value between that feature's min and max on a random subsample.
Anomalies are isolated in few splits; normal points need many. With
`h(x)` the path length of `x` and `n` the subsample size, the average
path length of an unsuccessful binary-search-tree search is

```
c(n) = 2*H(n-1) - 2*(n-1)/n,     H(i) = 1 + 1/2 + ... + 1/i
```

and the anomaly score is

```
s(x, n) = 2^(-E[h(x)] / c(n))
```

`s` is close to 1 for clear anomalies, ~0.5 for points with no distinct
signal, and close to 0 for points deep inside clusters. Defaults:
100 trees, subsample 256, `max_depth = ceil(log2(subsample))`.

### Evaluation metrics

```
precision = TP / (TP + FP)      recall = TP / (TP + FN)
F1 = 2 * P * R / (P + R)
```

Edge cases: no predictions → precision = 0; no true anomalies →
recall = 0; P + R = 0 → F1 = 0.

## What was implemented

| Module | Contents |
|---|---|
| `anomaly_lab/generator.py` | `generate_series`, `inject_anomalies` (point / contextual) |
| `anomaly_lab/detectors.py` | `zscore_detector`, `iqr_detector`, `rolling_zscore` |
| `anomaly_lab/decompose.py` | `decompose` → trend / seasonal / residual |
| `anomaly_lab/isolation.py` | `IsolationForest`, `c_factor`, `harmonic_number` |
| `anomaly_lab/metrics.py` | `confusion`, `precision_recall_f1` |
| `anomaly_lab/plot.py` | `plot_series`, `plot_comparison` (Agg backend) |
| `anomaly_lab/cli.py` | `generate`, `detect`, `evaluate`, `plot`, `decompose` |

Tests (`tests/test_anomaly_lab.py`, stdlib `unittest`): z-score flags a
known 10σ spike; IQR bounds on a known distribution; isolation forest
scores a clear outlier above inliers; metrics on perfect/empty/partial
cases; decomposition recovers a pure linear trend and a pure sine
(correlation > 0.95); generator determinism and injection correctness;
CLI smoke tests (`generate` + `detect` + `evaluate` + `plot` +
`decompose`) via subprocess.

## Project layout

```
anomaly-lab/
├── anomaly_lab/          # package (generator, detectors, decompose,
│                         # isolation, metrics, plot, cli)
├── tests/
│   └── test_anomaly_lab.py
├── README.md
├── requirements.txt
└── .gitignore
```
