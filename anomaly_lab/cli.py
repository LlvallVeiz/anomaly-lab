"""Command-line interface for anomaly-lab.

Usage examples
--------------
Generate a series with two injected spikes and save it::

    python -m anomaly_lab.cli generate --n 500 --seed 42 \\
        --anomalies 100,250 --magnitudes 8,-6 --out outputs/series.csv

Run a detector on a CSV and print the flagged indices::

    python -m anomaly_lab.cli detect --input outputs/series.csv \\
        --method zscore --threshold 3.0

Compare flags against the injected truth::

    python -m anomaly_lab.cli evaluate --input outputs/series.csv \\
        --method isolation

Save a plot::

    python -m anomaly_lab.cli plot --input outputs/series.csv \\
        --compare --out outputs/comparison.png

CSV format: columns ``t,y,is_anomaly`` where ``is_anomaly`` is 1 for
injected (ground-truth) anomalies and 0 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import sys

import numpy as np

from anomaly_lab.decompose import decompose
from anomaly_lab.detectors import iqr_detector, rolling_zscore, zscore_detector
from anomaly_lab.generator import generate_series, inject_anomalies
from anomaly_lab.isolation import IsolationForest
from anomaly_lab.metrics import precision_recall_f1
from anomaly_lab.plot import plot_comparison, plot_series


# ---------------------------------------------------------------- CSV I/O
def save_series(path: str, t, y, truth: set[int] | None = None) -> None:
    truth = truth or set()
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "y", "is_anomaly"])
        for i, (ti, yi) in enumerate(zip(t, y)):
            writer.writerow([f"{ti:g}", f"{yi:.6f}", 1 if i in truth else 0])


def load_series(path: str):
    t, y, truth = [], [], set()
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for i, row in enumerate(reader):
            t.append(float(row["t"]))
            y.append(float(row["y"]))
            if int(row.get("is_anomaly", 0)):
                truth.add(i)
    return np.array(t), np.array(y), truth


# -------------------------------------------------------------- detectors
def run_detector(y, method: str, args) -> np.ndarray:
    """Return a boolean flag mask for ``y`` using the chosen method."""
    if method == "zscore":
        mask, _ = zscore_detector(y, threshold=args.threshold)
        return mask
    if method == "iqr":
        mask, _ = iqr_detector(y, k=args.k)
        return mask
    if method == "rolling":
        mask, _ = rolling_zscore(
            y, window=args.window, threshold=args.threshold
        )
        return mask
    if method == "isolation":
        forest = IsolationForest(
            n_trees=args.trees, seed=args.seed
        ).fit(y.reshape(-1, 1))
        return forest.predict(y.reshape(-1, 1), threshold=args.score_threshold)
    raise ValueError(f"unknown method: {method}")


def _add_detector_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--method", default="zscore",
                   choices=["zscore", "iqr", "rolling", "isolation"],
                   help="detector to run (default: zscore)")
    p.add_argument("--threshold", type=float, default=3.0,
                   help="z-score threshold in sigmas (default: 3.0)")
    p.add_argument("--k", type=float, default=1.5,
                   help="IQR fence multiplier (default: 1.5)")
    p.add_argument("--window", type=int, default=24,
                   help="trailing window for rolling z-score (default: 24)")
    p.add_argument("--trees", type=int, default=100,
                   help="isolation forest trees (default: 100)")
    p.add_argument("--score-threshold", type=float, default=0.6,
                   help="isolation forest score cut-off (default: 0.6)")
    p.add_argument("--seed", type=int, default=42,
                   help="RNG seed for the isolation forest (default: 42)")


# -------------------------------------------------------------- subcommands
def cmd_generate(args) -> int:
    t, y = generate_series(
        n=args.n,
        trend=args.trend,
        seasonal_period=args.period,
        seasonal_amp=args.amp,
        noise_std=args.noise,
        seed=args.seed,
    )
    truth: set[int] = set()
    if args.anomalies:
        indices = [int(v) for v in args.anomalies.split(",") if v.strip()]
        mags = [float(v) for v in args.magnitudes.split(",") if v.strip()]
        y, truth = inject_anomalies(
            t, y, indices, mags, kind=args.kind, plateau_len=args.plateau_len
        )
    save_series(args.out, t, y, truth)
    print(f"wrote {args.out}: n={len(y)}, injected anomalies={len(truth)}")
    if truth:
        print("true anomaly indices:", sorted(truth))
    return 0


def cmd_detect(args) -> int:
    _, y, _ = load_series(args.input)
    mask = run_detector(y, args.method, args)
    idx = np.flatnonzero(mask)
    print(f"method={args.method}: flagged {len(idx)} of {len(y)} points")
    print("flagged indices:", idx.tolist())
    if args.out:
        save_series(args.out, np.arange(len(y)), y, set(int(i) for i in idx))
        print(f"flags saved to {args.out} (is_anomaly = flagged)")
    return 0


def cmd_evaluate(args) -> int:
    _, y, truth = load_series(args.input)
    mask = run_detector(y, args.method, args)
    res = precision_recall_f1(truth, mask, len(y))
    print(f"method={args.method}  n={len(y)}  true anomalies={len(truth)}")
    print(f"TP={res['tp']}  FP={res['fp']}  FN={res['fn']}  TN={res['tn']}")
    print(f"precision={res['precision']:.4f}  "
          f"recall={res['recall']:.4f}  F1={res['f1']:.4f}")
    return 0


def cmd_plot(args) -> int:
    t, y, truth = load_series(args.input)
    if args.compare:
        mask_z, _ = zscore_detector(y, threshold=args.threshold)
        forest = IsolationForest(n_trees=args.trees, seed=args.seed).fit(
            y.reshape(-1, 1)
        )
        mask_if = forest.predict(y.reshape(-1, 1),
                                 threshold=args.score_threshold)
        plot_comparison(t, y, mask_z, mask_if, path=args.out)
    else:
        mask = run_detector(y, args.method, args)
        plot_series(t, y, mask, path=args.out)
    print(f"saved plot to {args.out}")
    return 0


def cmd_decompose(args) -> int:
    _, y, _ = load_series(args.input)
    parts = decompose(y, seasonal_period=args.period)
    resid = parts["residual"]
    print(f"decomposed n={len(y)} with period={args.period}")
    print(f"trend:    min={parts['trend'].min():.3f} "
          f"max={parts['trend'].max():.3f}")
    print(f"seasonal: min={parts['seasonal'].min():.3f} "
          f"max={parts['seasonal'].max():.3f}")
    print(f"residual: std={resid.std():.3f} "
          f"max|resid|={np.abs(resid).max():.3f}")
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["t", "trend", "seasonal", "residual"])
            for i in range(len(y)):
                writer.writerow([i,
                                 f"{parts['trend'][i]:.6f}",
                                 f"{parts['seasonal'][i]:.6f}",
                                 f"{resid[i]:.6f}"])
        print(f"components saved to {args.out}")
    return 0


# ------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anomaly-lab",
        description="Anomaly detection lab: generate, detect, evaluate, plot.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="make a series + inject anomalies")
    p_gen.add_argument("--n", type=int, default=500)
    p_gen.add_argument("--trend", type=float, default=0.0)
    p_gen.add_argument("--period", type=int, default=24)
    p_gen.add_argument("--amp", type=float, default=2.0)
    p_gen.add_argument("--noise", type=float, default=0.5)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--anomalies", default="",
                       help="comma-separated indices, e.g. 100,250")
    p_gen.add_argument("--magnitudes", default="",
                       help="comma-separated shifts, e.g. 8,-6")
    p_gen.add_argument("--kind", default="point",
                       choices=["point", "contextual"])
    p_gen.add_argument("--plateau-len", type=int, default=5)
    p_gen.add_argument("--out", required=True)
    p_gen.set_defaults(func=cmd_generate)

    p_det = sub.add_parser("detect", help="run a detector on a CSV")
    p_det.add_argument("--input", required=True)
    p_det.add_argument("--out", default=None,
                       help="optional CSV with flags as is_anomaly")
    _add_detector_args(p_det)
    p_det.set_defaults(func=cmd_detect)

    p_eval = sub.add_parser("evaluate", help="score a detector vs truth")
    p_eval.add_argument("--input", required=True)
    _add_detector_args(p_eval)
    p_eval.set_defaults(func=cmd_evaluate)

    p_plot = sub.add_parser("plot", help="save a PNG plot")
    p_plot.add_argument("--input", required=True)
    p_plot.add_argument("--out", required=True)
    p_plot.add_argument("--compare", action="store_true",
                        help="z-score vs isolation forest panels")
    _add_detector_args(p_plot)
    p_plot.set_defaults(func=cmd_plot)

    p_dec = sub.add_parser("decompose", help="STL-style decomposition")
    p_dec.add_argument("--input", required=True)
    p_dec.add_argument("--period", type=int, default=24)
    p_dec.add_argument("--out", default=None)
    p_dec.set_defaults(func=cmd_decompose)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
