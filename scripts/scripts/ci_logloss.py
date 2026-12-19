"""Confidence interval for the log-loss headroom of TabPFN vs CatBoost.

Usage (Colab, after mounting Drive):
    python scripts/ci_logloss.py /content/drive/MyDrive/lfs_runs/pool/catboost_default/results.csv

Headroom = mean regret of the best fixed rule ("always TabPFN" or "always CatBoost").
For log-loss lower is better, so regret = chosen model's log-loss - best model's log-loss.
The interval resamples whole datasets (cluster bootstrap), like the main reports.
Check: the point estimate should match the diagnosis report (headroom 0.0194).
"""
import re
import sys

import numpy as np
import pandas as pd


def find_col(cols, model):
    pat = re.compile(r"log.?loss", re.I)
    hits = [c for c in cols if pat.search(c) and model in c.lower()]
    return hits[0] if len(hits) == 1 else None


def headroom(df, a, b):
    best = np.minimum(df[a], df[b])
    reg_a = (df[a] - best).mean()
    reg_b = (df[b] - best).mean()
    flip = (df[b] < df[a]).mean()  # share of scenarios where CatBoost has lower log-loss
    return min(reg_a, reg_b), reg_a, reg_b, flip


def main(path, reps=2000, seed=0):
    df = pd.read_csv(path)
    a, b = find_col(df.columns, "tfm"), find_col(df.columns, "gbdt")
    if a is None or b is None or "dataset" not in df.columns:
        print("Could not find the log-loss columns automatically.")
        print("Columns in this file:", list(df.columns))
        print("Send this list to Claude so the script can be adjusted.")
        sys.exit(1)
    h, ra, rb, flip = headroom(df, a, b)
    print(f"file: {path}")
    print(f"columns used: {a}, {b}   scenarios: {len(df)}   datasets: {df['dataset'].nunique()}")
    print(f"headroom (log-loss): {h:.4f}   regret always_tfm: {ra:.4f}   regret always_gbdt: {rb:.4f}")
    print(f"flip rate (CatBoost better): {flip:.4f}")

    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("dataset")]
    hs, fs = [], []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        boot = pd.concat([groups[i] for i in pick], ignore_index=True)
        bh, _, _, bf = headroom(boot, a, b)
        hs.append(bh)
        fs.append(bf)
    lo, hi = np.percentile(hs, [2.5, 97.5])
    flo, fhi = np.percentile(fs, [2.5, 97.5])
    print(f"95% CI headroom (resampling datasets, {reps} reps): {lo:.4f} to {hi:.4f}")
    print(f"95% CI flip rate: {flo:.4f} to {fhi:.4f}")
    print("Above the 0.01 level for the whole interval:", "YES" if lo >= 0.01 else "NO")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1])
