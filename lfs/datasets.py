"""Base datasets ("pools") that scenarios are carved out of.

Each loader returns (X, y): X a float array (n, d), y a 0/1 int array.

Offline pools (no downloads) are used for the local pipeline test. They are
deliberately different in character so that a smooth model and a tree model each
win on some of them:
    syn_linear      mostly linear signal
    syn_axis_rules  axis-aligned if/then rules (trees' home turf)
    syn_friedman    smooth nonlinear interactions
    syn_noisy       weak signal, label noise, many junk features
    syn_junk_feats  a few informative features hidden among many irrelevant ones
    hastie          the classic boosting benchmark (make_hastie_10_2)
    digits_even_odd real 8x8 digit images, even vs odd
    breast_cancer   real clinical data (small, easy)

Real-data loaders (`openml:<id>`) need internet access and were not run in the sandbox
(their encoding step, `encode_table`, is unit-tested).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np


def _binarize(y):
    y = np.asarray(y)
    return (y > np.median(y)).astype(int) if y.dtype.kind == "f" else y.astype(int)


@lru_cache(maxsize=None)
def load_pool(name: str):
    from sklearn import datasets as skd

    rng = np.random.default_rng(12345)  # fixed: a pool is the same on every run
    n = 6000
    if name == "syn_linear":
        X, y = skd.make_classification(
            n_samples=n, n_features=20, n_informative=8, n_redundant=4,
            flip_y=0.05, class_sep=0.8, random_state=1,
        )
    elif name == "syn_axis_rules":
        X = rng.normal(size=(n, 15))
        rule = ((X[:, 0] > 0.3) & (X[:, 1] < 0.0)) | (X[:, 2] > 1.2) | ((X[:, 3] < -0.8) & (X[:, 4] > 0.0))
        y = rule.astype(int)
        y = np.where(rng.random(n) < 0.04, 1 - y, y)  # 4% label noise
    elif name == "syn_friedman":
        X, yc = skd.make_friedman1(n_samples=n, n_features=10, noise=1.0, random_state=2)
        y = _binarize(yc)
    elif name == "syn_noisy":
        X, y = skd.make_classification(
            n_samples=n, n_features=40, n_informative=5, n_redundant=0,
            flip_y=0.2, class_sep=0.5, random_state=3,
        )
    elif name == "syn_junk_feats":
        Xi = rng.normal(size=(n, 5))
        junk = rng.normal(size=(n, 40))
        score = Xi[:, 0] * Xi[:, 1] + np.sin(2 * Xi[:, 2]) + 0.5 * Xi[:, 3] - 0.5 * Xi[:, 4] ** 2
        y = (score + 0.3 * rng.normal(size=n) > 0).astype(int)
        X = np.hstack([Xi, junk])
    elif name == "hastie":
        X, y = skd.make_hastie_10_2(n_samples=n, random_state=4)
        y = (y > 0).astype(int)
    elif name == "digits_even_odd":
        d = skd.load_digits()
        X, y = d.data, (d.target % 2).astype(int)
    elif name == "breast_cancer":
        d = skd.load_breast_cancer()
        X, y = d.data, d.target.astype(int)
    elif name.startswith("openml:"):
        X, y = _load_openml(int(name.split(":", 1)[1]))
    else:
        raise KeyError(f"unknown pool '{name}'")
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def encode_table(X_df, y_series, max_rows=60_000, seed=0):
    """Turn a pandas table into (X float array, y 0/1 array).

    Categorical/text columns become integer codes, missing values become the column median,
    and the target becomes 'not the majority class' (so a multi-class table is
    'majority vs rest'). Tables above max_rows are subsampled once, reproducibly.
    """
    import pandas as pd

    df = X_df.copy()
    for col in df.columns:
        if str(df[col].dtype) in ("category", "object", "string", "bool", "boolean"):
            df[col] = df[col].astype("category").cat.codes.replace(-1, np.nan)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.fillna(df.median(numeric_only=True)).fillna(0.0)
    target = pd.Series(np.asarray(y_series)).astype("category")
    majority = target.value_counts().idxmax()
    y = (target != majority).astype(int).to_numpy()
    X = df.to_numpy(dtype=float)
    if len(y) > max_rows:
        keep = np.random.default_rng(seed).choice(len(y), max_rows, replace=False)
        X, y = X[keep], y[keep]
    return X, y


def _load_openml(data_id: int):
    """Download an OpenML table. Uses the `openml` package (the route that works from Colab) and
    falls back to scikit-learn's fetch_openml. Needs internet; not run in the sandbox."""
    try:
        import openml

        d = openml.datasets.get_dataset(data_id)
        X_df, y_s, _, _ = d.get_data(target=d.default_target_attribute)
    except ImportError:
        from sklearn.datasets import fetch_openml

        b = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        X_df, y_s = b.data, b.target
    return encode_table(X_df, y_s)


def load_tableshift_pair(name: str, max_rows: int = 200_000):
    """Return (source_X, source_y, target_X, target_y) for a TableShift task.

    This is the REAL-shift entry point. It needs `pip install tableshift` and internet
    access, and it was NOT run in the sandbox. Check the TableShift README for the
    current API before relying on it; the calls below follow its documented pattern
    (get_dataset(...).get_pandas(split)) and may need small adjustments.
    """
    from tableshift import get_dataset  # type: ignore

    dset = get_dataset(name)
    out = []
    for split in ("train", "ood_test"):
        X, y, *_ = dset.get_pandas(split)
        X = X.iloc[:max_rows]
        out += [X.to_numpy(dtype=float), np.asarray(y)[:max_rows].astype(int)]
    return tuple(out)
