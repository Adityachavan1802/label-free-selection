"""Scenario builder: dataset + shift type + severity + seed  ->  (inputs, sealed labels).

THE LABEL FIREWALL lives here, by construction:
  * `ScenarioInputs` is everything a signal or a selection rule may see. It contains the
    source data (with labels), a source validation split (with labels) and the target
    features. It has NO target labels.
  * `TargetLabels` holds the target labels. Only `scoring.py` calls `.reveal()`.
    tests/test_label_firewall.py replaces it with a booby-trapped object to prove
    nothing else touches it.

Shift types
  none       iid split of the pool (control: no shift)
  covariate  source and target are drawn with opposite exponential tilts along a random
             sparse direction in feature space. P(y|x) is unchanged. Severity = tilt strength.
  label      target class proportion differs from source: the log-odds of the positive
             class is moved by `severity` (direction random per seed). P(x|y) is unchanged.
  concept    target labels are flipped with probability `severity` inside a region of
             feature space (half the data). P(y|x) changes. Synthetic by design.
  natural    a real shift supplied as two tables (e.g. TableShift train vs ood_test).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SHIFT_TYPES = ("none", "covariate", "label", "concept")
MIN_PER_CLASS = 20  # a target needs both classes or ROC-AUC is undefined


@dataclass(frozen=True)
class ScenarioInputs:
    scenario_id: str
    dataset: str
    shift_type: str
    severity: float
    seed: int
    train_X: np.ndarray  # source training rows
    train_y: np.ndarray
    val_X: np.ndarray    # source validation rows (labels allowed: it is source data)
    val_y: np.ndarray
    target_X: np.ndarray  # unlabeled target rows


@dataclass(frozen=True)
class TargetLabels:
    """Sealed target labels. Only the scorer may call reveal()."""

    _y: np.ndarray = field(repr=False)

    def reveal(self) -> np.ndarray:
        return self._y

    def __len__(self):
        return len(self._y)


def scenario_id(dataset, shift_type, severity, seed):
    return f"{dataset}|{shift_type}|{severity:g}|seed{seed}"


def _sparse_direction(X, rng, k=3):
    d = X.shape[1]
    feats = rng.choice(d, size=min(k, d), replace=False)
    w = np.zeros(d)
    w[feats] = rng.choice([-1.0, 1.0], size=len(feats))
    z = (X - X.mean(0)) / (X.std(0) + 1e-9) @ w
    return (z - z.mean()) / (z.std() + 1e-9)


def _stratified_sample(idx, y, n, pos_rate, rng):
    """Sample ~n rows from idx with a given positive rate (as many as available)."""
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    n_pos = int(round(n * pos_rate))
    n_neg = n - n_pos
    n_pos, n_neg = min(n_pos, len(pos)), min(n_neg, len(neg))
    chosen = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
    return rng.permutation(chosen)


def _split_source(X, y, rng, val_frac=0.2):
    """Random split of source rows into train and validation."""
    idx = rng.permutation(len(y))
    n_val = max(int(len(y) * val_frac), 2 * MIN_PER_CLASS)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return train_idx, val_idx


def build_scenario(X, y, dataset, shift_type, severity, seed, n_source=1000, n_target=1000):
    """Build one scenario from a pool (X, y). Returns (ScenarioInputs, TargetLabels)."""
    if shift_type not in SHIFT_TYPES:
        raise ValueError(f"shift_type must be one of {SHIFT_TYPES}, got {shift_type!r}")
    rng = np.random.default_rng(seed)
    n_all = len(y)
    perm = rng.permutation(n_all)
    src_pool, tgt_pool = perm[: n_all // 2], perm[n_all // 2 :]  # disjoint halves
    base_rate = float(y.mean())
    n_source = min(n_source, len(src_pool) - 1)
    n_target = min(n_target, len(tgt_pool) - 1)

    if shift_type in ("none", "concept"):
        src = rng.choice(src_pool, n_source, replace=False)
        tgt = rng.choice(tgt_pool, n_target, replace=False)
    elif shift_type == "covariate":
        z = _sparse_direction(X, rng)
        zs, zt = z[src_pool], z[tgt_pool]
        ps, pt = np.exp(-severity * zs), np.exp(severity * zt)
        src = rng.choice(src_pool, n_source, replace=False, p=ps / ps.sum())
        tgt = rng.choice(tgt_pool, n_target, replace=False, p=pt / pt.sum())
    elif shift_type == "label":
        sign = rng.choice([-1.0, 1.0])
        logit = np.log(base_rate / (1 - base_rate)) + sign * severity
        target_rate = float(1 / (1 + np.exp(-logit)))
        src = _stratified_sample(src_pool, y, n_source, base_rate, rng)
        tgt = _stratified_sample(tgt_pool, y, n_target, target_rate, rng)
    else:  # pragma: no cover
        raise AssertionError(shift_type)

    y_tgt = y[tgt].copy()
    if shift_type == "concept":
        z = _sparse_direction(X, rng)
        region = z[tgt] > 0
        flip = region & (rng.random(len(tgt)) < severity)
        y_tgt = np.where(flip, 1 - y_tgt, y_tgt)

    return _package(X[src], y[src], X[tgt], y_tgt, dataset, shift_type, severity, seed, rng)


def build_natural_scenario(src_X, src_y, tgt_X, tgt_y, dataset, seed, n_source=1000, n_target=1000):
    """A scenario from a real shift: two tables given in advance (source, target)."""
    rng = np.random.default_rng(seed)
    s = rng.choice(len(src_y), min(n_source, len(src_y)), replace=False)
    t = rng.choice(len(tgt_y), min(n_target, len(tgt_y)), replace=False)
    return _package(src_X[s], src_y[s], tgt_X[t], tgt_y[t], dataset, "natural", 0.0, seed, rng)


def _package(Xs, ys, Xt, yt, dataset, shift_type, severity, seed, rng):
    if min(np.bincount(yt, minlength=2)) < MIN_PER_CLASS:
        raise ValueError(f"target has fewer than {MIN_PER_CLASS} rows of one class; cannot score ROC-AUC")
    if min(np.bincount(ys, minlength=2)) < MIN_PER_CLASS:
        raise ValueError("source has fewer than %d rows of one class" % MIN_PER_CLASS)
    train_idx, val_idx = _split_source(Xs, ys, rng)
    sid = scenario_id(dataset, shift_type, severity, seed)
    inputs = ScenarioInputs(
        scenario_id=sid, dataset=dataset, shift_type=shift_type, severity=float(severity), seed=int(seed),
        train_X=Xs[train_idx], train_y=ys[train_idx], val_X=Xs[val_idx], val_y=ys[val_idx], target_X=Xt,
    )
    return inputs, TargetLabels(yt)
