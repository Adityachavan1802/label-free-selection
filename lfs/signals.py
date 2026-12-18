"""Label-free signals. Everything here takes a `ScenarioInputs` (no target labels) plus the
models' predicted probabilities on the target features.

Three families, matching the proposal:
  shift detectors   psi, mmd, domain_auc     how different do the features look?
  model-based       entropy / confidence / predicted positive rate, per model,
                    and the disagreement between the two models on the target
  source-side       validation ROC-AUC of each model on held-out SOURCE data
                    (source labels are legitimately available)

`SIGNAL_NAMES` is the complete list of columns selection rules may read.
Anything else in the results table (target scores, oracle, regret) is off limits to them.
"""
from __future__ import annotations

import time
from contextlib import contextmanager

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import GBDT, ROLES, TFM

EPS = 1e-12


# ---------------------------------------------------------------- building blocks
def entropy_bits(p):
    """Binary predictive entropy in bits, elementwise. 0 = certain, 1 = a coin flip."""
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def psi(source_X, target_X, bins=10):
    """Population Stability Index, averaged over features. Bins come from source quantiles.

    Rule of thumb in credit-risk practice: <0.1 small, 0.1-0.25 moderate, >0.25 large.
    """
    values = []
    for j in range(source_X.shape[1]):
        s, t = source_X[:, j], target_X[:, j]
        edges = np.unique(np.quantile(s, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:  # constant-ish feature
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        ps = np.histogram(s, edges)[0] / len(s) + 1e-4
        pt = np.histogram(t, edges)[0] / len(t) + 1e-4
        values.append(float(np.sum((pt - ps) * np.log(pt / ps))))
    return float(np.mean(values)) if values else 0.0


def mmd_rbf(A, B, max_n=500, seed=0):
    """Unbiased squared Maximum Mean Discrepancy with an RBF kernel (median heuristic).

    About 0 when A and B come from the same distribution; can be slightly negative by chance.
    """
    rng = np.random.default_rng(seed)
    if len(A) > max_n:
        A = A[rng.choice(len(A), max_n, replace=False)]
    if len(B) > max_n:
        B = B[rng.choice(len(B), max_n, replace=False)]
    mu, sd = A.mean(0), A.std(0) + 1e-9
    A, B = (A - mu) / sd, (B - mu) / sd

    def sqd(U, V):
        return np.maximum((U**2).sum(1)[:, None] + (V**2).sum(1)[None, :] - 2 * U @ V.T, 0.0)

    both = np.vstack([A, B])
    d2 = sqd(both, both)
    bandwidth = np.median(d2[np.triu_indices_from(d2, k=1)]) + 1e-9
    k = lambda U, V: np.exp(-sqd(U, V) / bandwidth)  # noqa: E731
    Kaa, Kbb, Kab = k(A, A), k(B, B), k(A, B)
    n, m = len(A), len(B)
    return float(
        (Kaa.sum() - np.trace(Kaa)) / (n * (n - 1))
        + (Kbb.sum() - np.trace(Kbb)) / (m * (m - 1))
        - 2 * Kab.mean()
    )


def domain_auc(source_X, target_X, max_n=1000, seed=0):
    """Cross-validated ROC-AUC of a classifier that tells source rows from target rows.

    0.5 = indistinguishable, 1.0 = trivially separable.
    """
    rng = np.random.default_rng(seed)
    if len(source_X) > max_n:
        source_X = source_X[rng.choice(len(source_X), max_n, replace=False)]
    if len(target_X) > max_n:
        target_X = target_X[rng.choice(len(target_X), max_n, replace=False)]
    X = np.vstack([source_X, target_X])
    d = np.r_[np.zeros(len(source_X)), np.ones(len(target_X))].astype(int)
    clf = HistGradientBoostingClassifier(max_iter=50, learning_rate=0.1, random_state=seed)
    cv = StratifiedKFold(3, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, d, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(d, p))


@contextmanager
def _timer(store, key):
    t0 = time.perf_counter()
    yield
    store[key] = time.perf_counter() - t0


# ---------------------------------------------------------------- the public entry point
SIGNAL_NAMES = (
    # shift detectors
    "psi", "mmd", "domain_auc",
    # per model
    "entropy_tfm", "entropy_gbdt",
    "marg_entropy_tfm", "marg_entropy_gbdt",
    "conf_tfm", "conf_gbdt",
    "pos_rate_tfm", "pos_rate_gbdt",
    "val_auc_tfm", "val_auc_gbdt",
    # between the models
    "disagreement", "prob_gap",
    # predicted class-proportion shift (target positive rate minus source positive rate)
    "label_shift_tfm", "label_shift_gbdt",
    # differences used by the learned selectors (tfm minus gbdt)
    "d_entropy", "d_marg_entropy", "d_conf", "d_val_auc", "d_label_shift",
)


def extract_signals(inputs, target_probs, val_probs, mmd_max_n=500, domain_max_n=1000):
    """Compute every label-free signal for one scenario.

    inputs        ScenarioInputs (no target labels in it)
    target_probs  {role: P(y=1) on target_X}
    val_probs     {role: P(y=1) on the source validation split}
    returns       (signals dict, timings dict in seconds)
    """
    sig, timing = {}, {}
    seed = inputs.seed
    with _timer(timing, "psi"):
        sig["psi"] = psi(inputs.train_X, inputs.target_X)
    with _timer(timing, "mmd"):
        sig["mmd"] = mmd_rbf(inputs.train_X, inputs.target_X, max_n=mmd_max_n, seed=seed)
    with _timer(timing, "domain_auc"):
        sig["domain_auc"] = domain_auc(inputs.train_X, inputs.target_X, max_n=domain_max_n, seed=seed)

    src_rate = float(inputs.train_y.mean())
    for role in ROLES:
        p = np.asarray(target_probs[role], dtype=float)
        sig[f"entropy_{role}"] = float(entropy_bits(p).mean())
        sig[f"marg_entropy_{role}"] = float(entropy_bits(p.mean()))
        sig[f"conf_{role}"] = float(np.maximum(p, 1 - p).mean())
        sig[f"pos_rate_{role}"] = float(p.mean())
        sig[f"val_auc_{role}"] = float(roc_auc_score(inputs.val_y, val_probs[role]))
        sig[f"label_shift_{role}"] = float(p.mean() - src_rate)

    pt, pg = np.asarray(target_probs[TFM]), np.asarray(target_probs[GBDT])
    sig["disagreement"] = float(np.mean((pt > 0.5) != (pg > 0.5)))
    sig["prob_gap"] = float(np.mean(np.abs(pt - pg)))

    sig["d_entropy"] = sig["entropy_tfm"] - sig["entropy_gbdt"]
    sig["d_marg_entropy"] = sig["marg_entropy_tfm"] - sig["marg_entropy_gbdt"]
    sig["d_conf"] = sig["conf_tfm"] - sig["conf_gbdt"]
    sig["d_val_auc"] = sig["val_auc_tfm"] - sig["val_auc_gbdt"]
    sig["d_label_shift"] = abs(sig["label_shift_tfm"]) - abs(sig["label_shift_gbdt"])
    assert set(sig) == set(SIGNAL_NAMES), set(sig) ^ set(SIGNAL_NAMES)
    return sig, timing
