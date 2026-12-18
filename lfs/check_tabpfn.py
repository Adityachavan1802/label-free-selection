"""Smoke test for the real TabPFN. Run this FIRST on your own machine or Colab:

    python -m lfs.check_tabpfn

It fits TabPFN on a tiny table, prints the library version and device, and compares it with
CatBoost on the same data. If this fails, fix it before launching configs/real_tabpfn.yaml.

This file could not be run in the sandbox where the repo was written (the TabPFN weights cannot
be downloaded there), so treat any error here as an environment problem to solve, not a verdict.
"""
import importlib.metadata as md
import time

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score

from .models import make_model


def main():
    X, y = make_classification(n_samples=1500, n_features=12, n_informative=6, random_state=0)
    Xtr, ytr, Xte, yte = X[:800], y[:800], X[800:], y[800:]
    for version_of in ("tabpfn", "torch"):
        try:
            print(f"{version_of}: {md.version(version_of)}")
        except md.PackageNotFoundError:
            print(f"{version_of}: NOT INSTALLED (pip install -r requirements-tabpfn.txt)")
    try:
        import torch
        print("cuda available:", torch.cuda.is_available())
    except ImportError:
        pass
    for name in ("catboost", "tabpfn"):
        t0 = time.perf_counter()
        m = make_model(name, seed=0).fit(Xtr, ytr)
        p = m.predict_proba(Xte)
        assert p.shape == (len(yte),) and np.all((p >= 0) & (p <= 1)), "predict_proba must return P(y=1), 1-D"
        print(f"{name:9s} ROC-AUC {roc_auc_score(yte, p):.3f}  in {time.perf_counter() - t0:.1f}s")
    print("OK: both models follow the same interface; you can run configs/real_tabpfn.yaml")


if __name__ == "__main__":
    main()
