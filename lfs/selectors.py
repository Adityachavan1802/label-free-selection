"""Selection rules: given label-free signals, pick "tfm" or "gbdt".

Every rule reads ONLY columns listed in `signals.SIGNAL_NAMES`; `_check_features` enforces it,
and tests/test_label_firewall.py checks that a rule's picks do not change when the score
columns of the results table are scrambled.

Ladder (cheapest to richest):
  always_tfm / always_gbdt   fixed baselines. The best of these defines "headroom".
  random                     coin flip (sanity floor)
  best_source_val            pick the model with the higher validation ROC-AUC on SOURCE data
  lower_entropy              pick the model that is less uncertain on the unlabeled target
  lower_marg_entropy         same, using the entropy of the average prediction
  threshold                  LEARNED. Small decision tree on disagreement + one shift detector
  meta                       LEARNED. Logistic regression on the model-difference signals

LEARNED rules are fitted on training scenarios (where target scores are known by design: that
is meta-training) and judged on held-out datasets; see scoring.leave_one_dataset_out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import GBDT, TFM
from .signals import SIGNAL_NAMES


def _check_features(cols):
    bad = [c for c in cols if c not in SIGNAL_NAMES]
    if bad:
        raise ValueError(f"selection rules may only read label-free signals; got {bad}")


def _roles(tfm_better: np.ndarray) -> np.ndarray:
    return np.where(tfm_better, TFM, GBDT)


class Selector:
    name = "base"
    features: tuple = ()
    learned = False

    def __init__(self):
        _check_features(self.features)

    def pick_df(self, df: pd.DataFrame) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def fit(self, df: pd.DataFrame):
        """Learned rules override this. df must hold signal columns plus auc_tfm / auc_gbdt."""
        return self


class AlwaysSelector(Selector):
    def __init__(self, role):
        self.role, self.name = role, f"always_{role}"
        super().__init__()

    def pick_df(self, df):
        return np.full(len(df), self.role, dtype=object)


class RandomSelector(Selector):
    name = "random"

    def __init__(self, seed=0):
        self.seed = seed
        super().__init__()

    def pick_df(self, df):
        rng = np.random.default_rng(self.seed)
        return _roles(rng.random(len(df)) < 0.5)


class BestSourceVal(Selector):
    name = "best_source_val"
    features = ("val_auc_tfm", "val_auc_gbdt")

    def pick_df(self, df):
        return _roles(df["val_auc_tfm"].to_numpy() > df["val_auc_gbdt"].to_numpy())


class LowerEntropy(Selector):
    name = "lower_entropy"
    features = ("entropy_tfm", "entropy_gbdt")

    def pick_df(self, df):
        return _roles(df["entropy_tfm"].to_numpy() < df["entropy_gbdt"].to_numpy())


class LowerMargEntropy(Selector):
    name = "lower_marg_entropy"
    features = ("marg_entropy_tfm", "marg_entropy_gbdt")

    def pick_df(self, df):
        return _roles(df["marg_entropy_tfm"].to_numpy() < df["marg_entropy_gbdt"].to_numpy())


class _LearnedBase(Selector):
    learned = True

    def _xy(self, df):
        X = df[list(self.features)].to_numpy(dtype=float)
        gap = df["auc_tfm"].to_numpy() - df["auc_gbdt"].to_numpy()
        # Costly mistakes count more: weight each training scenario by how much the choice mattered.
        return X, (gap > 0).astype(int), np.abs(gap) + 1e-6


class ThresholdSelector(_LearnedBase):
    """A depth-2 decision tree on disagreement plus one shift detector (default: domain_auc)."""

    name = "threshold"

    def __init__(self, detector="domain_auc", max_depth=2):
        self.features = ("disagreement", detector)
        self.max_depth = max_depth
        self.model = None
        super().__init__()

    def fit(self, df):
        X, y, w = self._xy(df)
        self.model = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_leaf=5, random_state=0)
        self.model.fit(X, y, sample_weight=w)
        return self

    def pick_df(self, df):
        X = df[list(self.features)].to_numpy(dtype=float)
        return _roles(self.model.predict(X).astype(bool))


class MetaSelector(_LearnedBase):
    """Logistic regression on the tfm-minus-gbdt signal differences plus the shift detectors."""

    name = "meta"
    features = ("d_entropy", "d_marg_entropy", "d_conf", "d_val_auc", "d_label_shift",
                "disagreement", "psi", "mmd", "domain_auc")

    def __init__(self, C=0.5):
        self.C = C
        self.model = None
        super().__init__()

    def fit(self, df):
        X, y, w = self._xy(df)
        if len(np.unique(y)) < 2:  # training scenarios where one model always wins
            self.constant = bool(y[0])
            self.model = None
            return self
        self.constant = None
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=1000))
        self.model.fit(X, y, logisticregression__sample_weight=w)
        return self

    def pick_df(self, df):
        if self.model is None:
            return _roles(np.full(len(df), self.constant))
        X = df[list(self.features)].to_numpy(dtype=float)
        return _roles(self.model.predict(X).astype(bool))


def stateless_selectors():
    """Rules that need no training; applied scenario by scenario inside the pipeline loop."""
    return [AlwaysSelector(TFM), AlwaysSelector(GBDT), RandomSelector(), BestSourceVal(),
            LowerEntropy(), LowerMargEntropy()]


def learned_selectors():
    return [ThresholdSelector(), MetaSelector()]
