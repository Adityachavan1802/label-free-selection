"""Model wrappers.

Every model has the same two methods:
    fit(X, y)            X: float array (n, d), y: 0/1 array
    predict_proba(X)     returns P(y = 1), a 1-D array of length n

The pipeline only ever talks to this interface, so TabPFN can be swapped for a
stand-in (and back) by changing one line of the YAML config.

IMPORTANT: `MLPStandIn` and `SVMStandIn` are NOT TabPFN. It exists so the pipeline can be tested in
an environment that cannot download the TabPFN weights. Results produced with it
say nothing about TabPFN. The run metadata records `standin: true` so this cannot
be forgotten later.
"""
from __future__ import annotations

import numpy as np


class BinaryModel:
    name = "base"
    is_standin = False

    def fit(self, X, y):  # pragma: no cover - interface
        raise NotImplementedError

    def predict_proba(self, X):  # pragma: no cover - interface
        raise NotImplementedError


class CatBoostModel(BinaryModel):
    name = "catboost"

    def __init__(self, iterations=300, depth=6, learning_rate=0.1, l2_leaf_reg=3.0, seed=0, thread_count=1):
        self.params = dict(iterations=iterations, depth=depth, learning_rate=learning_rate, l2_leaf_reg=l2_leaf_reg)
        self.seed = seed
        self.thread_count = thread_count
        self.model = None

    def fit(self, X, y):
        from catboost import CatBoostClassifier

        self.model = CatBoostClassifier(
            **self.params,
            random_seed=self.seed,
            thread_count=self.thread_count,
            verbose=0,
            allow_writing_files=False,
        )
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]


class MLPStandIn(BinaryModel):
    """A small neural net used ONLY as a stand-in for TabPFN in offline tests.

    It is a smooth, non-tree model, so it fails and succeeds in different places
    than CatBoost, which is what the pipeline test needs. It is not a foundation model.
    """

    name = "mlp_standin"
    is_standin = True

    def __init__(self, hidden=(64, 64), seed=0, max_iter=300):
        self.hidden = tuple(hidden)
        self.seed = seed
        self.max_iter = max_iter
        self.model = None

    def fit(self, X, y):
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.model = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=self.hidden,
                max_iter=self.max_iter,
                early_stopping=True,
                random_state=self.seed,
            ),
        )
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]


class SVMStandIn(BinaryModel):
    """An RBF support-vector machine used ONLY as a stand-in for TabPFN in offline tests.

    Like TabPFN it is a smooth learner that is strong on small tables, and unlike CatBoost it
    has no built-in feature selection, so the two should win in different places. It is not a
    foundation model and says nothing about TabPFN.
    """

    name = "svm_standin"
    is_standin = True

    def __init__(self, C=3.0, seed=0):
        self.C = C
        self.seed = seed
        self.model = None

    def fit(self, X, y):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        # SVC(probability=True) is deprecated in scikit-learn 1.9, so calibrate explicitly.
        svm = SVC(C=self.C, kernel="rbf", gamma="scale", random_state=self.seed)
        self.model = make_pipeline(
            StandardScaler(), CalibratedClassifierCV(svm, method="sigmoid", cv=3, ensemble=False)
        )
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]


class RandomForestModel(BinaryModel):
    """Random forest. Used to test whether a wider model pool creates headroom."""

    name = "random_forest"

    def __init__(self, n_estimators=500, min_samples_leaf=1, seed=0, n_jobs=-1):
        self.params = dict(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, n_jobs=n_jobs)
        self.seed = seed
        self.model = None

    def fit(self, X, y):
        from sklearn.ensemble import RandomForestClassifier

        self.model = RandomForestClassifier(random_state=self.seed, **self.params)
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]


class LogRegModel(BinaryModel):
    """Plain logistic regression on standardised features: a simple, shift-robust-ish baseline."""

    name = "logreg"

    def __init__(self, C=1.0, seed=0):
        self.C = C
        self.seed = seed
        self.model = None

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000, random_state=self.seed))
        self.model.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]


class TabPFNModel(BinaryModel):
    """Real TabPFN. Needs `pip install tabpfn torch` and the model weights.

    NOT exercised in the sandbox this repo was written in (no access to the weights).
    Run `python -m lfs.check_tabpfn` on your own machine or Colab first.
    """

    name = "tabpfn"

    def __init__(self, device="auto", max_train_rows=10_000, seed=0):
        self.device = device
        self.max_train_rows = max_train_rows
        self.seed = seed
        self.model = None

    def fit(self, X, y):
        try:
            from tabpfn import TabPFNClassifier
        except ImportError as err:
            raise ImportError(
                "TabPFN is not installed. Run: pip install -r requirements-tabpfn.txt "
                "(and make sure the model weights can be downloaded)."
            ) from err
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        if len(y) > self.max_train_rows:  # TabPFN has a training-size limit
            rng = np.random.default_rng(self.seed)
            keep = rng.choice(len(y), self.max_train_rows, replace=False)
            X, y = X[keep], y[keep]
        self.model = TabPFNClassifier(device=self.device, random_state=self.seed)
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))[:, 1]


# Bump this whenever a wrapper's behaviour changes, so cached predictions from the old code are not reused.
MODEL_CODE_VERSION = 3

MODEL_REGISTRY = {
    "catboost": CatBoostModel,
    "mlp_standin": MLPStandIn,
    "svm_standin": SVMStandIn,
    "random_forest": RandomForestModel,
    "logreg": LogRegModel,
    "tabpfn": TabPFNModel,
}


def make_model(name: str, seed: int = 0, **params) -> BinaryModel:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model '{name}'. Choose from {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](seed=seed, **params)
