import numpy as np
import pytest


@pytest.fixture(scope="session")
def pool():
    """A small, fast pool whose first column is the row id (to check split disjointness)."""
    rng = np.random.default_rng(0)
    n = 3000
    X = rng.normal(size=(n, 6))
    y = ((X[:, 1] + 0.5 * X[:, 2] + 0.3 * rng.normal(size=n)) > 0).astype(int)
    X[:, 0] = np.arange(n)  # row id, so tests can check which rows landed where
    return X, y


@pytest.fixture()
def tiny_cfg():
    return {
        "run_name": "tiny",
        "backend": {"tfm": "mlp_standin", "gbdt": "catboost"},
        "catboost": {"iterations": 20, "depth": 3},
        "sizes": {"n_source": 300, "n_target": 300},
        "signals": {"mmd_max_n": 200, "domain_max_n": 300},
        "datasets": ["syn_linear"],
        "shifts": {"none": [0], "covariate": [1.0], "label": [1.0], "concept": [0.2]},
        "seeds": [0],
    }
