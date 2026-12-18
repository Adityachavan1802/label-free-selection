import importlib.util

import numpy as np
import pytest

from lfs.models import make_model


@pytest.mark.parametrize("name,params", [("catboost", {"iterations": 20, "depth": 3}), ("mlp_standin", {"max_iter": 50}), ("svm_standin", {})])
def test_models_follow_the_interface(pool, name, params):
    X, y = pool
    m = make_model(name, seed=0, **params).fit(X[:500, 1:], y[:500])
    p = m.predict_proba(X[500:700, 1:])
    assert p.shape == (200,) and ((p >= 0) & (p <= 1)).all()
    assert (p.round() == y[500:700]).mean() > 0.7  # learns something


def test_standin_is_flagged_and_catboost_is_not():
    assert make_model("mlp_standin").is_standin is True
    assert make_model("svm_standin").is_standin is True
    assert make_model("catboost").is_standin is False


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        make_model("no_such_model")


@pytest.mark.skipif(importlib.util.find_spec("tabpfn") is not None, reason="tabpfn is installed")
def test_tabpfn_wrapper_gives_a_clear_error_when_not_installed(pool):
    X, y = pool
    with pytest.raises(ImportError, match="requirements-tabpfn"):
        make_model("tabpfn").fit(X[:50, 1:], y[:50])


def test_encode_table_handles_categories_missing_values_and_multiclass():
    import pandas as pd

    from lfs.datasets import encode_table

    df = pd.DataFrame({"num": [1.0, None, 3.0, 4.0, 5.0, 6.0],
                       "cat": ["a", "b", None, "a", "b", "a"],
                       "flag": [True, False, True, True, False, True]})
    y = pd.Series(["x", "x", "x", "y", "z", "x"])  # 3 classes: majority 'x' vs rest
    X, yy = encode_table(df, y)
    assert X.shape == (6, 3) and not np.isnan(X).any()
    assert list(yy) == [0, 0, 0, 1, 1, 0]


def test_encode_table_subsamples_reproducibly():
    import pandas as pd

    from lfs.datasets import encode_table

    df = pd.DataFrame({"a": np.arange(200.0)})
    y = pd.Series([0, 1] * 100)
    a = encode_table(df, y, max_rows=50)
    b = encode_table(df, y, max_rows=50)
    assert a[0].shape == (50, 1) and np.array_equal(a[0], b[0])
