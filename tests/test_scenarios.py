import numpy as np
import pytest

from lfs.scenarios import SHIFT_TYPES, ScenarioInputs, build_scenario
from lfs.signals import domain_auc


def _ids(a):
    return set(a[:, 0].astype(int))


@pytest.mark.parametrize("shift,sev", [("none", 0), ("covariate", 2.0), ("label", 1.0), ("concept", 0.3)])
def test_source_and_target_rows_are_disjoint(pool, shift, sev):
    X, y = pool
    inp, _ = build_scenario(X, y, "p", shift, sev, seed=3, n_source=400, n_target=400)
    src = _ids(inp.train_X) | _ids(inp.val_X)
    tgt = _ids(inp.target_X)
    assert not (src & tgt)
    assert not (_ids(inp.train_X) & _ids(inp.val_X))


def test_same_seed_gives_same_scenario(pool):
    X, y = pool
    a, la = build_scenario(X, y, "p", "covariate", 1.0, seed=5, n_source=300, n_target=300)
    b, lb = build_scenario(X, y, "p", "covariate", 1.0, seed=5, n_source=300, n_target=300)
    assert np.array_equal(a.target_X, b.target_X) and np.array_equal(la.reveal(), lb.reveal())


def test_different_seeds_differ(pool):
    X, y = pool
    a, _ = build_scenario(X, y, "p", "none", 0, seed=1, n_source=300, n_target=300)
    b, _ = build_scenario(X, y, "p", "none", 0, seed=2, n_source=300, n_target=300)
    assert not np.array_equal(a.target_X, b.target_X)


def test_label_shift_moves_class_proportion(pool):
    X, y = pool
    inp, lab = build_scenario(X, y, "p", "label", 1.5, seed=0, n_source=400, n_target=400)
    assert abs(lab.reveal().mean() - inp.train_y.mean()) > 0.2  # logit shift of 1.5 is large


def test_covariate_shift_grows_with_severity(pool):
    X, y = pool
    aucs = []
    for sev in (0, 2.0):
        inp, _ = build_scenario(X, y, "p", "covariate", sev, seed=0, n_source=500, n_target=500)
        aucs.append(domain_auc(inp.train_X[:, 1:], inp.target_X[:, 1:]))
    assert aucs[0] < 0.6 < 0.75 < aucs[1]


def test_no_shift_is_indistinguishable(pool):
    X, y = pool
    inp, _ = build_scenario(X, y, "p", "none", 0, seed=0, n_source=500, n_target=500)
    assert domain_auc(inp.train_X[:, 1:], inp.target_X[:, 1:]) < 0.6


def test_concept_shift_changes_only_labels(pool):
    X, y = pool
    a, la = build_scenario(X, y, "p", "concept", 0.0, seed=0, n_source=400, n_target=400)
    b, lb = build_scenario(X, y, "p", "concept", 0.4, seed=0, n_source=400, n_target=400)
    assert np.array_equal(a.target_X, b.target_X)  # same features...
    flipped = (la.reveal() != lb.reveal()).mean()
    assert 0.1 < flipped < 0.3  # ...~0.4 flip probability inside half the data


def test_target_without_both_classes_is_refused():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3))
    y = np.zeros(600, dtype=int)
    y[:10] = 1  # far too few positives
    with pytest.raises(ValueError):
        build_scenario(X, y, "p", "none", 0, seed=0, n_source=200, n_target=200)


def test_unknown_shift_type_is_refused(pool):
    with pytest.raises(ValueError):
        build_scenario(*pool, "p", "banana", 1.0, seed=0)


def test_shift_types_constant():
    assert set(SHIFT_TYPES) == {"none", "covariate", "label", "concept"}
    assert "target_y" not in ScenarioInputs.__dataclass_fields__


def test_natural_scenario_from_two_tables():
    from lfs.scenarios import build_natural_scenario

    rng = np.random.default_rng(0)
    src_X, tgt_X = rng.normal(size=(800, 5)), rng.normal(loc=1.0, size=(700, 5))
    src_y, tgt_y = (rng.random(800) > 0.5).astype(int), (rng.random(700) > 0.3).astype(int)
    inp, lab = build_natural_scenario(src_X, src_y, tgt_X, tgt_y, "tableshift_demo", seed=0, n_source=500, n_target=400)
    assert inp.shift_type == "natural" and inp.target_X.shape == (400, 5) and len(lab) == 400
    assert len(inp.train_y) + len(inp.val_y) == 500
    assert inp.target_X.mean() > inp.train_X.mean() + 0.5  # the target table really is the shifted one
