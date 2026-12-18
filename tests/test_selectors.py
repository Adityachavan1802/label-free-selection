import numpy as np
import pandas as pd
import pytest

from lfs import GBDT, TFM
from lfs.selectors import (AlwaysSelector, BestSourceVal, LowerEntropy, MetaSelector, RandomSelector,
                           ThresholdSelector, _check_features, learned_selectors, stateless_selectors)
from lfs.signals import SIGNAL_NAMES


def test_simple_rules_pick_expected_model():
    df = pd.DataFrame({"val_auc_tfm": [.9, .8], "val_auc_gbdt": [.8, .9],
                       "entropy_tfm": [.1, .5], "entropy_gbdt": [.3, .2],
                       "marg_entropy_tfm": [.2, .9], "marg_entropy_gbdt": [.5, .5]})
    assert list(AlwaysSelector(TFM).pick_df(df)) == [TFM, TFM]
    assert list(BestSourceVal().pick_df(df)) == [TFM, GBDT]
    assert list(LowerEntropy().pick_df(df)) == [TFM, GBDT]
    assert set(RandomSelector(0).pick_df(df)) <= {TFM, GBDT}


def test_every_rule_reads_only_declared_signals():
    for sel in stateless_selectors() + learned_selectors():
        assert set(sel.features) <= set(SIGNAL_NAMES), sel.name


def test_rule_cannot_be_given_a_score_column():
    with pytest.raises(ValueError):
        _check_features(("auc_tfm",))
    with pytest.raises(ValueError):
        _check_features(("regret_always_tfm",))


def _train_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({s: rng.normal(size=n) for s in SIGNAL_NAMES})
    df["disagreement"] = rng.random(n)
    df["domain_auc"] = 0.5 + 0.4 * rng.random(n)
    df["auc_tfm"] = 0.8
    df["auc_gbdt"] = np.where(df["disagreement"] > 0.5, 0.9, 0.7)
    return df


def test_threshold_selector_learns_the_planted_rule():
    tr, te = _train_df(300, 0), _train_df(100, 1)
    pick = ThresholdSelector().fit(tr).pick_df(te)
    expected = np.where(te["disagreement"] > 0.5, GBDT, TFM)
    assert (pick == expected).mean() > 0.9


def test_meta_selector_runs_and_handles_one_sided_training():
    tr, te = _train_df(200, 0), _train_df(50, 1)
    assert set(MetaSelector().fit(tr).pick_df(te)) <= {TFM, GBDT}
    tr["auc_gbdt"] = 0.1  # tfm always wins in training -> constant rule, no crash
    assert set(MetaSelector().fit(tr).pick_df(te)) == {TFM}


def test_picks_do_not_depend_on_score_columns():
    tr, te = _train_df(200, 0), _train_df(60, 1)
    scrambled = te.copy()
    scrambled["auc_tfm"] = np.random.default_rng(9).random(len(te))
    scrambled["auc_gbdt"] = np.random.default_rng(10).random(len(te))
    for make in (ThresholdSelector, MetaSelector, BestSourceVal, LowerEntropy):
        sel = make()
        if sel.learned:
            sel.fit(tr)
        assert list(sel.pick_df(te)) == list(sel.pick_df(scrambled)), sel.name
