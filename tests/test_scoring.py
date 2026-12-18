import numpy as np
import pandas as pd
import pytest

from lfs.scenarios import TargetLabels
from lfs.scoring import (add_oracle_and_regret, bootstrap_ci, flip_rate, gate, headroom, headroom_within_dataset,
                         within_dataset_flip_rate,
                         leave_one_dataset_out, score_models, signal_gap_correlations, summarize_rules)
from lfs.selectors import ThresholdSelector


def _df():
    # 4 scenarios in 2 datasets. tfm wins rows 0 and 3, gbdt wins rows 1 and 2.
    d = pd.DataFrame({
        "dataset": ["a", "a", "b", "b"],
        "auc_tfm": [0.90, 0.70, 0.60, 0.80],
        "auc_gbdt": [0.80, 0.75, 0.70, 0.70],
    })
    # rule "r": picks tfm, gbdt, gbdt, tfm
    d["pick_r"] = ["tfm", "gbdt", "gbdt", "tfm"]
    d["pick_always_tfm"] = "tfm"
    d["pick_always_gbdt"] = "gbdt"
    return add_oracle_and_regret(d, ["r", "always_tfm", "always_gbdt"])


def test_score_models_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    s = score_models({"tfm": np.array([.1, .2, .8, .9]), "gbdt": np.array([.9, .8, .2, .1])}, TargetLabels(y))
    assert s["tfm"] == 1.0 and s["gbdt"] == 0.0


def test_oracle_and_regret_by_hand():
    d = _df()
    assert list(d["oracle"]) == ["tfm", "gbdt", "gbdt", "tfm"]
    assert np.allclose(d["regret_r"], 0.0)  # r matches the oracle every time
    assert np.allclose(d["regret_always_tfm"], [0, 0.05, 0.10, 0])
    assert np.allclose(d["regret_always_gbdt"], [0.10, 0, 0, 0.10])


def test_headroom_is_regret_of_best_fixed_rule():
    h, which = headroom(_df())
    assert which == "always_tfm" and np.isclose(h, 0.0375)


def test_flip_rate():
    assert flip_rate(_df()) == 0.5
    # gaps are +0.10, -0.05, -0.10, +0.10; margin 0.06 drops the 0.05 row, leaving tfm, gbdt, tfm
    assert flip_rate(_df(), margin=0.06) == pytest.approx(1 / 3)


def test_gate_requires_both_flip_and_headroom():
    g = gate(_df(), min_flip=0.2, min_headroom=0.01)
    assert g["go"] is True
    assert gate(_df(), min_flip=0.6)["go"] is False
    assert gate(_df(), min_headroom=0.05)["go"] is False


def test_bootstrap_ci_brackets_mean_and_cluster_is_wider():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(6), 50)
    values = rng.normal(size=300) * 0.1 + groups * 0.05  # strong group effect
    lo, hi = bootstrap_ci(values)
    clo, chi = bootstrap_ci(values, groups=groups)
    assert lo < values.mean() < hi
    assert (chi - clo) > (hi - lo)


def test_summarize_rules_columns_and_order():
    s = summarize_rules(_df(), ["r", "always_tfm"], n_boot=200)
    assert list(s["rule"]) == ["r", "always_tfm"]
    assert s.loc[0, "correct_pick_rate"] == 1.0
    assert {"mean_regret", "ci_lo", "ci_hi", "n_scenarios"} <= set(s.columns)


def test_signal_gap_correlation_sign():
    d = _df()
    d["sig"] = d["gap"] * 2 + 1
    out = signal_gap_correlations(d, ["sig"])
    assert out.loc[0, "spearman_rho"] == pytest.approx(1.0)


def test_leave_one_dataset_out_never_trains_on_held_out_dataset():
    rng = np.random.default_rng(0)
    n = 80
    df = pd.DataFrame({
        "dataset": np.repeat(list("abcd"), n // 4),
        "disagreement": rng.random(n), "domain_auc": rng.random(n),
    })
    df["auc_tfm"] = 0.8
    df["auc_gbdt"] = np.where(df["disagreement"] > 0.5, 0.9, 0.7)  # gbdt wins when models disagree
    picks = leave_one_dataset_out(df, ThresholdSelector)
    assert (picks == np.where(df["disagreement"] > 0.5, "gbdt", "tfm")).mean() > 0.9


def test_within_dataset_diagnostics_separate_dataset_effects_from_shift_effects():
    # dataset a: tfm usually wins but loses once (by 0.06). dataset b: gbdt always wins.
    d = pd.DataFrame({
        "dataset": ["a"] * 4 + ["b"] * 4,
        "auc_tfm": [0.9, 0.9, 0.9, 0.7] + [0.6] * 4,
        "auc_gbdt": [0.8, 0.8, 0.8, 0.76] + [0.8] * 4,
    })
    d["pick_always_tfm"], d["pick_always_gbdt"] = "tfm", "gbdt"
    d = add_oracle_and_regret(d, ["always_tfm", "always_gbdt"])
    assert flip_rate(d) == pytest.approx(3 / 8)  # overall: 3 tfm wins vs 5 gbdt wins, so 3 flips from the majority
    assert within_dataset_flip_rate(d) == pytest.approx(1 / 8)  # only the single odd scenario in dataset a
    assert headroom_within_dataset(d) == pytest.approx(0.06 / 8)
