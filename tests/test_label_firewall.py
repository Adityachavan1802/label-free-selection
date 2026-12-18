"""The label firewall: target labels must be invisible until scoring.

Three independent checks:
 1. Structure: ScenarioInputs has no field that could hold target labels.
 2. Order: run_one() with booby-trapped labels shows nothing before scoring touched them
    (model prediction, signals and selection rules all ran while the labels were still sealed),
    and only scoring.score_models opened them, exactly once.
 3. Invariance: two scenarios with identical features but different target labels produce
    identical signals and identical picks.
"""
import inspect

import numpy as np
import pandas as pd

import lfs.run as run_mod
from lfs.scenarios import ScenarioInputs, TargetLabels, build_scenario
from lfs.selectors import stateless_selectors
from lfs.signals import extract_signals


class BoobyTrappedLabels(TargetLabels):
    """Records who opened it. Behaves like the real thing otherwise."""

    opened_by = []

    def reveal(self):
        BoobyTrappedLabels.opened_by.append(inspect.stack()[1].function)
        return super().reveal()


def test_inputs_have_no_target_label_field():
    fields = set(ScenarioInputs.__dataclass_fields__)
    assert not {f for f in fields if "target" in f and f != "target_X"}
    assert "target_y" not in fields and "y_target" not in fields


def test_labels_are_untouched_until_scoring(monkeypatch, tiny_cfg):
    BoobyTrappedLabels.opened_by = []
    seen_before_scoring = []

    real_build = run_mod.build_scenario

    def build_with_trap(*a, **k):
        inputs, labels = real_build(*a, **k)
        return inputs, BoobyTrappedLabels(labels.reveal())

    # (build_with_trap's own reveal() above is a plain call on the real object, not the trap)
    monkeypatch.setattr(run_mod, "build_scenario", build_with_trap)

    real_extract = run_mod.extract_signals

    def watch_extract(*a, **k):
        seen_before_scoring.append(list(BoobyTrappedLabels.opened_by))
        return real_extract(*a, **k)

    monkeypatch.setattr(run_mod, "extract_signals", watch_extract)

    row = run_mod.run_one(("syn_linear", "covariate", 1.0, 0), tiny_cfg, preds_dir=None)

    assert seen_before_scoring == [[]]  # nothing had opened the labels when signals were computed
    assert BoobyTrappedLabels.opened_by == ["score_models"]  # opened once, by the scorer only
    assert row["pick_lower_entropy"] in ("tfm", "gbdt")


def test_same_features_different_labels_give_identical_signals_and_picks(pool):
    X, y = pool
    a, la = build_scenario(X, y, "p", "concept", 0.0, seed=1, n_source=300, n_target=300)
    b, lb = build_scenario(X, y, "p", "concept", 0.4, seed=1, n_source=300, n_target=300)
    assert np.array_equal(a.target_X, b.target_X) and not np.array_equal(la.reveal(), lb.reveal())

    rng = np.random.default_rng(0)
    p = {"tfm": rng.random(len(a.target_X)), "gbdt": rng.random(len(a.target_X))}
    v = {"tfm": rng.random(len(a.val_y)), "gbdt": rng.random(len(a.val_y))}
    sig_a, _ = extract_signals(a, p, v)
    sig_b, _ = extract_signals(b, p, v)
    assert sig_a == sig_b
    for rule in stateless_selectors():
        assert list(rule.pick_df(pd.DataFrame([sig_a]))) == list(rule.pick_df(pd.DataFrame([sig_b])))


def test_signal_and_selector_functions_take_no_label_arguments():
    for fn in (extract_signals, *[s.pick_df for s in stateless_selectors()]):
        params = set(inspect.signature(fn).parameters)
        assert not {p for p in params if p in ("y", "target_y", "labels", "y_true")}, fn
