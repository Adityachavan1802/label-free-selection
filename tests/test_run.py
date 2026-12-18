import numpy as np
import pandas as pd

from lfs.run import expand_scenarios, run, run_one


def test_expand_scenarios_counts(tiny_cfg):
    assert len(expand_scenarios(tiny_cfg)) == 4  # 1 dataset x (1+1+1+1 shift settings) x 1 seed
    tiny_cfg["seeds"] = [0, 1]
    assert len(expand_scenarios(tiny_cfg)) == 8


def test_run_writes_results_with_expected_columns(tmp_path, tiny_cfg):
    df = run(tiny_cfg, tmp_path)
    assert (tmp_path / "results.csv").exists() and (tmp_path / "meta.json").exists()
    for col in ("scenario_id", "domain_auc", "entropy_tfm", "disagreement", "auc_tfm", "auc_gbdt",
                "oracle", "pick_lower_entropy", "regret_lower_entropy", "regret_always_tfm"):
        assert col in df.columns
    assert len(df) == 4 and (df[[c for c in df if c.startswith("regret_")]] >= -1e-12).all().all()


def test_meta_flags_standin(tmp_path, tiny_cfg):
    import json

    run(tiny_cfg, tmp_path)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["standin"] is True and "TabPFN" in meta["standin_warning"]


def test_second_run_uses_cached_predictions_and_gives_same_numbers(tmp_path, tiny_cfg):
    first = run(tiny_cfg, tmp_path)
    second = run(tiny_cfg, tmp_path)
    assert second["preds_cached"].all() and not first["preds_cached"].any()
    assert np.allclose(first["auc_tfm"], second["auc_tfm"]) and np.allclose(first["entropy_gbdt"], second["entropy_gbdt"])


def test_infeasible_scenarios_are_skipped_and_reported(tmp_path, tiny_cfg, monkeypatch):
    import lfs.run as run_mod

    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4))
    y = np.zeros(600, dtype=int)
    y[:25] = 1  # ~12 positives per half: below the 20-per-class minimum for scoring ROC-AUC
    monkeypatch.setattr(run_mod, "load_pool", lambda name: (X, y))
    df = run_mod.run(tiny_cfg, tmp_path)
    assert len(df) == 0
    skipped = pd.read_csv(tmp_path / "skipped.csv")
    assert len(skipped) == 4 and skipped["reason"].str.contains("fewer than").all()


def test_mixed_feasible_and_infeasible_keeps_the_feasible_ones(tmp_path, tiny_cfg, monkeypatch):
    import lfs.run as run_mod

    real = run_mod.load_pool
    rng = np.random.default_rng(0)
    bad_X, bad_y = rng.normal(size=(600, 4)), np.zeros(600, dtype=int)
    bad_y[:25] = 1
    tiny_cfg["datasets"] = ["syn_linear", "bad"]
    monkeypatch.setattr(run_mod, "load_pool", lambda name: (bad_X, bad_y) if name == "bad" else real(name))
    df = run_mod.run(tiny_cfg, tmp_path)
    assert set(df["dataset"]) == {"syn_linear"} and len(df) == 4
    assert len(pd.read_csv(tmp_path / "skipped.csv")) == 4


def test_random_rule_is_actually_random(tmp_path, tiny_cfg):
    tiny_cfg["seeds"] = [0, 1, 2]  # 12 scenarios
    df = run(tiny_cfg, tmp_path)
    assert set(df["pick_random"]) == {"tfm", "gbdt"}
