import copy

import numpy as np
import pandas as pd
import pytest

from lfs import diagnose
from lfs.run import run
from lfs.scenarios import TargetLabels
from lfs.scoring import score_all


@pytest.fixture(scope="module")
def diag_cfg():
    return {
        "run_name": "diag", "backend": {"tfm": "mlp_standin", "gbdt": "catboost"},
        "tfm_params": {"max_iter": 80}, "catboost": {"iterations": 25, "depth": 3},
        "sizes": {"n_source": 300, "n_target": 300}, "signals": {"mmd_max_n": 150, "domain_max_n": 300},
        "datasets": ["syn_linear", "syn_noisy"],
        "shifts": {"none": [0], "covariate": [2.0], "concept": [0.4]},
        "seeds": [0, 1, 2],
    }


@pytest.fixture(scope="module")
def base_run(tmp_path_factory, diag_cfg):
    out = tmp_path_factory.mktemp("runs") / "base"
    run(diag_cfg, out)
    return out


def test_score_all_values_by_hand():
    y = np.array([0, 0, 1, 1])
    s = score_all({"tfm": np.array([.1, .2, .8, .9]), "gbdt": np.array([.6, .4, .3, .9])}, TargetLabels(y))
    assert s["auc"]["tfm"] == 1.0 and s["acc"]["tfm"] == 1.0
    assert s["acc"]["gbdt"] == 0.5 and s["logloss"]["tfm"] < s["logloss"]["gbdt"]


def test_results_include_extra_metrics(base_run):
    df = pd.read_csv(base_run / "results.csv")
    for c in ("ll_tfm", "ll_gbdt", "acc_tfm", "acc_gbdt"):
        assert c in df.columns and df[c].notna().all()


def test_shift_harm_sees_label_noise_but_not_nothing(base_run):
    df = diagnose.load_runs([base_run])
    df = df[df["dataset"] == "syn_linear"]  # syn_noisy has almost no signal to lose, so it is excluded here
    h = diagnose.shift_harm(df)
    concept = h[h["shift_type"] == "concept"].iloc[0]
    assert concept["excess_drop_tfm"] > 0.02 and concept["excess_drop_gbdt"] > 0.02  # label noise hurts both
    assert set(h["shift_type"]) == {"covariate", "concept"}  # the 'none' rows are the baseline, not a row


def test_rank_preservation_and_noise_floor(base_run):
    df = diagnose.load_runs([base_run])
    rp = diagnose.rank_preservation(df)
    assert 0 <= rp["agreement"] <= 1 and -1 <= rp["spearman_val_gap_vs_target_gap"] <= 1
    nf = diagnose.noise_floor(df)
    assert nf["available"] and nf["pooled_sd_of_gap"] > 0 and nf["threshold"] == pytest.approx(2 * nf["pooled_sd_of_gap"])


def test_noise_floor_needs_enough_no_shift_rows(base_run):
    df = diagnose.load_runs([base_run])
    few = df[(df["shift_type"] != "none") | (df["seed"] == 0)]
    assert diagnose.noise_floor(few)["available"] is False


def test_metric_check_reports_three_metrics(base_run):
    mc = diagnose.metric_check(diagnose.load_runs([base_run]))
    assert len(mc) == 3 and mc["headroom"].ge(0).all()


def test_per_model_cache_lets_a_tree_variant_reuse_tfm_predictions(tmp_path, diag_cfg):
    cache = tmp_path / "shared"
    a = run(diag_cfg, tmp_path / "a", cache_dir=cache)
    cfg_b = copy.deepcopy(diag_cfg)
    cfg_b["backend"]["gbdt"] = "random_forest"
    cfg_b["gbdt_params"] = {"n_estimators": 30}
    b = run(cfg_b, tmp_path / "b", cache_dir=cache)
    # same scenarios, same TFM predictions (reused from cache), different tree model
    assert np.allclose(a["auc_tfm"], b["auc_tfm"])
    assert np.allclose(a["fit_s_tfm"], b["fit_s_tfm"])  # cached fit time is carried over, so TFM was not refitted
    assert not np.allclose(a["auc_gbdt"], b["auc_gbdt"])
    assert not b["preds_cached"].any()  # the tree model had to be fitted


def test_learning_curve_orders_by_size(tmp_path, diag_cfg):
    dirs = []
    for n in (300, 120):
        cfg = copy.deepcopy(diag_cfg)
        cfg["sizes"] = {"n_source": n, "n_target": 200}
        cfg["shifts"] = {"none": [0]}
        run(cfg, tmp_path / f"lc_{n}")
        dirs.append(tmp_path / f"lc_{n}")
    curve = diagnose.learning_curve(dirs)
    assert list(curve["n_source_config"]) == [120, 300]
    assert curve["n_train_median"].is_monotonic_increasing and curve["headroom"].ge(0).all()


def test_pool_headroom_is_non_negative_and_names_models(tmp_path, diag_cfg):
    cache = tmp_path / "shared"
    dirs = []
    for name, model, params in (("trees", "catboost", {"iterations": 25, "depth": 3}),
                                ("forest", "random_forest", {"n_estimators": 30}),
                                ("linear", "logreg", {})):
        cfg = copy.deepcopy(diag_cfg)
        cfg["shifts"] = {"none": [0], "concept": [0.4]}
        cfg["backend"]["gbdt"] = model
        cfg["gbdt_params"] = params
        run(cfg, tmp_path / name, cache_dir=cache)
        dirs.append(tmp_path / name)
    res = diagnose.pool_headroom(dirs)
    assert res["headroom"] >= 0 and res["n_scenarios"] == 12
    assert set(res["mean_auc"]["model"]) == {"auc_tfm", "auc_forest", "auc_linear"} | {"auc_trees"}


def test_cli_writes_reports_and_charts(tmp_path, base_run):
    out = tmp_path / "d"
    assert diagnose.main(["existing", str(base_run), "--out", str(out)]) == 0
    assert (out / "existing.md").exists() and (out / "shift_harm.png").exists()
