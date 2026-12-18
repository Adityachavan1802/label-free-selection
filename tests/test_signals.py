import numpy as np

from lfs import GBDT, TFM
from lfs.scenarios import build_scenario
from lfs.signals import SIGNAL_NAMES, domain_auc, entropy_bits, extract_signals, mmd_rbf, psi


def test_entropy_bits_extremes():
    assert np.isclose(entropy_bits(0.5), 1.0)
    assert entropy_bits(0.0) < 1e-9 and entropy_bits(1.0) < 1e-9
    assert entropy_bits(0.9) < entropy_bits(0.7) < entropy_bits(0.5)


def test_psi_zero_for_same_and_large_for_shifted():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(2000, 3))
    assert psi(A, rng.normal(size=(2000, 3))) < 0.05
    assert psi(A, rng.normal(loc=1.5, size=(2000, 3))) > 0.5


def test_mmd_and_domain_auc_detect_shift():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(600, 4))
    same = rng.normal(size=(600, 4))
    moved = rng.normal(loc=1.0, size=(600, 4))
    assert abs(mmd_rbf(A, same)) < 0.02 < 0.05 < mmd_rbf(A, moved)
    assert 0.4 < domain_auc(A, same) < 0.6
    # Two Gaussians whose means differ by 1 in each of 4 dims are 2 apart, so even a perfect
    # classifier tops out near AUC 0.92. Require most of that ceiling, not 0.9.
    assert domain_auc(A, moved) > 0.85


def test_extract_signals_complete_and_disagreement_zero_when_models_agree(pool):
    X, y = pool
    inp, _ = build_scenario(X, y, "p", "none", 0, seed=0, n_source=300, n_target=300)
    rng = np.random.default_rng(0)
    p = rng.random(len(inp.target_X))
    v = np.clip(inp.val_y * 0.6 + 0.2 + 0.05 * rng.normal(size=len(inp.val_y)), 0, 1)
    sig, timing = extract_signals(inp, {TFM: p, GBDT: p}, {TFM: v, GBDT: v})
    assert set(sig) == set(SIGNAL_NAMES)
    assert sig["disagreement"] == 0 and sig["prob_gap"] == 0
    assert sig["d_entropy"] == 0 and sig["d_val_auc"] == 0
    assert set(timing) == {"psi", "mmd", "domain_auc"}
