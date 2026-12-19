"""Scoring: the ONLY module that opens the sealed target labels.

Terms
  oracle         the model that actually scores higher on the target (needs target labels)
  regret         oracle score minus the score of the model a rule picked (0 = perfect pick)
  headroom       mean regret of the BEST fixed rule ("always one model"). It is how much a
                 perfect picker could gain. If it is tiny there is nothing to select.
  flip rate      share of scenarios where the winner differs from the overall majority winner
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from . import GBDT, TFM


def score_all(target_probs, labels):
    """ROC-AUC, log-loss and accuracy of each model on the target.

    This is the one place target labels are revealed (once). Returns {"auc": {...}, "logloss": {...},
    "acc": {...}}, each keyed by role. Log-loss is lower-is-better; the others higher-is-better.
    """
    y = labels.reveal()
    out = {"auc": {}, "logloss": {}, "acc": {}}
    for role, p in target_probs.items():
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        out["auc"][role] = float(roc_auc_score(y, p))
        out["logloss"][role] = float(log_loss(y, p, labels=[0, 1]))
        out["acc"][role] = float(accuracy_score(y, p > 0.5))
    return out


def score_models(target_probs, labels):
    """ROC-AUC of each model on the target (opens the labels through score_all)."""
    return score_all(target_probs, labels)["auc"]


def add_oracle_and_regret(df, rules):
    """Add `oracle`, `gap`, and for each rule `pick_<rule>` is expected to exist already;
    this adds `regret_<rule>` columns. Scores must be in auc_tfm / auc_gbdt."""
    df = df.copy()
    df["gap"] = df["auc_tfm"] - df["auc_gbdt"]
    df["oracle"] = np.where(df["gap"] > 0, TFM, GBDT)
    best = np.maximum(df["auc_tfm"], df["auc_gbdt"])
    for r in rules:
        chosen = np.where(df[f"pick_{r}"] == TFM, df["auc_tfm"], df["auc_gbdt"])
        df[f"regret_{r}"] = best - chosen
    return df


def bootstrap_ci(values, groups=None, n_boot=2000, seed=0, alpha=0.05):
    """95% bootstrap interval for a mean.

    With `groups` (e.g. dataset names) the groups are resampled as units, because scenarios
    from one dataset are not independent. That is the honest interval; with few datasets it
    is wide, and it should be.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, len(values), size=(n_boot, len(values)))
        means = values[idx].mean(1)
    else:
        groups = np.asarray(groups)
        uniq = np.unique(groups)
        by = {g: values[groups == g] for g in uniq}
        means = np.empty(n_boot)
        for b in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            means[b] = np.concatenate([by[g] for g in pick]).mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize_rules(df, rules, n_boot=2000):
    """One row per rule: mean regret, cluster-bootstrap CI (by dataset), correct-pick rate."""
    rows = []
    for r in rules:
        reg = df[f"regret_{r}"].to_numpy()
        lo, hi = bootstrap_ci(reg, groups=df["dataset"].to_numpy(), n_boot=n_boot)
        rows.append({
            "rule": r,
            "mean_regret": reg.mean(),
            "ci_lo": lo,
            "ci_hi": hi,
            "correct_pick_rate": float((df[f"pick_{r}"] == df["oracle"]).mean()),
            "n_scenarios": len(df),
        })
    return pd.DataFrame(rows).sort_values("mean_regret").reset_index(drop=True)


def headroom(df):
    """Mean regret of the best fixed rule, and which rule that is."""
    fixed = {r: df[f"regret_{r}"].mean() for r in (f"always_{TFM}", f"always_{GBDT}")}
    best = min(fixed, key=fixed.get)
    return float(fixed[best]), best


def flip_rate(df, margin=0.0):
    """Share of scenarios where the winner is not the overall majority winner.

    With margin > 0, only scenarios where |gap| > margin count, so noise-level wins don't inflate it.
    """
    d = df[df["gap"].abs() > margin]
    if len(d) == 0:
        return 0.0
    majority = d["oracle"].value_counts().idxmax()
    return float((d["oracle"] != majority).mean())


def _dataset_majority_winner(df):
    return df.groupby("dataset")["oracle"].agg(lambda s: s.value_counts().idxmax())


def within_dataset_flip_rate(df):
    """Share of scenarios where the winner differs from that dataset's usual winner.

    Isolates flips caused by the shift/seed from flips caused by simply being a different dataset
    (which a per-dataset choice, or source validation, already handles).
    """
    return float((df["oracle"] != df["dataset"].map(_dataset_majority_winner(df))).mean())


def headroom_within_dataset(df):
    """Mean regret of 'always the model that usually wins on this dataset'.

    A stricter headroom: the opportunity left for a selector even after someone has picked the
    best model per dataset. Needs target scores to compute, so it is a diagnostic, not a rule.
    """
    usual = df["dataset"].map(_dataset_majority_winner(df))
    chosen = np.where(usual == TFM, df["auc_tfm"], df["auc_gbdt"])
    return float((np.maximum(df["auc_tfm"], df["auc_gbdt"]) - chosen).mean())


def gate(df, min_flip=0.20, min_headroom=0.01):
    """Week-2 go/no-go gate. Thresholds are placeholders to agree with the guide.

    The decision uses flip_rate and headroom_auc only. The two within_dataset_* numbers are
    diagnostics reported beside it: they show how much of the opportunity survives once the
    dataset itself is accounted for.
    """
    h, which = headroom(df)
    f = flip_rate(df)
    return {
        "flip_rate": f,
        "flip_rate_margin_0.01": flip_rate(df, 0.01),
        "headroom_auc": h,
        "best_fixed_rule": which,
        "within_dataset_flip_rate": within_dataset_flip_rate(df),
        "headroom_within_dataset_auc": headroom_within_dataset(df),
        "min_flip": min_flip,
        "min_headroom": min_headroom,
        "go": bool(f >= min_flip and h >= min_headroom),
        "n_scenarios": len(df),
    }


def signal_gap_correlations(df, signals):
    """Spearman correlation between each signal and the true gap (auc_tfm - auc_gbdt)."""
    rows = []
    for s in signals:
        if df[s].nunique() < 2:
            continue
        rho, p = spearmanr(df[s], df["gap"])
        rows.append({"signal": s, "spearman_rho": rho, "p_value": p})
    out = pd.DataFrame(rows)
    return out.reindex(out["spearman_rho"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def leave_one_dataset_out(df, make_selector):
    """Fit a learned rule on all datasets but one, pick on the held-out dataset. Returns picks."""
    picks = pd.Series(index=df.index, dtype=object)
    for ds in df["dataset"].unique():
        test = df["dataset"] == ds
        sel = make_selector().fit(df[~test])
        picks[test] = sel.pick_df(df[test])
    return picks.to_numpy()


def leave_one_shift_type_out(df, make_selector):
    """Same, holding out one whole shift type at a time (including the 'none' control)."""
    picks = pd.Series(index=df.index, dtype=object)
    for st in df["shift_type"].unique():
        test = df["shift_type"] == st
        sel = make_selector().fit(df[~test])
        picks[test] = sel.pick_df(df[test])
    return picks.to_numpy()
