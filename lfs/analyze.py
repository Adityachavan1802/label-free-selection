"""Turn runs/<name>/results.csv into the week-2 go/no-go numbers, the rule comparison, and plots.

    python -m lfs.analyze runs/pilot_offline
    python -m lfs.analyze runs/pilot_offline --min-flip 0.2 --min-headroom 0.01

Writes into the run folder: report.md, gate.json, rules.csv, signal_correlations.csv,
win_share.csv, regret_by_rule.png, signal_vs_gap.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import GBDT, TFM  # noqa: E402
from .scoring import (add_oracle_and_regret, flip_rate, gate, leave_one_dataset_out,  # noqa: E402
                      leave_one_shift_type_out, signal_gap_correlations, summarize_rules)
from .selectors import MetaSelector, RandomSelector, ThresholdSelector, stateless_selectors  # noqa: E402

# Chart colours: categorical slots 1 and 2 of the reference palette (blue, orange), light surface.
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"

CORR_SIGNALS = ("psi", "mmd", "domain_auc", "disagreement", "prob_gap", "d_entropy", "d_marg_entropy",
                "d_conf", "d_val_auc", "d_label_shift", "label_shift_tfm", "label_shift_gbdt")


def add_learned_picks(df):
    """Learned rules are always scored on data they were NOT fitted on (held-out dataset / shift type)."""
    df = df.copy()
    df["pick_threshold_heldout_dataset"] = leave_one_dataset_out(df, ThresholdSelector)
    df["pick_meta_heldout_dataset"] = leave_one_dataset_out(df, MetaSelector)
    df["pick_threshold_heldout_shift"] = leave_one_shift_type_out(df, ThresholdSelector)
    df["pick_meta_heldout_shift"] = leave_one_shift_type_out(df, MetaSelector)
    return df


def win_share(df):
    """Share of scenarios in which the foundation-model slot wins, by dataset and shift type."""
    t = df.assign(tfm_wins=(df["oracle"] == TFM).astype(float)).pivot_table(
        index="dataset", columns="shift_type", values="tfm_wins", aggfunc="mean")
    t["all_shifts"] = df.assign(tfm_wins=(df["oracle"] == TFM).astype(float)).groupby("dataset")["tfm_wins"].mean()
    return t


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_regret(rules_df, headroom_value, path, title_suffix=""):
    d = rules_df.sort_values("mean_regret", ascending=False)  # best rule ends up on top
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.6), facecolor=SURFACE)
    y = np.arange(len(d))
    ax.hlines(y, d["ci_lo"], d["ci_hi"], color=BLUE, linewidth=2, alpha=0.55)
    ax.plot(d["mean_regret"], y, "o", color=BLUE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.axvline(headroom_value, color=ORANGE, linewidth=1.5, linestyle="--")
    ax.text(headroom_value, len(d) - 0.35, " best fixed rule", color=INK2, fontsize=9, va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels(d["rule"], color=INK, fontsize=10)
    ax.set_xlabel("mean selection regret (ROC-AUC points lost vs the oracle; lower is better)", color=INK2, fontsize=9)
    ax.set_title("Regret by selection rule" + title_suffix, color=INK, fontsize=12, loc="left", pad=22)
    ax.set_xlim(left=0)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_signal_vs_gap(df, corr, path, top=4):
    sigs = list(corr["signal"].head(top))
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), facecolor=SURFACE)
    for ax, s in zip(axes.ravel(), sigs):
        ax.scatter(df[s], df["gap"], s=14, color=BLUE, alpha=0.45, linewidths=0)
        ax.axhline(0, color=INK2, linewidth=0.8)
        rho = corr.loc[corr["signal"] == s, "spearman_rho"].iloc[0]
        ax.set_title(f"{s}  (Spearman {rho:+.2f})", color=INK, fontsize=10, loc="left")
        ax.set_xlabel(s, color=INK2, fontsize=9)
        ax.set_ylabel(f"auc_{TFM} − auc_{GBDT}", color=INK2, fontsize=9)
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.suptitle("Which label-free signals track the true gap between the two models?", color=INK, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def analyze(run_dir, min_flip=0.20, min_headroom=0.01, n_boot=2000):
    run_dir = Path(run_dir)
    df = pd.read_csv(run_dir / "results.csv")
    meta = json.loads((run_dir / "meta.json").read_text())

    stateless = [r.name for r in stateless_selectors()]
    df["pick_random"] = RandomSelector(0).pick_df(df)  # redraw over the whole table (older runs stored a constant)
    df = add_learned_picks(df)
    learned = [c[len("pick_"):] for c in df.columns if c.startswith("pick_") and c[5:] not in stateless]
    all_rules = stateless + learned
    df = add_oracle_and_regret(df, all_rules)

    g = gate(df, min_flip=min_flip, min_headroom=min_headroom)
    rules = summarize_rules(df, all_rules, n_boot=n_boot)
    corr = signal_gap_correlations(df, CORR_SIGNALS)
    wins = win_share(df)
    cost = df[["t_psi", "t_mmd", "t_domain_auc", "fit_s_tfm", "fit_s_gbdt"]].mean().rename("mean_seconds")

    (run_dir / "gate.json").write_text(json.dumps(g, indent=2))
    rules.to_csv(run_dir / "rules.csv", index=False)
    corr.to_csv(run_dir / "signal_correlations.csv", index=False)
    wins.to_csv(run_dir / "win_share.csv")
    plot_regret(rules, g["headroom_auc"], run_dir / "regret_by_rule.png")
    plot_signal_vs_gap(df, corr, run_dir / "signal_vs_gap.png")
    df.to_csv(run_dir / "results_scored.csv", index=False)

    report = render_report(meta, g, rules, corr, wins, cost, df)
    (run_dir / "report.md").write_text(report)
    return report, g


def _md(df, floatfmt=".3f"):
    return df.to_markdown(index=False, floatfmt=floatfmt) if hasattr(df, "to_markdown") and _has_tabulate() else df.to_string(index=False)


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def render_report(meta, g, rules, corr, wins, cost, df):
    lines = [f"# Run report: {meta.get('run_name')}", ""]
    if meta.get("standin"):
        lines += [f"> **WARNING: {meta['standin_warning']}**", ""]
    lines += [
        f"Scenarios scored: {g['n_scenarios']}  |  backend: {meta['backend']}", "",
        "## Week-2 go/no-go gate", "",
        f"- Winner flips in **{g['flip_rate']:.1%}** of scenarios (need >= {g['min_flip']:.0%}); "
        f"{g['flip_rate_margin_0.01']:.1%} if only gaps above 0.01 AUC count.",
        f"- Headroom (regret of the best fixed rule, `{g['best_fixed_rule']}`): **{g['headroom_auc']:.4f}** ROC-AUC "
        f"(need >= {g['min_headroom']}).",
        f"- Diagnostics (not part of the decision): winner differs from the dataset's usual winner in "
        f"**{g['within_dataset_flip_rate']:.1%}** of scenarios; headroom left after choosing the usual winner per dataset: "
        f"**{g['headroom_within_dataset_auc']:.4f}** ROC-AUC.",
        f"- Decision on these numbers: **{'GO' if g['go'] else 'NO-GO'}**"
        + ("  (stand-in model: this decision does NOT apply to TabPFN)" if meta.get("standin") else ""), "",
        "## Selection rules (mean regret; CI resamples whole datasets)", "",
        rules.round(4).to_string(index=False), "",
        "Learned rules (`threshold_*`, `meta_*`) are always scored on a dataset or shift type they were not fitted on.", "",
        "## Which signals track the true gap (Spearman vs auc_tfm - auc_gbdt)", "",
        corr.round(3).to_string(index=False), "",
        "## Share of scenarios the foundation-model slot wins", "",
        wins.round(2).to_string(), "",
        "## Compute cost (mean seconds per scenario)", "",
        cost.round(3).to_string(), "",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--min-flip", type=float, default=0.20)
    ap.add_argument("--min-headroom", type=float, default=0.01)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    report, _ = analyze(args.run_dir, args.min_flip, args.min_headroom, args.n_boot)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
