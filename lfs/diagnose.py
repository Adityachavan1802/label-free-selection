"""Why did label-free selection fail? Seven checks, each answering one possible reason.

    python -m lfs.diagnose existing runs/real_openml runs/real_openml_large --out diagnosis
    python -m lfs.diagnose curve   runs/lc_250 runs/lc_500 runs/lc_1000 ... --out diagnosis
    python -m lfs.diagnose pool    runs/real_openml runs/pool_rf runs/pool_logreg runs/pool_tuned --out diagnosis

`existing` needs no GPU: it reads results.csv files you already have.

 1  Were the shifts harmful?          shift_harm        AUC drop from source validation to target, per shift/severity
 2  Do shifts reorder the models?     rank_preservation does the model that wins on source also win on target?
 3  Are the flips just noise?         noise_floor       seed-to-seed spread of the gap with no shift at all
 4  Is it the table-size regime?      learning_curve    gap and winner share as training size grows
 5  Is CatBoost under-tuned?          pool_headroom     add a tuned CatBoost run to the pool
 6  Is the model pool too narrow?     pool_headroom     add RF / logistic regression / tuned trees to the pool
 7  Is ROC-AUC the wrong yardstick?   metric_check      repeat the gate with log-loss and accuracy

Each function returns plain pandas objects so the numbers can be quoted; the CLI also writes
diagnosis.md and PNG charts.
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
from scipy.stats import spearmanr  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # slot 1 = foundation model (TabPFN), slot 2 = tree model


def load_runs(run_dirs):
    """Concatenate results.csv from several run folders and tag each row with its run name."""
    frames = []
    for d in run_dirs:
        d = Path(d)
        df = pd.read_csv(d / "results.csv")
        df["run"] = d.name
        if "gap" not in df:
            df["gap"] = df["auc_tfm"] - df["auc_gbdt"]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _keys(df):
    """Group by run as well as dataset when several runs are combined, so runs with different
    sizes or models are never averaged together."""
    return ["run", "dataset"] if "run" in df.columns else ["dataset"]


# ------------------------------------------------------------------ 1. were the shifts harmful?
def shift_harm(df):
    """Mean AUC drop from source validation to target, minus the same drop with no shift.

    The 'none' rows measure the baseline gap between a validation split and a target sample, so
    subtracting it leaves the damage done by the shift itself. If the excess drop is near zero,
    the shift did not hurt either model, and nothing can flip.
    """
    d = df.copy()
    d["drop_tfm"] = d["val_auc_tfm"] - d["auc_tfm"]
    d["drop_gbdt"] = d["val_auc_gbdt"] - d["auc_gbdt"]
    keys = _keys(d)
    base = d[d["shift_type"] == "none"].groupby(keys)[["drop_tfm", "drop_gbdt"]].mean()
    for m in ("tfm", "gbdt"):
        offset = d.join(base[f"drop_{m}"].rename("_base"), on=keys)["_base"].fillna(0.0)
        d[f"excess_{m}"] = d[f"drop_{m}"] - offset
    g = (d[d["shift_type"] != "none"]
         .groupby(["shift_type", "severity"])
         .agg(domain_auc=("domain_auc", "mean"), excess_drop_tfm=("excess_tfm", "mean"),
              excess_drop_gbdt=("excess_gbdt", "mean"), mean_gap=("gap", "mean"), n=("gap", "size"))
         .reset_index())
    return g


# ------------------------------------------------------------------ 2. do shifts reorder the models?
def rank_preservation(df):
    """How often the model that wins on source validation also wins on the target.

    High agreement means the shift rarely changes which model is better, so 'pick by source
    validation' is already (nearly) the best label-free rule.
    """
    ok = df["d_val_auc"] != 0
    id_winner_is_tfm = df.loc[ok, "d_val_auc"] > 0
    target_winner_is_tfm = df.loc[ok, "gap"] > 0
    agree = (id_winner_is_tfm == target_winner_is_tfm)
    rho = spearmanr(df["d_val_auc"], df["gap"])[0]
    by_shift = (df.loc[ok].assign(agree=agree).groupby("shift_type")["agree"].mean().rename("agreement"))
    return {"agreement": float(agree.mean()), "spearman_val_gap_vs_target_gap": float(rho),
            "by_shift_type": by_shift.reset_index()}


# ------------------------------------------------------------------ 3. are the flips just noise?
def noise_floor(df, k=2.0):
    """Seed-to-seed spread of the TabPFN-minus-CatBoost gap when there is NO shift.

    Pooled standard deviation of the gap around each dataset's own mean, over the 'none' rows.
    A winner change smaller than k x this spread is indistinguishable from resampling noise.
    """
    keys = _keys(df)
    none = df[df["shift_type"] == "none"]
    counts = none.groupby(keys)["gap"].transform("size")
    none = none[counts >= 2]
    if len(none) < 6:
        return {"available": False, "reason": "need >= 2 no-shift seeds per dataset (6+ rows) to estimate noise"}
    resid = none["gap"] - none.groupby(keys)["gap"].transform("mean")
    dof = len(none) - len(none.groupby(keys))
    sd = float(np.sqrt((resid ** 2).sum() / dof))
    flips = flip_anatomy(df)
    return {
        "available": True, "pooled_sd_of_gap": sd, "threshold": k * sd, "n_no_shift_rows": int(len(none)),
        "share_of_all_gaps_below_threshold": float((df["gap"].abs() < k * sd).mean()),
        "share_of_flips_below_threshold": float((flips["gap"].abs() < k * sd).mean()) if len(flips) else float("nan"),
        "n_flips": int(len(flips)),
    }


def flip_anatomy(df):
    """Scenarios where the winner differs from that dataset's usual winner, largest gap first."""
    keys = _keys(df)
    usual_tfm = df.groupby(keys)["gap"].transform(lambda g: (g > 0).mean() >= 0.5)
    flips = df[(df["gap"] > 0) != usual_tfm]
    cols = [c for c in ("run", "dataset", "shift_type", "severity", "seed", "auc_tfm", "auc_gbdt", "gap") if c in flips]
    return flips[cols].reindex(flips["gap"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# ------------------------------------------------------------------ 4. table-size regime
def learning_curve(run_dirs):
    """Per training size: mean AUC of each model, mean gap, TabPFN win share, flip rate, headroom."""
    rows = []
    for d in run_dirs:
        d = Path(d)
        df = pd.read_csv(d / "results.csv")
        df["gap"] = df["auc_tfm"] - df["auc_gbdt"]
        meta = json.loads((d / "meta.json").read_text())
        n_cfg = (meta["config"].get("sizes") or {}).get("n_source")
        tfm_wins = (df["gap"] > 0)
        majority_tfm = tfm_wins.mean() >= 0.5
        regret_fixed_tfm = df["gap"].clip(upper=0).abs().mean()      # loss from always choosing tfm
        regret_fixed_gbdt = df["gap"].clip(lower=0).mean()           # loss from always choosing gbdt
        rows.append({
            "run": d.name, "n_source_config": n_cfg, "n_train_median": float(df["n_train"].median()),
            "auc_tfm": df["auc_tfm"].mean(), "auc_gbdt": df["auc_gbdt"].mean(), "mean_gap": df["gap"].mean(),
            "tfm_win_share": float(tfm_wins.mean()),
            "flip_rate": float((tfm_wins != majority_tfm).mean()),
            "headroom": float(min(regret_fixed_tfm, regret_fixed_gbdt)), "n": len(df),
        })
    return pd.DataFrame(rows).sort_values("n_train_median").reset_index(drop=True)


# ------------------------------------------------------------------ 5 + 6. tuning and wider pool
def pool_headroom(run_dirs):
    """Merge runs that share scenarios (same data, seeds, sizes) into one wider model pool.

    The first run supplies TabPFN's AUC; every run supplies its tree-slot model as another pool
    member, named after the run. Headroom = mean AUC of a perfect per-scenario pick minus the
    mean AUC of the best single model.
    """
    merged = None
    for i, d in enumerate(run_dirs):
        d = Path(d)
        df = pd.read_csv(d / "results.csv")
        cols = ["scenario_id", "dataset", "shift_type", "severity", "seed"]
        part = df[cols + (["auc_tfm"] if i == 0 else [])].copy()
        part[f"auc_{d.name}"] = df["auc_gbdt"].to_numpy()
        merged = part if merged is None else merged.merge(part[["scenario_id", f"auc_{d.name}"]], on="scenario_id", how="inner")
    model_cols = [c for c in merged.columns if c.startswith("auc_")]
    scores = merged[model_cols]
    means = scores.mean().sort_values(ascending=False)
    best_fixed = means.index[0]
    oracle_mean = scores.max(axis=1).mean()
    winners = scores.idxmax(axis=1).value_counts(normalize=True).rename("win_share")
    return {
        "n_scenarios": len(merged), "mean_auc": means.rename("mean_auc").reset_index().rename(columns={"index": "model"}),
        "best_fixed_model": best_fixed, "headroom": float(oracle_mean - means.iloc[0]),
        "win_share": winners.reset_index().rename(columns={"index": "model", "auc_label": "model"}),
        "merged": merged,
    }


# ------------------------------------------------------------------ 7. metric choice
def metric_check(df):
    """Repeat the winner-flip and headroom numbers using accuracy and log-loss instead of ROC-AUC."""
    out = []
    for name, gap in (("roc_auc", df["auc_tfm"] - df["auc_gbdt"]),
                      ("accuracy", df["acc_tfm"] - df["acc_gbdt"]) if "acc_tfm" in df else (None, None),
                      ("log_loss (lower is better)", df["ll_gbdt"] - df["ll_tfm"]) if "ll_tfm" in df else (None, None)):
        if name is None or gap.isna().all():
            continue
        tfm_wins = gap > 0
        majority_tfm = tfm_wins.mean() >= 0.5
        out.append({
            "metric": name, "tfm_win_share": float(tfm_wins.mean()),
            "flip_rate": float((tfm_wins != majority_tfm).mean()),
            "headroom": float(min(gap.clip(upper=0).abs().mean(), gap.clip(lower=0).mean())),
        })
    return pd.DataFrame(out)


# ------------------------------------------------------------------ charts
def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_shift_harm(harm, path):
    shifts = [s for s in ("covariate", "label", "concept") if s in set(harm["shift_type"])]
    fig, axes = plt.subplots(1, len(shifts), figsize=(4.2 * len(shifts), 3.8), facecolor=SURFACE, squeeze=False)
    for ax, s in zip(axes[0], shifts):
        h = harm[harm["shift_type"] == s]
        ax.plot(h["severity"], h["excess_drop_tfm"], "o-", color=BLUE, label="TabPFN (foundation model)")
        ax.plot(h["severity"], h["excess_drop_gbdt"], "o-", color=ORANGE, label="CatBoost (trees)")
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(f"{s} shift", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("severity", color=INK2, fontsize=9)
        _style(ax)
    axes[0][0].set_ylabel("extra AUC lost to the shift", color=INK2, fontsize=9)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle("Did the shifts hurt the models?", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_learning_curve(curve, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.8), facecolor=SURFACE)
    a.plot(curve["n_train_median"], curve["auc_tfm"], "o-", color=BLUE, label="TabPFN")
    a.plot(curve["n_train_median"], curve["auc_gbdt"], "o-", color=ORANGE, label="CatBoost")
    a.set_xscale("log")
    a.set_xlabel("training rows", color=INK2, fontsize=9)
    a.set_ylabel("mean target ROC-AUC", color=INK2, fontsize=9)
    a.legend(frameon=False, fontsize=9, labelcolor=INK2)
    a.set_title("Accuracy by training size", color=INK, fontsize=11, loc="left")
    b.plot(curve["n_train_median"], curve["mean_gap"], "o-", color=BLUE)
    b.axhline(0, color=INK2, linewidth=0.8)
    b.set_xscale("log")
    b.set_xlabel("training rows", color=INK2, fontsize=9)
    b.set_ylabel("TabPFN minus CatBoost (AUC)", color=INK2, fontsize=9)
    b.set_title("Where does CatBoost catch up?", color=INK, fontsize=11, loc="left")
    for ax in (a, b):
        _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------ report
def _t(df, nd=4):
    return df.round(nd).to_string(index=False)


def report_existing(df):
    harm = shift_harm(df)
    rp = rank_preservation(df)
    nf = noise_floor(df)
    flips = flip_anatomy(df)
    mc = metric_check(df)
    L = ["# Why did selection fail? Checks on existing results", "",
         f"Scenarios: {len(df)} from runs: {', '.join(sorted(df['run'].unique()))}", "",
         "## 1. Were the shifts harmful?", "",
         "Extra AUC lost between source validation and target, beyond what an unshifted target loses.", "", _t(harm), "",
         "## 2. Do shifts reorder the two models?", "",
         f"- The model that wins on source validation also wins on the target in **{rp['agreement']:.1%}** of scenarios.",
         f"- Spearman correlation between the source-validation gap and the target gap: **{rp['spearman_val_gap_vs_target_gap']:.2f}**.", "",
         _t(rp["by_shift_type"]), ""]
    L += ["## 3. Are the winner changes just noise?", ""]
    if nf["available"]:
        L += [f"- With no shift, the TabPFN-minus-CatBoost gap varies by about **{nf['pooled_sd_of_gap']:.4f}** AUC from seed to seed "
              f"({nf['n_no_shift_rows']} no-shift rows).",
              f"- Gaps smaller than 2 x that ({nf['threshold']:.4f}) cannot be told from noise. "
              f"**{nf['share_of_all_gaps_below_threshold']:.0%}** of all scenarios, and "
              f"**{nf['share_of_flips_below_threshold']:.0%}** of the {nf['n_flips']} flips, are below it."]
    else:
        L += [f"- Not computed: {nf['reason']}."]
    L += ["", "Largest winner changes:", "", _t(flips.head(10)), "", "## 7. Is ROC-AUC the wrong yardstick?", ""]
    L += [_t(mc) if len(mc) else "Accuracy and log-loss columns are missing from these results (older runs). "
          "Rerun with this version of the code to include them.", ""]
    return "\n".join(L), harm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("existing", "curve", "pool"):
        p = sub.add_parser(name)
        p.add_argument("runs", nargs="+")
        p.add_argument("--out", default="diagnosis")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.cmd == "existing":
        df = load_runs(args.runs)
        text, harm = report_existing(df)
        plot_shift_harm(harm, out / "shift_harm.png")
        (out / "existing.md").write_text(text)
    elif args.cmd == "curve":
        curve = learning_curve(args.runs)
        plot_learning_curve(curve, out / "learning_curve.png")
        text = "# Learning curve: does CatBoost catch up as tables grow?\n\n" + _t(curve) + "\n"
        (out / "curve.md").write_text(text)
    else:
        res = pool_headroom(args.runs)
        text = (f"# Wider model pool ({res['n_scenarios']} shared scenarios)\n\n"
                f"Best single model: **{res['best_fixed_model']}**. Headroom of a perfect per-scenario pick over it: "
                f"**{res['headroom']:.4f}** ROC-AUC.\n\nMean AUC per model:\n\n" + _t(res["mean_auc"]) +
                "\n\nShare of scenarios each model wins:\n\n" + _t(res["win_share"]) + "\n")
        (out / "pool.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
