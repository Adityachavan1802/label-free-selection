"""Exploratory check: do table traits line up with which model wins?

Usage (VS Code terminal, project folder):
    python scripts/table_traits.py runs\\real_openml\\results.csv runs\\real_openml_large\\results.csv

Uses the six OpenML tables and the traits printed by lfs.check_datasets.
With only six tables this is exploratory: report it as a first look, not a finding.
"""
import sys

import pandas as pd
from scipy.stats import spearmanr

# From the lfs.check_datasets output in this project
TRAITS = {
    "openml:1590": {"rows": 48842, "features": 14, "positive_share": 0.24},
    "openml:1461": {"rows": 45211, "features": 16, "positive_share": 0.12},
    "openml:1489": {"rows": 5404, "features": 5, "positive_share": 0.29},
    "openml:44": {"rows": 4601, "features": 57, "positive_share": 0.39},
    "openml:1471": {"rows": 14980, "features": 14, "positive_share": 0.45},
    "openml:4534": {"rows": 11055, "features": 30, "positive_share": 0.44},
}


def summarise(path):
    df = pd.read_csv(path)
    df = df[df["dataset"].isin(TRAITS)]
    df["gap"] = df["auc_tfm"] - df["auc_gbdt"]
    per = df.groupby("dataset").agg(
        scenarios=("gap", "size"),
        tfm_win_share=("gap", lambda g: (g > 0).mean()),
        mean_gap=("gap", "mean"),
    )
    traits = pd.DataFrame.from_dict(TRAITS, orient="index")
    return per.join(traits, how="inner")


def main(paths):
    for path in paths:
        t = summarise(path)
        print(f"\n=== {path}  ({len(t)} tables) ===")
        print(t.round(4).sort_values("mean_gap").to_string())
        print("\nSpearman correlation with the mean TabPFN-minus-CatBoost gap:")
        for trait in ["rows", "features", "positive_share"]:
            rho, p = spearmanr(t[trait], t["mean_gap"])
            print(f"  {trait:15s} rho={rho:+.3f}  p={p:.3f}")
    print("\nNote: six tables only, so treat any correlation as a first look.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1:])
