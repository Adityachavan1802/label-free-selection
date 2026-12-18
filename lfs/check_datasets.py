"""Check which OpenML tables download and look usable.

    python -m lfs.check_datasets                  # the default list
    python -m lfs.check_datasets 31 1590 44       # your own ids

Prints name, size, positive-class share and a verdict per table. Needs internet (run it in Colab).
"""
import sys

from .datasets import load_pool

DEFAULT_IDS = [31, 1590, 1461, 1489, 44, 1471, 4534, 37]


def main(argv=None):
    ids = [int(a) for a in (argv if argv is not None else sys.argv[1:])] or DEFAULT_IDS
    ok = []
    for i in ids:
        try:
            X, y = load_pool(f"openml:{i}")
        except Exception as err:  # keep going: one broken table must not stop the check
            print(f"{i:6d}  FAILED  {type(err).__name__}: {str(err)[:90]}")
            continue
        pos = y.mean()
        usable = len(y) >= 1500 and 0.05 <= pos <= 0.95
        print(f"{i:6d}  rows={len(y):6d}  features={X.shape[1]:3d}  positive_share={pos:.2f}  "
              f"{'usable' if usable else 'SMALL OR VERY IMBALANCED (will skip many scenarios)'}")
        ok.append(i)
    print("\nDownloaded fine:", ok)


if __name__ == "__main__":
    main()
