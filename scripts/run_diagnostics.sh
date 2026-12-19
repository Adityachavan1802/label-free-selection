#!/usr/bin/env bash
# One command for all new diagnostic runs (needs the GPU + TabPFN key, like the real runs).
#   bash scripts/run_diagnostics.sh /content/drive/MyDrive/lfs_runs
# Safe to re-run after a disconnect: finished predictions are cached in $OUT/cache_diag.
# Takes roughly 40-60 minutes on a Colab T4 (the base run and the tuned CatBoost run take most of it).
set -euo pipefail
OUT=${1:-runs}
CFG=${CFG:-configs}
CACHE="$OUT/cache_diag"
mkdir -p "$OUT/pool" "$OUT/curve" "$OUT/diagnosis"

echo "== 1/4 base run: TabPFN + default CatBoost (fits TabPFN once, caches it)"
python -m lfs.run --config "$CFG/diag_base.yaml" --out "$OUT/pool/catboost_default" --cache-dir "$CACHE"

echo "== 2/4 other tree-model variants (reuse TabPFN's cached predictions)"
python -m lfs.run --config "$CFG/diag_catboost_tuned.yaml" --out "$OUT/pool/catboost_tuned" --cache-dir "$CACHE"
python -m lfs.run --config "$CFG/diag_random_forest.yaml" --out "$OUT/pool/random_forest" --cache-dir "$CACHE"
python -m lfs.run --config "$CFG/diag_logreg.yaml" --out "$OUT/pool/logreg" --cache-dir "$CACHE"

echo "== 3/4 wider-pool, tuning and metric checks"
python -m lfs.diagnose pool "$OUT"/pool/catboost_default "$OUT"/pool/catboost_tuned "$OUT"/pool/random_forest "$OUT"/pool/logreg --out "$OUT/diagnosis"
python -m lfs.diagnose existing "$OUT"/pool/catboost_default --out "$OUT/diagnosis"

echo "== 4/4 learning curve (TabPFN vs CatBoost as the training set grows)"
for n in 250 500 1000 2000 4000; do
  python -m lfs.run --config "$CFG/diag_curve.yaml" --n-source "$n" --out "$OUT/curve/n_$n" --cache-dir "$CACHE"
done
python -m lfs.diagnose curve "$OUT"/curve/n_* --out "$OUT/diagnosis"
echo "Done. Read $OUT/diagnosis/*.md and look at the PNG charts there."
