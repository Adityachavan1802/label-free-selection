"""The experiment loop.

    python -m lfs.run --config configs/pilot.yaml                # offline pipeline test
    python -m lfs.run --config configs/pilot.yaml --limit 1      # ONE scenario end to end
    python -m lfs.run --config configs/pilot.yaml --n-jobs 2

Per scenario: build -> fit both models on source -> predict target (no labels) -> signals
-> stateless selection rules -> score (the only step that opens target labels) -> one CSV row.
Target-probability predictions are cached in <out>/preds/ so a re-run skips refitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from . import GBDT, ROLES, TFM
from .datasets import load_pool
from .models import MODEL_CODE_VERSION, MODEL_REGISTRY, make_model
from .scenarios import build_scenario
from .scoring import add_oracle_and_regret, score_all
from .selectors import RandomSelector, stateless_selectors
from .signals import extract_signals


def expand_scenarios(cfg):
    """Cross product: dataset x (shift type, severity) x seed."""
    out = []
    for ds in cfg["datasets"]:
        for shift, severities in cfg["shifts"].items():
            for sev in severities:
                for seed in cfg["seeds"]:
                    out.append((ds, shift, float(sev), int(seed)))
    return out


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _lib_versions():
    import importlib.metadata as md

    def ver(p):
        try:
            return md.version(p)
        except md.PackageNotFoundError:
            return None

    return {p: ver(p) for p in ("scikit-learn", "catboost", "tabpfn", "numpy")}


def _role_params(cfg, role):
    if role == TFM:
        return cfg.get("tfm_params") or {}
    if "gbdt_params" in cfg:  # an explicit (possibly empty) setting wins over the legacy 'catboost' key
        return cfg["gbdt_params"] or {}
    return cfg.get("catboost") or {}


def _role_key(cfg, role):
    """A cached prediction is reused only if the model, its settings, the scenario sizes, the wrapper
    code and the library versions all match. Keyed per role, so changing only the tree-model settings
    does not force TabPFN to be refitted."""
    parts = {"model": cfg["backend"][role], "params": _role_params(cfg, role), "sizes": cfg.get("sizes"),
             "code": MODEL_CODE_VERSION, "libs": _lib_versions()}
    return hashlib.md5(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:8]


def _fit_predict(inputs, cfg, cache_dir):
    """Fit both models on source (or load cached predictions); return target and validation probabilities."""
    target_probs, val_probs, fit_time, all_cached = {}, {}, {}, True
    for role in (TFM, GBDT):
        cache_file = None
        if cache_dir is not None:
            cache_file = cache_dir / f"{_safe(inputs.scenario_id)}__{role}__{_role_key(cfg, role)}.npz"
        if cache_file is not None and cache_file.exists():
            z = np.load(cache_file)
            target_probs[role], val_probs[role], fit_time[role] = z["t"], z["v"], float(z["fit_s"])
            continue
        all_cached = False
        m = make_model(cfg["backend"][role], seed=inputs.seed, **_role_params(cfg, role))
        t0 = time.perf_counter()
        m.fit(inputs.train_X, inputs.train_y)
        target_probs[role] = m.predict_proba(inputs.target_X)  # features only: no labels exist here
        val_probs[role] = m.predict_proba(inputs.val_X)
        fit_time[role] = time.perf_counter() - t0
        if cache_file is not None:
            np.savez_compressed(cache_file, t=target_probs[role], v=val_probs[role], fit_s=fit_time[role])
    return target_probs, val_probs, fit_time[TFM], fit_time[GBDT], all_cached


def run_one(spec, cfg, preds_dir):
    dataset, shift, severity, seed = spec
    X, y = load_pool(dataset)
    sizes = cfg.get("sizes", {})
    try:
        inputs, sealed_labels = build_scenario(
            X, y, dataset, shift, severity, seed,
            n_source=sizes.get("n_source", 1000), n_target=sizes.get("n_target", 1000),
        )
    except ValueError as err:  # e.g. a small pool cannot supply enough rows of both classes
        return {"skipped": True, "scenario_id": f"{dataset}|{shift}|{severity:g}|seed{seed}", "reason": str(err)}
    t_probs, v_probs, fit_tfm, fit_gbdt, cached = _fit_predict(inputs, cfg, preds_dir)

    sig_cfg = cfg.get("signals", {})
    signals, timing = extract_signals(inputs, t_probs, v_probs,
                                      mmd_max_n=sig_cfg.get("mmd_max_n", 500),
                                      domain_max_n=sig_cfg.get("domain_max_n", 1000))

    row = {
        "scenario_id": inputs.scenario_id, "dataset": dataset, "shift_type": shift,
        "severity": severity, "seed": seed,
        "n_train": len(inputs.train_y), "n_target": len(inputs.target_X),
        **signals,
        **{f"t_{k}": v for k, v in timing.items()},
        "fit_s_tfm": fit_tfm, "fit_s_gbdt": fit_gbdt, "preds_cached": cached,
    }

    # Selection happens BEFORE scoring, from signals alone.
    sig_df = pd.DataFrame([signals])
    for rule in stateless_selectors():
        row[f"pick_{rule.name}"] = rule.pick_df(sig_df)[0]

    # Scoring: the only place the sealed target labels are opened.
    scores = score_all(t_probs, sealed_labels)
    row["auc_tfm"], row["auc_gbdt"] = scores["auc"][TFM], scores["auc"][GBDT]
    row["ll_tfm"], row["ll_gbdt"] = scores["logloss"][TFM], scores["logloss"][GBDT]
    row["acc_tfm"], row["acc_gbdt"] = scores["acc"][TFM], scores["acc"][GBDT]
    return row


def run(cfg, out_dir, limit=None, n_jobs=1, cache_dir=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir = Path(cache_dir) if cache_dir else out_dir / "preds"
    preds_dir.mkdir(parents=True, exist_ok=True)
    specs = expand_scenarios(cfg)
    if limit:
        specs = specs[:limit]
    t0 = time.perf_counter()
    if n_jobs == 1:
        rows = []
        for i, s in enumerate(specs, 1):
            rows.append(run_one(s, cfg, preds_dir))
            if i % 10 == 0 or i == len(specs):
                print(f"  {i}/{len(specs)} scenarios  ({time.perf_counter() - t0:.0f}s)", flush=True)
    else:
        rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_one)(s, cfg, preds_dir) for s in specs)
    skipped = [r for r in rows if r.get("skipped")]
    rows = [r for r in rows if not r.get("skipped")]
    if skipped:
        print(f"skipped {len(skipped)} infeasible scenarios (see skipped.csv)")
        pd.DataFrame(skipped).to_csv(out_dir / "skipped.csv", index=False)
    if not rows:
        print("no feasible scenarios; nothing to score")
        write_meta(cfg, out_dir, 0, time.perf_counter() - t0)
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Random must be drawn over the whole table: drawn one row at a time with a fixed seed it
    # returns the same coin flip every time (it was silently 'always gbdt' before this fix).
    df["pick_random"] = RandomSelector(0).pick_df(df)
    rules = [r.name for r in stateless_selectors()]
    df = add_oracle_and_regret(df, rules)
    df.to_csv(out_dir / "results.csv", index=False)
    write_meta(cfg, out_dir, len(df), time.perf_counter() - t0)
    return df


def write_meta(cfg, out_dir, n, seconds):
    import importlib.metadata as md

    def ver(p):
        try:
            return md.version(p)
        except md.PackageNotFoundError:
            return None

    standin = any(MODEL_REGISTRY[cfg["backend"][r]].is_standin for r in ROLES)
    meta = {
        "run_name": cfg.get("run_name"), "n_scenarios": n, "seconds": round(seconds, 1),
        "backend": cfg["backend"], "standin": standin,
        "standin_warning": ("A stand-in model replaced TabPFN. Results validate the pipeline only; "
                            "they say nothing about TabPFN.") if standin else None,
        "python": platform.python_version(),
        "libraries": {p: ver(p) for p in ("numpy", "pandas", "scikit-learn", "scipy", "catboost", "tabpfn", "torch")},
        "config": cfg,
    }
    (Path(out_dir) / "meta.json").write_text(json.dumps(meta, indent=2, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="output folder (default runs/<run_name>)")
    ap.add_argument("--limit", type=int, default=None, help="only run the first N scenarios")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--n-source", type=int, default=None, help="override sizes.n_source (learning-curve sweeps)")
    ap.add_argument("--n-target", type=int, default=None, help="override sizes.n_target")
    ap.add_argument("--cache-dir", default=None,
                    help="share cached predictions between runs (default <out>/preds). Predictions are keyed per "
                         "model and settings, so runs that only change the tree model reuse TabPFN's.")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg.setdefault("sizes", {})
    if args.n_source:
        cfg["sizes"]["n_source"] = args.n_source
    if args.n_target:
        cfg["sizes"]["n_target"] = args.n_target
    out = args.out or f"runs/{cfg['run_name']}"
    df = run(cfg, out, limit=args.limit, n_jobs=args.n_jobs, cache_dir=args.cache_dir)
    print(f"wrote {out}/results.csv  ({len(df)} scenarios)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
