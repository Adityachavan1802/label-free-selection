# Label-free model selection under distribution shift

**Question.** When the data a model sees changes after training, can *unlabeled* target data tell us
whether a tabular foundation model (TabPFN) or a gradient-boosted tree model (CatBoost) will do better?

**How success is measured.** For every scenario we know which model really wins (the *oracle*, needs
target labels). A selection rule has to pick the winner without labels.
*Selection regret* = oracle score − score of the model the rule picked (ROC-AUC points; lower is better).
*Headroom* = regret of the best fixed rule ("always use model X"). If headroom is tiny there is nothing
to select, and the project switches to its fallback topic.

## Status (read this first)

| Part | State |
|---|---|
| Scenario builder (4 shift types), signals, selection rules, scoring, run loop, analysis | written, 63 unit tests pass |
| Label firewall (target labels invisible until scoring) | enforced by structure and by `tests/test_label_firewall.py` |
| Offline pilot (`configs/pilot.yaml`) | runs end to end, 320 scenarios in about 4 minutes on 2 CPUs |
| **Real TabPFN runs** | **not done.** The sandbox this was written in cannot download TabPFN's weights. `lfs/models.py::TabPFNModel` and `lfs/check_tabpfn.py` are written but have never been executed |
| **Real shifted datasets** (TableShift, OpenML) | **not done.** Same reason. `datasets.py` has loaders (`openml:<id>`, `load_tableshift_pair`) that have never been run |
| Dockerfile, GitHub Actions workflow | written, never run |

The offline pilot replaces TabPFN with a **stand-in** (an RBF-SVM or a small neural net). Its results
test the *code*. They say nothing about TabPFN, and every `report.md` carries a warning saying so.
**The week-2 go/no-go decision must come from a real TabPFN run.**

## Quick start

```bash
pip install -r requirements.txt          # or requirements-lock.txt for the exact tested versions
pip install --no-deps -e .
python -m pytest -q                      # 63 tests, about 35 s
python -m lfs.run --config configs/pilot.yaml --limit 1     # ONE scenario end to end (~3 s)
python -m lfs.run --config configs/pilot.yaml --n-jobs 2   # full offline pilot (~4 min)
python -m lfs.analyze runs/pilot_offline                    # gate, rule table, plots, report.md
```

## Running the real thing (Colab GPU or your own machine)

```python
!git clone <your repo url> && cd label-free-selection
!pip install -r requirements.txt -r requirements-tabpfn.txt
!pip install --no-deps -e .
!python -m lfs.check_tabpfn                       # must print OK before anything else
!python -m lfs.run --config configs/real_tabpfn.yaml --n-jobs 1
!python -m lfs.analyze runs/real_tabpfn
```

Then replace the synthetic datasets in `configs/real_tabpfn.yaml` with real tables (`openml:<data_id>`) and
add TableShift tasks as natural shifts. Natural shifts go through `build_natural_scenario`
in `lfs/scenarios.py` (already unit-testable with any two tables).

## How one scenario flows

```
pool of rows ──► build_scenario ──► ScenarioInputs  (source rows + labels, source val split, target FEATURES only)
                       │            TargetLabels    (sealed)
                       ▼
        fit CatBoost + TabPFN on source ──► predict target (features only)
                       ▼
        signals: PSI, MMD, domain-classifier AUC, entropy, confidence, disagreement, val AUC, ...
                       ▼
        selection rules pick "tfm" or "gbdt" from signals alone
                       ▼
        scoring.score_models opens the sealed labels ──► oracle, regret ──► one row in results.csv
```

Roles: `tfm` is the foundation-model slot (TabPFN in real runs), `gbdt` is the tree-model slot (CatBoost).
Which model fills each slot is one line in the YAML config.

## The label firewall

* `ScenarioInputs` has no field that can hold target labels; they live in a separate `TargetLabels` object.
* Only `scoring.score_models` calls `.reveal()`. `tests/test_label_firewall.py` swaps in a booby-trapped
  labels object and checks that nothing opened it before scoring, that the scorer opened it exactly once,
  that identical features with different target labels give identical signals and picks, and that no
  signal or rule function accepts a label argument.
* Selection rules may only read columns in `signals.SIGNAL_NAMES`; `selectors._check_features` refuses
  anything else (for example an `auc_*` score column).
* Learned rules (decision tree, logistic regression) are fitted on *training* scenarios, where target scores
  are known by design, and are always scored on a **held-out dataset or held-out shift type**.

## What is in the repo

```
configs/pilot.yaml            offline test, SVM stand-in for TabPFN
configs/pilot_mlp.yaml        offline test, neural-net stand-in (CatBoost wins ~96%: the gate says NO-GO)
configs/real_tabpfn.yaml      the real run
lfs/datasets.py               offline pools + OpenML / TableShift loaders (loaders untested)
lfs/scenarios.py              shift generators, label firewall
lfs/models.py                 CatBoost, TabPFN, and the two flagged stand-ins
lfs/signals.py                PSI, MMD, domain AUC, entropy, confidence, disagreement, ...
lfs/selectors.py              the rule ladder (fixed, source-val, entropy, threshold, meta-learner)
lfs/scoring.py                oracle, regret, headroom, flip rate, bootstrap CIs, held-out evaluation
lfs/run.py                    the experiment loop (caches predictions, skips infeasible scenarios)
lfs/analyze.py                gate, tables, plots, report.md
lfs/check_tabpfn.py           smoke test for the real TabPFN
tests/                        63 tests
runs/<name>/                  results.csv, meta.json (library versions, stand-in flag), report.md, plots
```

The proposal sketched a `src/` folder; the package is named `lfs/` instead so `python -m lfs.run` works
without path tricks. Same modules, same names.

## Why did selection fail? (diagnosis tools)

The real runs say one model (TabPFN) wins almost every scenario, so there is nothing to select. `lfs/diagnose.py`
tests seven possible reasons, each with its own number:

| Reason tested | Command | Needs GPU |
|---|---|---|
| 1 Shifts too mild to hurt either model | `python -m lfs.diagnose existing runs/<a> runs/<b>` | no |
| 2 Shifts do not reorder the models (source validation already picks the winner) | same | no |
| 3 Flips are within seed-to-seed noise | same | no |
| 4 Table-size regime (where does CatBoost catch up?) | `python -m lfs.diagnose curve runs/curve/n_*` | yes |
| 5 CatBoost was under-tuned | `python -m lfs.diagnose pool runs/pool/*` | yes |
| 6 Model pool too narrow (add random forest, logistic regression) | same | yes |
| 7 ROC-AUC is the wrong yardstick (log-loss, accuracy) | `existing` on a run made with this version | yes |

Items 4-7 are produced by one script: `bash scripts/run_diagnostics.sh <output folder>` (about an hour on a Colab T4;
safe to re-run after a disconnect because predictions are cached). Results land in `<output folder>/diagnosis/`.

## Design decisions worth knowing

* **The sample size is the number of scenarios, not rows.** Scenarios from one dataset are not independent,
  so confidence intervals resample whole datasets (wide with few datasets; that is the honest answer).
* **Concept shift here is synthetic** (labels flipped inside a region of feature space). Base main claims on
  real shifts once they are in.
* **Cached predictions** are keyed on config, wrapper code version and library versions, so a code change
  never silently reuses old predictions.
* **Infeasible scenarios** (a small pool cannot supply 20 rows of each class) are skipped and listed in
  `skipped.csv` rather than crashing the run.
* **PSI/MMD/domain AUC detect that data changed, not that a model got worse.** Whether they predict the
  gap is exactly what `signal_correlations.csv` measures.

## Next steps (maps to the proposal's timeline)

1. Run `check_tabpfn`, then `real_tabpfn.yaml`, then `analyze`. Bring the gate numbers (flip rate, headroom) to your guide.
2. Agree the gate thresholds with the guide (the defaults 20% flips and 0.01 AUC are placeholders).
3. Swap in real OpenML tables and TableShift tasks; keep a few datasets and one shift type fully held out.
4. If go: add the label-shift-corrected signals and widen the model pool (XGBoost, TabICL).
5. If no-go: widen the model pool once; otherwise switch to the fallback topic.
## Results

Three experiments ran with real TabPFN (v3.5 weights, TabPFN 10.3.0) and CatBoost on a Google Colab T4 GPU. A go/no-go gate, fixed before the experiments, required a winner flip rate of at least 20% and a headroom of at least 0.01 ROC-AUC.

| Run | Scenarios | TabPFN wins | Flip rate | Headroom (ROC-AUC) | Decision |
| --- | --- | --- | --- | --- | --- |
| Synthetic tables (`configs/real_tabpfn.yaml`) | 320 | 88.4% | 11.6% | 0.0013 | NO-GO |
| Real OpenML tables (`configs/real_openml.yaml`) | 180 | 97.8% | 2.2% | 0.0001 | NO-GO |
| Real OpenML, larger, stronger shifts (`configs/real_openml_large.yaml`) | 108 | 94.4% | 5.6% | 0.0002 | NO-GO |

No label-free selection rule beat "always pick TabPFN" beyond the confidence intervals.

### Why selection had no headroom (`python -m lfs.diagnose`)

- Concept shift cost up to 0.2717 extra ROC-AUC, almost equally for both models, and its domain-classifier AUC stayed near 0.504 (chance).
- The source-validation winner was also the target winner in 91.8% of scenarios (96.8% in the GPU diagnostic run).
- 87% of the 47 flips were smaller than twice the seed-to-seed noise (0.0247 ROC-AUC).

### GPU diagnostics (`scripts/run_diagnostics.sh`)

- Five-model pool (TabPFN, default and tuned CatBoost, random forest, logistic regression), 126 scenarios: TabPFN won 92.86%; headroom of a perfect pick 0.0007 ROC-AUC. Tuning raised CatBoost's mean ROC-AUC from 0.8860 to 0.8876.
- Learning curve: the mean TabPFN-minus-CatBoost gap shrank from 0.0472 (200 training rows) to 0.0201 (3,200 rows); TabPFN won all 12 scenarios at every size.
- Metric check: headroom 0.0001 for ROC-AUC and accuracy, 0.0194 for log-loss (flip rate 7.14%).

### Conclusion

For TabPFN vs CatBoost in these regimes, the dataset decides the winner, not the shift, so source validation already picks correctly and label-free selection has little to add. Open questions: larger tables, log-loss as the selection metric, and natural shifts (TableShift).

### Reproduce

```bash
pip install -r requirements.txt -r requirements-tabpfn.txt
python -m pytest -q
python -m lfs.check_tabpfn          # needs TABPFN_TOKEN and a GPU
python -m lfs.run --config configs/real_openml.yaml
python -m lfs.analyze runs/real_openml
```