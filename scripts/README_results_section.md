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
