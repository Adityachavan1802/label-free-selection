# Why did selection fail? Checks on existing results

Scenarios: 608 from runs: real_openml, real_openml_large, real_tabpfn

## 1. Were the shifts harmful?

Extra AUC lost between source validation and target, beyond what an unshifted target loses.

shift_type  severity  domain_auc  excess_drop_tfm  excess_drop_gbdt  mean_gap  n
   concept       0.1      0.5043           0.0563            0.0559    0.0196 50
   concept       0.2      0.5043           0.1049            0.1038    0.0189 50
   concept       0.3      0.5037           0.1795            0.1699    0.0104 12
   concept       0.4      0.5042           0.2025            0.1954    0.0129 62
   concept       0.5      0.5037           0.2717            0.2593    0.0076 12
 covariate       0.5      0.6141           0.0060            0.0094    0.0247 50
 covariate       1.0      0.7358           0.0045            0.0122    0.0286 50
 covariate       2.0      0.8054           0.0075            0.0188    0.0328 62
 covariate       3.0      0.7225           0.0117            0.0155    0.0211 12
 covariate       4.0      0.7312           0.0167            0.0194    0.0214 12
     label       0.5      0.5111          -0.0010           -0.0018    0.0230 50
     label       1.0      0.5345          -0.0012           -0.0007    0.0250 50
     label       2.0      0.5994          -0.0006           -0.0020    0.0221 62
     label       3.0      0.6192           0.0041            0.0019    0.0162 12

## 2. Do shifts reorder the two models?

- The model that wins on source validation also wins on the target in **91.8%** of scenarios.
- Spearman correlation between the source-validation gap and the target gap: **0.82**.

shift_type  agreement
   concept     0.8525
 covariate     0.9508
     label     0.9529
      none     0.9194

## 3. Are the winner changes just noise?

- With no shift, the TabPFN-minus-CatBoost gap varies by about **0.0124** AUC from seed to seed (62 no-shift rows).
- Gaps smaller than 2 x that (0.0247) cannot be told from noise. **66%** of all scenarios, and **87%** of the 47 flips, are below it.

Largest winner changes:

        run        dataset shift_type  severity  seed  auc_tfm  auc_gbdt     gap
real_tabpfn syn_junk_feats       none       0.0     3   0.8622    0.9100 -0.0479
real_tabpfn syn_junk_feats    concept       0.4     3   0.6878    0.7287 -0.0409
real_tabpfn syn_junk_feats    concept       0.1     3   0.8223    0.8627 -0.0404
real_tabpfn syn_junk_feats    concept       0.2     3   0.7694    0.8090 -0.0396
real_tabpfn syn_junk_feats    concept       0.4     1   0.7391    0.7698 -0.0307
real_tabpfn syn_junk_feats  covariate       1.0     1   0.9051    0.9308 -0.0257
real_tabpfn syn_junk_feats    concept       0.2     1   0.8371    0.8599 -0.0228
real_tabpfn syn_junk_feats    concept       0.1     1   0.8851    0.9042 -0.0191
real_tabpfn  breast_cancer    concept       0.4     0   0.8504    0.8685 -0.0181
real_tabpfn syn_junk_feats       none       0.0     0   0.9116    0.9274 -0.0159

## 7. Is ROC-AUC the wrong yardstick?

 metric  tfm_win_share  flip_rate  headroom
roc_auc         0.9227     0.0773    0.0007
