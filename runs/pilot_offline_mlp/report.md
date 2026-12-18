# Run report: pilot_offline_mlp

> **WARNING: A stand-in model replaced TabPFN. Results validate the pipeline only; they say nothing about TabPFN.**

Scenarios scored: 320  |  backend: {'tfm': 'mlp_standin', 'gbdt': 'catboost'}

## Week-2 go/no-go gate

- Winner flips in **3.8%** of scenarios (need >= 20%); 1.1% if only gaps above 0.01 AUC count.
- Headroom (regret of the best fixed rule, `always_gbdt`): **0.0003** ROC-AUC (need >= 0.01).
- Diagnostics (not part of the decision): winner differs from the dataset's usual winner in **3.8%** of scenarios; headroom left after choosing the usual winner per dataset: **0.0003** ROC-AUC.
- Decision on these numbers: **NO-GO**  (stand-in model: this decision does NOT apply to TabPFN)

## Selection rules (mean regret; CI resamples whole datasets)

                     rule  mean_regret  ci_lo  ci_hi  correct_pick_rate  n_scenarios
              always_gbdt       0.0003 0.0000 0.0008             0.9625          320
                   random       0.0003 0.0000 0.0008             0.9625          320
     meta_heldout_dataset       0.0003 0.0000 0.0008             0.9625          320
       meta_heldout_shift       0.0003 0.0000 0.0008             0.9625          320
  threshold_heldout_shift       0.0004 0.0001 0.0008             0.9594          320
threshold_heldout_dataset       0.0004 0.0001 0.0008             0.9594          320
          best_source_val       0.0006 0.0002 0.0012             0.9406          320
            lower_entropy       0.0011 0.0001 0.0026             0.9500          320
       lower_marg_entropy       0.0360 0.0162 0.0608             0.6062          320
               always_tfm       0.0970 0.0445 0.1659             0.0375          320

Learned rules (`threshold_*`, `meta_*`) are always scored on a dataset or shift type they were not fitted on.

## Which signals track the true gap (Spearman vs auc_tfm - auc_gbdt)

          signal  spearman_rho  p_value
    disagreement        -0.896    0.000
       d_val_auc         0.892    0.000
        prob_gap        -0.653    0.000
          d_conf         0.444    0.000
      domain_auc        -0.319    0.000
       d_entropy        -0.292    0.000
   d_label_shift         0.245    0.000
             mmd        -0.205    0.000
             psi        -0.085    0.131
 label_shift_tfm        -0.081    0.147
label_shift_gbdt         0.079    0.156
  d_marg_entropy         0.073    0.194

## Share of scenarios the foundation-model slot wins

shift_type       concept  covariate  label  none  all_shifts
dataset                                                     
breast_cancer       0.25       0.17   0.08  0.25        0.18
digits_even_odd     0.17       0.00   0.00  0.00        0.05
hastie              0.00       0.08   0.17  0.00        0.08
syn_axis_rules      0.00       0.00   0.00  0.00        0.00
syn_friedman        0.00       0.00   0.00  0.00        0.00
syn_junk_feats      0.00       0.00   0.00  0.00        0.00
syn_linear          0.00       0.00   0.00  0.00        0.00
syn_noisy           0.00       0.00   0.00  0.00        0.00

## Compute cost (mean seconds per scenario)

t_psi           0.005
t_mmd           0.022
t_domain_auc    0.375
fit_s_tfm       0.000
fit_s_gbdt      0.000
