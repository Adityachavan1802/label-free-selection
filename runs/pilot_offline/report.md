# Run report: pilot_offline

> **WARNING: A stand-in model replaced TabPFN. Results validate the pipeline only; they say nothing about TabPFN.**

Scenarios scored: 320  |  backend: {'tfm': 'svm_standin', 'gbdt': 'catboost'}

## Week-2 go/no-go gate

- Winner flips in **31.6%** of scenarios (need >= 20%); 23.4% if only gaps above 0.01 AUC count.
- Headroom (regret of the best fixed rule, `always_gbdt`): **0.0055** ROC-AUC (need >= 0.01).
- Diagnostics (not part of the decision): winner differs from the dataset's usual winner in **5.9%** of scenarios; headroom left after choosing the usual winner per dataset: **0.0002** ROC-AUC.
- Decision on these numbers: **NO-GO**  (stand-in model: this decision does NOT apply to TabPFN)

## Selection rules (mean regret; CI resamples whole datasets)

                     rule  mean_regret  ci_lo  ci_hi  correct_pick_rate  n_scenarios
            lower_entropy       0.0009 0.0000 0.0027             0.8594          320
          best_source_val       0.0009 0.0001 0.0023             0.8531          320
       meta_heldout_shift       0.0024 0.0010 0.0041             0.7562          320
  threshold_heldout_shift       0.0051 0.0011 0.0106             0.6750          320
              always_gbdt       0.0055 0.0000 0.0144             0.6844          320
     meta_heldout_dataset       0.0056 0.0002 0.0144             0.6812          320
threshold_heldout_dataset       0.0125 0.0029 0.0242             0.4812          320
       lower_marg_entropy       0.0148 0.0069 0.0233             0.5938          320
                   random       0.0259 0.0084 0.0477             0.5188          320
               always_tfm       0.0507 0.0118 0.1047             0.3156          320

Learned rules (`threshold_*`, `meta_*`) are always scored on a dataset or shift type they were not fitted on.

## Which signals track the true gap (Spearman vs auc_tfm - auc_gbdt)

          signal  spearman_rho  p_value
       d_val_auc         0.939    0.000
          d_conf         0.929    0.000
       d_entropy        -0.906    0.000
    disagreement        -0.692    0.000
        prob_gap        -0.687    0.000
   d_label_shift         0.348    0.000
  d_marg_entropy        -0.285    0.000
      domain_auc        -0.179    0.001
             mmd        -0.042    0.449
label_shift_gbdt        -0.042    0.454
             psi         0.031    0.581
 label_shift_tfm        -0.003    0.958

## Share of scenarios the foundation-model slot wins

shift_type       concept  covariate  label  none  all_shifts
dataset                                                     
breast_cancer       0.50       1.00   0.83   1.0        0.80
digits_even_odd     0.83       0.58   0.83   0.5        0.72
hastie              1.00       1.00   1.00   1.0        1.00
syn_axis_rules      0.00       0.00   0.00   0.0        0.00
syn_friedman        0.00       0.00   0.00   0.0        0.00
syn_junk_feats      0.00       0.00   0.00   0.0        0.00
syn_linear          0.00       0.00   0.00   0.0        0.00
syn_noisy           0.00       0.00   0.00   0.0        0.00

## Compute cost (mean seconds per scenario)

t_psi           0.007
t_mmd           0.033
t_domain_auc    0.532
fit_s_tfm       0.147
fit_s_gbdt      1.333
