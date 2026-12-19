# Run report: real_tabpfn

Scenarios scored: 320  |  backend: {'tfm': 'tabpfn', 'gbdt': 'catboost'}

## Week-2 go/no-go gate

- Winner flips in **11.6%** of scenarios (need >= 20%); 5.0% if only gaps above 0.01 AUC count.
- Headroom (regret of the best fixed rule, `always_tfm`): **0.0013** ROC-AUC (need >= 0.01).
- Diagnostics (not part of the decision): winner differs from the dataset's usual winner in **11.6%** of scenarios; headroom left after choosing the usual winner per dataset: **0.0013** ROC-AUC.
- Decision on these numbers: **NO-GO**

## Selection rules (mean regret; CI resamples whole datasets)

                     rule  mean_regret  ci_lo  ci_hi  correct_pick_rate  n_scenarios
          best_source_val       0.0010 0.0001 0.0024             0.8531          320
               always_tfm       0.0013 0.0001 0.0032             0.8844          320
     meta_heldout_dataset       0.0013 0.0001 0.0032             0.8844          320
       meta_heldout_shift       0.0013 0.0001 0.0032             0.8812          320
  threshold_heldout_shift       0.0021 0.0005 0.0040             0.8625          320
threshold_heldout_dataset       0.0080 0.0008 0.0203             0.7969          320
            lower_entropy       0.0140 0.0017 0.0346             0.5875          320
       lower_marg_entropy       0.0147 0.0047 0.0283             0.5031          320
              always_gbdt       0.0250 0.0102 0.0451             0.1156          320
                   random       0.0250 0.0102 0.0451             0.1156          320

Learned rules (`threshold_*`, `meta_*`) are always scored on a dataset or shift type they were not fitted on.

## Which signals track the true gap (Spearman vs auc_tfm - auc_gbdt)

          signal  spearman_rho  p_value
       d_val_auc         0.830    0.000
    disagreement         0.790    0.000
        prob_gap         0.755    0.000
          d_conf         0.399    0.000
       d_entropy        -0.314    0.000
             mmd         0.237    0.000
      domain_auc         0.216    0.000
  d_marg_entropy        -0.214    0.000
   d_label_shift         0.168    0.003
             psi         0.142    0.011
 label_shift_tfm         0.112    0.046
label_shift_gbdt         0.015    0.792

## Share of scenarios the foundation-model slot wins

shift_type       concept  covariate  label  none  all_shifts
dataset                                                     
breast_cancer       0.67       1.00   0.92   1.0        0.88
digits_even_odd     0.67       1.00   1.00   1.0        0.90
hastie              1.00       1.00   1.00   1.0        1.00
syn_axis_rules      0.33       0.75   0.58   1.0        0.60
syn_friedman        1.00       1.00   1.00   1.0        1.00
syn_junk_feats      0.50       0.83   0.83   0.5        0.70
syn_linear          1.00       1.00   1.00   1.0        1.00
syn_noisy           1.00       1.00   1.00   1.0        1.00

## Compute cost (mean seconds per scenario)

t_psi           0.011
t_mmd           0.039
t_domain_auc    0.615
fit_s_tfm       2.334
fit_s_gbdt      1.711
