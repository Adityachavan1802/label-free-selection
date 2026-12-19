# Run report: real_openml_large

Scenarios scored: 108  |  backend: {'tfm': 'tabpfn', 'gbdt': 'catboost'}

## Week-2 go/no-go gate

- Winner flips in **5.6%** of scenarios (need >= 20%); 0.0% if only gaps above 0.01 AUC count.
- Headroom (regret of the best fixed rule, `always_tfm`): **0.0002** ROC-AUC (need >= 0.01).
- Diagnostics (not part of the decision): winner differs from the dataset's usual winner in **5.6%** of scenarios; headroom left after choosing the usual winner per dataset: **0.0002** ROC-AUC.
- Decision on these numbers: **NO-GO**

## Selection rules (mean regret; CI resamples whole datasets)

                     rule  mean_regret  ci_lo  ci_hi  correct_pick_rate  n_scenarios
threshold_heldout_dataset       0.0002 0.0000 0.0007             0.9537          108
               always_tfm       0.0002 0.0000 0.0007             0.9444          108
     meta_heldout_dataset       0.0002 0.0000 0.0007             0.9444          108
          best_source_val       0.0002 0.0000 0.0007             0.9444          108
       meta_heldout_shift       0.0002 0.0000 0.0007             0.9444          108
  threshold_heldout_shift       0.0003 0.0000 0.0008             0.9352          108
            lower_entropy       0.0084 0.0014 0.0163             0.5463          108
                   random       0.0086 0.0039 0.0134             0.4815          108
       lower_marg_entropy       0.0096 0.0044 0.0153             0.3426          108
              always_gbdt       0.0155 0.0076 0.0230             0.0556          108

Learned rules (`threshold_*`, `meta_*`) are always scored on a dataset or shift type they were not fitted on.

## Which signals track the true gap (Spearman vs auc_tfm - auc_gbdt)

          signal  spearman_rho  p_value
        prob_gap         0.685    0.000
       d_val_auc         0.674    0.000
    disagreement         0.655    0.000
             psi         0.524    0.000
             mmd         0.344    0.000
      domain_auc         0.297    0.002
       d_entropy         0.198    0.040
          d_conf        -0.184    0.057
  d_marg_entropy         0.146    0.131
 label_shift_tfm         0.080    0.412
label_shift_gbdt         0.038    0.694
   d_label_shift         0.014    0.889

## Share of scenarios the foundation-model slot wins

shift_type   concept  covariate  label  none  all_shifts
dataset                                                 
openml:1461     1.00        1.0    1.0   1.0        1.00
openml:1471     0.83        1.0    1.0   1.0        0.94
openml:1489     1.00        1.0    1.0   1.0        1.00
openml:1590     1.00        1.0    1.0   1.0        1.00
openml:44       1.00        1.0    0.5   1.0        0.89
openml:4534     0.50        1.0    1.0   1.0        0.83

## Compute cost (mean seconds per scenario)

t_psi            0.010
t_mmd            0.044
t_domain_auc     0.497
fit_s_tfm       11.607
fit_s_gbdt       1.199
