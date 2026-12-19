# Run report: real_openml

Scenarios scored: 180  |  backend: {'tfm': 'tabpfn', 'gbdt': 'catboost'}

## Week-2 go/no-go gate

- Winner flips in **2.2%** of scenarios (need >= 20%); 0.0% if only gaps above 0.01 AUC count.
- Headroom (regret of the best fixed rule, `always_tfm`): **0.0001** ROC-AUC (need >= 0.01).
- Diagnostics (not part of the decision): winner differs from the dataset's usual winner in **2.2%** of scenarios; headroom left after choosing the usual winner per dataset: **0.0001** ROC-AUC.
- Decision on these numbers: **NO-GO**

## Selection rules (mean regret; CI resamples whole datasets)

                     rule  mean_regret  ci_lo  ci_hi  correct_pick_rate  n_scenarios
               always_tfm       0.0001 0.0000 0.0002             0.9778          180
     meta_heldout_dataset       0.0001 0.0000 0.0002             0.9778          180
       meta_heldout_shift       0.0001 0.0000 0.0002             0.9778          180
  threshold_heldout_shift       0.0001 0.0000 0.0002             0.9778          180
          best_source_val       0.0001 0.0000 0.0002             0.9722          180
threshold_heldout_dataset       0.0003 0.0000 0.0008             0.9444          180
                   random       0.0122 0.0057 0.0200             0.4611          180
            lower_entropy       0.0137 0.0042 0.0253             0.3056          180
       lower_marg_entropy       0.0177 0.0081 0.0278             0.2222          180
              always_gbdt       0.0232 0.0096 0.0372             0.0222          180

Learned rules (`threshold_*`, `meta_*`) are always scored on a dataset or shift type they were not fitted on.

## Which signals track the true gap (Spearman vs auc_tfm - auc_gbdt)

          signal  spearman_rho  p_value
       d_val_auc         0.832    0.000
        prob_gap         0.774    0.000
    disagreement         0.730    0.000
             psi         0.386    0.000
  d_marg_entropy         0.278    0.000
 label_shift_tfm         0.172    0.021
      domain_auc         0.126    0.093
   d_label_shift         0.107    0.152
             mmd         0.103    0.167
label_shift_gbdt         0.074    0.326
          d_conf        -0.064    0.396
       d_entropy         0.042    0.576

## Share of scenarios the foundation-model slot wins

shift_type   concept  covariate  label  none  all_shifts
dataset                                                 
openml:1461     1.00        1.0    1.0   1.0        1.00
openml:1471     1.00        1.0    1.0   1.0        1.00
openml:1489     1.00        1.0    1.0   1.0        1.00
openml:1590     1.00        1.0    1.0   1.0        1.00
openml:44       0.89        1.0    1.0   1.0        0.97
openml:4534     0.67        1.0    1.0   1.0        0.90

## Compute cost (mean seconds per scenario)

t_psi           0.008
t_mmd           0.040
t_domain_auc    0.487
fit_s_tfm       4.812
fit_s_gbdt      0.939
