# Full-rate DS03 transfer with learned stacking weights

The six candidate learners were screened on DS02 in the preceding portfolio run.
The base residuals used nested DS02 engine holdouts. Nonnegative stacking
weights were estimated on the resulting DS02 out-of-fold predictions by minimizing
engine-weighted squared error with a fixed penalty on concentrated weights.
DS02 fit metrics for the stack use the same forecasts used to learn the weights.
The stack and weights were locked before DS03 scoring. DS03 has been examined
in prior experiments, so this remains a retrospective test.

| Member | Learned weight |
| --- | ---: |
| Uncorrected bounded physics | 0.5172 |
| gradient_boosting:feasible_mix | 0.3481 |
| knn:raw | 0.1347 |
| random_forest:feasible_mix | 0.0000 |
| extra_trees:feasible_mix | 0.0000 |
| kernel_ridge:feasible_mix | 0.0000 |
| svr:feasible_mix | 0.0000 |

DS02 weight-fitting R² was 0.89665 for the bounded model
and 0.90043 for the stack.

| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All DS03 | bounded | 0.82234 | 9.462 | 4.127 | 10/465 | 40/465 |
| All DS03 | stacked | 0.82375 | 9.424 | 4.029 | 9/465 | 40/465 |
| NASA test | bounded | 0.80397 | 9.958 | 3.873 | 0/186 | 20/186 |
| NASA test | stacked | 0.80447 | 9.945 | 3.670 | 0/186 | 20/186 |

NASA test paired 95% engine-bootstrap interval for RMSE change [-0.854, +0.428] flights.
Severe late means >10 flights optimistic at actual RUL ≤30. A forecast can
rise only to 10 flights, so it cannot introduce or worsen severe late errors.
