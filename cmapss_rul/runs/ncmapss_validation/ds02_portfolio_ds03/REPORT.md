# DS02 regression portfolio and full-rate DS03 comparison

Evaluated 1328 single-model or ensemble configurations.
Base methods span penalized and robust regression, kernel regression, nearest
neighbors, bagged trees, and boosting. Nested engine holdouts on DS02 produced
the residual predictions. Weak members were pruned using engine-averaged error
and near-failure constraints. DS03 did not enter screening, fitting or ranking.
DS03 is a previously examined benchmark, so the comparison is retrospective.

Surviving members: gradient_boosting:feasible_mix, knn:raw, random_forest:feasible_mix, extra_trees:feasible_mix, kernel_ridge:feasible_mix, svr:feasible_mix.
Locked choice: (('gradient_boosting:feasible_mix', 'knn:raw'), (0.75, 0.25), 0.5, 'all').

| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | bounded | 0.82234 | 9.462 | 4.127 | 10/465 | 40/465 |
| all | selected | 0.82340 | 9.433 | 4.027 | 9/465 | 40/465 |
| dev | bounded | 0.83454 | 9.119 | 4.296 | 10/279 | 20/279 |
| dev | selected | 0.83638 | 9.069 | 4.269 | 9/279 | 20/279 |
| test | bounded | 0.80397 | 9.958 | 3.873 | 0/186 | 20/186 |
| test | selected | 0.80387 | 9.960 | 3.664 | 0/186 | 20/186 |

- all paired 95% engine-bootstrap RMSE change [-0.376, +0.220] flights.
- test paired 95% engine-bootstrap RMSE change [-0.901, +0.479] flights.

A severe late error exceeds true RUL by more than 10 flights at true RUL ≤30.
The new rule can raise forecasts only up to 10 flights, preserving the severe-error bound.
The saved incumbent model is the comparator.
