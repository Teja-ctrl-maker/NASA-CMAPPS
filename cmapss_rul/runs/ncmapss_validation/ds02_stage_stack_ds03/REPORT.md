# DS02 life-stage stacking and full-rate DS03 evaluation

The base learners and full-rate inputs match the global stack. I fitted stage
weights on DS02 out-of-fold base forecasts with each engine weighted equally.
The loss shrinks weights toward the global stack. DS02 model screening
required no additional severe late or early errors, at most 0.05 higher near
MAE, and at most two additional early warnings. DS02 R² is weight-fitting
performance. No DS03 labels entered weighting or screening.

The gate depends on the bounded forecast. Above 35 flights it uses early-life
weights. Below 25 it uses late-life weights. Between those forecasts it uses
a linear transition. The pointwise cap prevents any uplift above 10 flights.

| Member | Early weight | Late weight |
| --- | ---: | ---: |
| Uncorrected bounded physics | 0.4678 | 0.6816 |
| gradient_boosting:feasible_mix | 0.3689 | 0.2756 |
| knn:raw | 0.1312 | 0.0428 |
| random_forest:feasible_mix | 0.0322 | 0.0000 |
| extra_trees:feasible_mix | 0.0000 | 0.0000 |
| kernel_ridge:feasible_mix | 0.0000 | 0.0000 |
| svr:feasible_mix | 0.0000 | 0.0000 |

| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All DS03 | bounded | 0.82234 | 9.462 | 4.127 | 10/465 | 40/465 |
| All DS03 | global_stack | 0.82375 | 9.424 | 4.029 | 9/465 | 40/465 |
| All DS03 | stage_stack | 0.82309 | 9.442 | 4.060 | 9/465 | 41/465 |
| NASA test | bounded | 0.80397 | 9.958 | 3.873 | 0/186 | 20/186 |
| NASA test | global_stack | 0.80447 | 9.945 | 3.670 | 0/186 | 20/186 |
| NASA test | stage_stack | 0.80312 | 9.979 | 3.735 | 0/186 | 21/186 |

NASA test paired 95% engine-bootstrap RMSE change [-0.066, +0.117] flights.
Severe late means more than 10 flights optimistic at actual RUL of 30 or fewer.
The DS03 engines were previously examined, so the comparison is retrospective.
