# DS02 physics-consensus comparison

Selected rule: ('linear_consensus', 0.75, 'all', 8).

Candidates use the same frozen DS02 gas-path forecast. They vary physics
signals, correction amounts, and RUL bands. Grouped DS02 development
selection ranks eligible rules by average per-engine squared error.
The original bounded forecast remains in the candidate set.

| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | bounded | 0.82234 | 9.462 | 4.127 | 10/465 | 40/465 |
| all | selected | 0.81205 | 9.732 | 3.895 | 9/465 | 40/465 |
| dev | bounded | 0.83454 | 9.119 | 4.296 | 10/279 | 20/279 |
| dev | selected | 0.82714 | 9.321 | 4.061 | 9/279 | 20/279 |
| test | bounded | 0.80397 | 9.958 | 3.873 | 0/186 | 20/186 |
| test | selected | 0.78936 | 10.322 | 3.646 | 0/186 | 20/186 |

The rule was frozen before scoring. DS03 is a retrospective benchmark.
- all paired engine-bootstrap 95% interval for RMSE change [-0.153, +0.544] flights.
- test paired engine-bootstrap 95% interval for RMSE change [-0.213, +0.733] flights.
