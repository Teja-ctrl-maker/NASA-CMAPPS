# Bounded residual learning on DS02 and transfer to full-rate DS03

Selected on DS02: huber_0.5 (weight 0.25, both).
Compared ridge, absolute-error boosting, squared-error boosting and their blend.
The 144 alternatives varied targets, weights, and where corrections applied.
Candidate selection used six DS02 development engines with nested engine holdouts.
Neither DS03 partition entered fitting or candidate selection. This comparison
reuses previously examined DS03 engines.

| Cohort | Model | R² | RMSE | Near-failure MAE | Severe late | Severe early |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | bounded | 0.82234 | 9.462 | 4.127 | 10/465 | 40/465 |
| all | selected | 0.82243 | 9.460 | 4.035 | 9/465 | 40/465 |
| dev | bounded | 0.83454 | 9.119 | 4.296 | 10/279 | 20/279 |
| dev | selected | 0.83575 | 9.086 | 4.233 | 9/279 | 20/279 |
| test | bounded | 0.80397 | 9.958 | 3.873 | 0/186 | 20/186 |
| test | selected | 0.80238 | 9.998 | 3.737 | 0/186 | 20/186 |

Severe late means >10 flights optimistic at true RUL ≤30. The correction
cannot increase forecasts above 10 flights, so it cannot add or enlarge those errors.

- all DS03 paired engine-bootstrap RMSE change (95% interval) [-0.253, +0.161] flights.
- NASA test only paired engine-bootstrap RMSE change (95% interval) [-0.481, +0.302] flights.
