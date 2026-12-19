# DS02-only tuning and full-rate DS03 comparison

Locked rule: Rule(mode='bounded_uplift', trigger=0.7, ramp=0.1, weight=10).

Ranked 61 candidates, including the incumbent, on the original out-of-fold
predictions for six DS02 development engines. Selection maximized R² subject
to no additional severe late or early errors, at most 0.5 flights higher
near-failure MAE, and at most two additional premature warnings in development.
The selected rule was written before opening the DS03 prediction file.

Both rules use the same full-rate DS03 observations and frozen DS02 base.
The candidate either lowers the existing forecast or increases it to at most
10 flights. Since true RUL is nonnegative, it cannot create or worsen a severe
overestimate under the strict greater-than-10-flights definition. Its effect
on overall accuracy and early errors remains an empirical question.
DS03 was previously examined, so this is a retrospective comparison.

| Cohort | Rule | R² | RMSE | Near MAE | Severe late ≤30 | Severe late 21–30 | Severe early ≤30 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | earlier | 0.81463 | 9.665 | 4.580 | 10/465 | 8/150 | 70/465 |
| all | tuned | 0.82234 | 9.462 | 4.127 | 10/465 | 8/150 | 40/465 |
| dev | earlier | 0.82950 | 9.257 | 4.563 | 10/279 | 8/90 | 33/279 |
| dev | tuned | 0.83454 | 9.119 | 4.296 | 10/279 | 8/90 | 20/279 |
| test | earlier | 0.79225 | 10.251 | 4.604 | 0/186 | 0/60 | 37/186 |
| test | tuned | 0.80397 | 9.958 | 3.873 | 0/186 | 0/60 | 20/186 |

Paired engine-bootstrap 95% interval for RMSE change: -0.359 to +0.033 flights.
One prediction per completed flight. A severe late error is >10 flights optimistic.
