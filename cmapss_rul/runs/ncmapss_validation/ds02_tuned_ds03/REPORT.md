# DS02-only tuning and full-rate DS03 comparison

Locked rule: Rule(mode='fast_exponential', trigger=0.02, ramp=0.04, weight=0.5).

Ranked 115 candidates, including the incumbent, on the original out-of-fold
predictions for six DS02 development engines. Selection maximized R² subject
to no additional severe late or early errors, at most 0.5 flights higher
near-failure MAE, and at most two additional premature warnings in development.
The selected rule was written before opening the DS03 prediction file.

Both rules use the same full-rate DS03 observations and frozen DS02 base.
The candidate is bounded above by the original forecast at each flight.
This ensures it cannot introduce or worsen positive RUL errors. Its effect
on overall accuracy and early errors remains an empirical question.
DS03 was previously examined, so this is a retrospective comparison.

| Cohort | Rule | R² | RMSE | Near MAE | Severe late ≤30 | Severe late 21–30 | Severe early ≤30 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all | earlier | 0.81463 | 9.665 | 4.580 | 10/465 | 8/150 | 70/465 |
| all | tuned | 0.77646 | 10.613 | 4.534 | 9/465 | 7/150 | 70/465 |
| dev | earlier | 0.82950 | 9.257 | 4.563 | 10/279 | 8/90 | 33/279 |
| dev | tuned | 0.80314 | 9.947 | 4.525 | 9/279 | 7/90 | 33/279 |
| test | earlier | 0.79225 | 10.251 | 4.604 | 0/186 | 0/60 | 37/186 |
| test | tuned | 0.73632 | 11.549 | 4.548 | 0/186 | 0/60 | 37/186 |

Paired engine-bootstrap 95% interval for RMSE change: +0.095 to +1.639 flights.
One prediction per completed flight. A severe late error is >10 flights optimistic.
