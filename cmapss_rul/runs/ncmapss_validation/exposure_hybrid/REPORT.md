# DS02 follow-up using recorded flight exposure

The earlier DS02 test results were available before the follow-up. Models and
thresholds for this comparison were selected on six development engines using
leave-one-engine-out predictions. NASA's three test engines were then scored as
a fixed, retrospective comparison.

One analytical estimator uses recorded seconds as operating exposure. At the
current accumulated exposure, it averages the residual exposure among surviving
development engines and converts it to future flights using observed duration
with five pseudo-flights of shrinkage toward the training average duration.
The other estimator weights the conditional flight-age baseline by similarity
in the first ten or fewer observed flight durations. Both use only the supplied
recorded seconds, which measure coverage in the simulation data.

The sensor variant can only lower the exposure estimate, using either the ridge
residual model or the previous guarded sensor model. We also compare an age-only
variant using the first hybrid's same 3-flight correction to isolate that effect.

| Model | RMSE | MAE | Near MAE | Severe late | Severe early | Missed 30-flight warnings | Early 30-flight warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Age baseline | 9.48 | 7.74 | 8.56 | 32/93 | 0/93 | 24 | 1 |
| Age-only matched 3-flight correction | 8.57 | 7.15 | 7.08 | 31/93 | 0/93 | 18 | 4 |
| Age + sensor hybrid from first experiment | 9.94 | 9.36 | 8.61 | 32/93 | 0/93 | 21 | 8 |
| Exposure only | 8.28 | 6.95 | 6.96 | 31/93 | 0/93 | 18 | 4 |
| Exposure + sensors | 10.06 | 9.47 | 9.23 | 32/93 | 0/93 | 23 | 8 |

Severe late means >10 flights optimistic when true RUL is at most 30 flights.
The 202 flights are repeated observations on three simulated engines.

See selection.json for the frozen configurations and development_metrics.csv for the grouped comparison.
