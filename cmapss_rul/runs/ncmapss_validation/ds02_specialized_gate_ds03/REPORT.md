# Learned exposure and damage gate on DS03

One expert uses only tree learners and the other only non-tree learners.
The logistic gate blends two nonnegative weight vectors over the six existing
residual learners and the uncorrected bounded forecast. Inputs are flight count,
accumulated recorded hours, mean recorded flight hours, inferred damage, and
the increase in inferred damage over six flights. Recorded hours are a telemetry
exposure proxy. The rule uses the current completed flight and earlier flights.
The final projection permits upward corrections only up to 10 flights.

Eight gate specifications were ranked on DS02 with engine-grouped weight fits,
using the existing nested out-of-fold base predictions. The base predictions
were reused, and the global reference weights were fitted previously on all six
DS02 development engines. This is an internal check of the gate rather than
a separate independent validation cohort. DS03 did not enter fitting or tuning.

Selected DS02 representation: raw. Regularization: 12.0.
Passed DS02 near-failure screening: False.
DS02 gate-fold R²: 0.89497.

| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All DS03 | global_stack | 0.82375 | 9.424 | 4.029 | 9/465 | 40/465 |
| All DS03 | learned_gate | 0.82372 | 9.425 | 4.027 | 9/465 | 40/465 |
| NASA test | global_stack | 0.80447 | 9.945 | 3.670 | 0/186 | 20/186 |
| NASA test | learned_gate | 0.80446 | 9.945 | 3.665 | 0/186 | 20/186 |

NASA test paired 95% engine-bootstrap interval for RMSE change [-0.013, +0.005] flights.
Severe late means more than 10 flights optimistic at true RUL ≤30.
This comparison reuses previously examined DS03 engines.
