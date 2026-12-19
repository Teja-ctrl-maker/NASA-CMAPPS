# DS02 gas-path degradation forecast

The physics-informed candidate improved observed RMSE and reduced severe
near-failure overestimation on the existing NASA holdout. The earlier results
on these three engines were already known, so this is a retrospective
comparison. All fit and candidate selection used six development engines.
The 202 test flights represent three independent engine histories.

## Why unit 11 was overestimated

Unit 11 failed at flight 59, versus 63–89
for the development engines. It had 40 flights after its
simulator health flag first indicated abnormal wear, versus
47–72 in development.
It accumulated 184.3 recorded hours, below the development
minimum of 212.6. Recorded hours cover samples present
in the file and are a proxy for operating exposure.
An exposure or age estimate learned from those longer engine lifetimes therefore
had limited evidence for this short trajectory. The dataset authors identify
unit 11 as a long-flight engine, with abnormal wear beginning at flight 19.
[Dataset paper](https://www.mdpi.com/2306-5729/6/1/5)

Unit 11's HPT efficiency modifier decreased 1.174
percentage points from first to last flight. The combined HPT/LPT development
engines ranged from 0.739 to
0.822 points. The health-flag and
component traces support a shorter post-onset path to failure. This is a
simulator-based diagnosis and cannot identify the failure margin that triggered
the unit's termination from the released measurements alone.

## Physics-informed model

The inverse map uses measured temperature and pressure ratios, ambient-corrected
shaft speeds, and a corrected fuel-flow proxy from 64 samples in the upper
altitude quartile of each completed flight. A quadratic ridge map uses
development simulator labels to estimate HPT efficiency loss and LPT efficiency
and flow-capacity losses. Test simulator labels are loaded only after prediction.
Testing uses measured sensors and flight conditions alone for gas-path features.

The forecast uses a nonnegative weighted damage state that cannot decrease.
Nonnegative terminal weights are fitted on development failures. Linear,
exponential, and development-profile damage-to-failure forecasts were compared
with leave-one-development-engine-out predictions. The selected exponential
forecast extrapolates the recent log-damage rate toward a fitted failure proxy
and can only lower the exposure forecast after damage evidence enters the gate.
This is an empirical gas-path model with physical constraints, rather than a
full thermodynamic simulation or a direct reconstruction of NASA's failure margin.

Grouped development RMSE was 7.75 for exposure and 7.55 for
the selected physics candidate. Severe-late counts were 0
and 0. The strict screen required fewer severe late errors.
The exposure baseline already had zero, so the screen had no improving
candidate and the lowest-RMSE physics challenger was carried forward for scoring.

## NASA held-out engines

| Model | RMSE | MAE | Near MAE | Severe late | Severe early | Missed 30-flight warnings | Early 30-flight warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| age_prior | 9.48 | 7.74 | 8.56 | 32/93 | 0/93 | 24 | 1 |
| exposure | 8.28 | 6.95 | 6.96 | 31/93 | 0/93 | 18 | 4 |
| physics_challenger | 7.22 | 5.68 | 4.19 | 10/93 | 0/93 | 15 | 4 |

Severe late is over 10 flights optimistic when 30 or fewer flights remain.
Severe early means the opposite signed error in that same band.

| Engine | Exposure RMSE | Physics RMSE | Exposure severe late | Physics severe late |
| --- | ---: | ---: | ---: | ---: |
| 11 | 13.37 | 11.45 | 31/31 | 10/31 |
| 14 | 3.31 | 3.19 | 0/31 | 0/31 |
| 15 | 6.06 | 5.48 | 0/31 | 0/31 |

Unit 11's remaining severe errors were at true RUL 21–30 flights.
In its final 15 remaining flights, the worst overestimate fell from
12.02 to
3.65 flights. The early
part of the near-failure window is still the weak point.

The saved aircraft-engine inputs and latent diagnostics come from the
[NASA N-CMAPSS release](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).
Run from AIML with `python -m cmapss_rul.ncmapss_physics --output <new-folder>`.
