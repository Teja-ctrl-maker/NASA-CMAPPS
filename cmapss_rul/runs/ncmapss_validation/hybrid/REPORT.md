# N-CMAPSS DS02 age and sensor model comparison

The selected hybrid had 9.94 flights RMSE versus 9.48 for the age-only
baseline. It made 32/93 severe near-failure overestimates
versus 32/93 for the baseline.

The NASA split trains on six engines and scores 202 flights on three separate
engines. The prior official-test results were available before this study, so this
is a retrospective benchmark comparison. Candidate fitting and selection used the
six development engines only. Each selection-fold engine was held out whole.

| Model | Test RMSE | MAE | MAE at RUL ≤30 | Bias at RUL ≤30 | Severe late | Severe early | Missed 30-flight warnings | Early 30-flight warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Age-only baseline | 9.48 | 7.74 | 8.56 | +7.91 | 32/93 | 0/93 | 24 | 1 |
| Development-selected age control | 9.48 | 7.74 | 8.56 | +7.91 | 32/93 | 0/93 | 24 | 1 |
| Previous guarded sensor model | 12.27 | 10.20 | 9.55 | +8.16 | 33/93 | 0/93 | 22 | 2 |
| Selected age + sensor hybrid | 9.94 | 9.36 | 8.61 | +4.87 | 32/93 | 0/93 | 21 | 8 |

A severe late estimate exceeds the true RUL by more than 10 flights at true RUL
30 flights or less. A severe early estimate is more than 10 flights below truth in
the same band. Warning counts use a 30-flight point-estimate threshold. Errors
are measured in flights and measurements within an engine are correlated.

## Models and selection

- The analytical baseline applies the conditional expectation of remaining life to
  the empirical distribution of development-engine lifetimes. At age c, average
  (lifetime minus c) across development engines that survived to c.
- The two ridge residual models statistically adjust the sensors for altitude,
  Mach, throttle angle, and inlet temperature using a quadratic regression fitted
  on the first ten flights of development engines. Ridge then predicts the
  age-model residual from current sensor levels and changes over observed history.
- The alternative statistical model blends the age baseline with the previously
  tested guarded median gradient-boosting design.
- Candidate blends use sensor weights of 25%, 50%, or 75%. The optional conservative
  correction ramps in below 55 predicted flights and reaches its specified maximum
  at 30. The same correction is tested without sensors as a control.
- Development screening allows at most 0.5 flights of RMSE and near-MAE increase,
  at most five additional severe early estimates, and no increase in severe late
  estimates. It prioritizes fewer severe late estimates and then lower RMSE.
  If no hybrid passes, the lowest-RMSE hybrid is reported as an exploratory challenger.

These are empirical and statistical models. The experiment did not fit a turbine
degradation physics model.

- age_offset_0 uses age at weight 0% with a maximum offset of 0 flights. Its development RMSE was 10.45, with 43/186 severe late estimates.
- residual_ridge_weight_0.25_offset_3 uses residual_ridge at weight 25% with a maximum offset of 3 flights. Its development RMSE was 9.66, with 0/186 severe late estimates.

### Paired engine results

| Engine | Near-failure flights | Baseline severe late | Hybrid severe late | Hybrid max near overestimate |
| --- | ---: | ---: | ---: | ---: |
| 11 | 31 | 31 | 31 | +13.70 |
| 14 | 31 | 0 | 0 | +4.12 |
| 15 | 31 | 1 | 1 | +10.69 |

Per-candidate development metrics and all test predictions are saved alongside this report.

[NASA N-CMAPSS dataset paper](https://www.mdpi.com/2306-5729/6/1/5)
