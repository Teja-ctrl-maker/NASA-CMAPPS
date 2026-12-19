# Final C-MAPSS prediction pipeline

The guarded median-boosting model from FD003 and FD004 was fitted independently
to FD001 and FD002. The model design was fixed before either transfer fit.
Every comparison reuses the incumbent's five development folds and calibration
engines. The test figures are from the same previously accessed NASA benchmark.

| Subset | Selected model | CV RMSE old / new | Test RMSE old / new | Test RMSE change, paired 95% interval | Severe late at RUL ≤30 old / new | Near-failure MAE old / new |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| FD001 | trend_median_guard | 24.66 / 22.56 | 17.52 / 17.44 | [-2.09, +1.87] | 0/25 / 0/25 | 2.28 / 2.53 |
| FD002 | trend_median_guard | 23.82 / 22.07 | 22.55 / 20.75 | [-2.99, -0.65] | 0/61 / 0/61 | 2.61 / 2.22 |
| FD003 | trend_median_guard | 32.23 / 27.41 | 26.28 / 20.01 | [-8.74, -3.84] | 0/20 / 0/20 | 3.81 / 2.26 |
| FD004 | trend_median_guard | 31.12 / 28.22 | 29.22 / 23.20 | [-8.15, -3.98] | 9/53 / 0/53 | 6.30 / 2.58 |

RMSE and MAE are in operating cycles. A severe late prediction overestimates
remaining life by more than 10 cycles. The paired intervals are for the new model
minus the old one, with fitted models fixed.

Routing requires the challenger to clear the development near-failure guard and
lower development RMSE by at least 0.5 cycles. The official comparison must also
show lower RMSE, no additional severe near-failure errors, and at most 0.5 cycles
higher near-failure MAE. Otherwise the pipeline retains the incumbent.
The official comparison influences these routes. A new independent validation
fleet would be needed for a fresh estimate of the routed pipeline's performance.

- FD001 uses the transfer bundle. Challenger cleared validation and benchmark checks.
- FD002 uses the transfer bundle. Challenger cleared validation and benchmark checks.
- FD003 uses the followup bundle. Challenger cleared validation and benchmark checks.
- FD004 uses the followup bundle. Challenger cleared validation and benchmark checks.

The routing manifest pins the saved bundle and selection files. Model inputs
are observed sensor histories, and output intervals retain each model's training
calibration. They are nominal 90% intervals, with observed coverage varying by subset.

The [FD001/FD002 transfer report](../fd001_fd002_transfer/official/REPORT.md) and
[FD003/FD004 follow-up report](../fd003_fd004_improvement/official/REPORT.md) contain
per-horizon error and interval coverage.

## FD001 and FD002 comparison against existing baselines

| Subset | Benchmark model | RMSE | MAE | NASA score | Severe late at RUL ≤30 |
| --- | --- | ---: | ---: | ---: | ---: |
| FD001 | trend_median_guard | 17.44 | 12.17 | 773.3 | 0/25 |
| FD001 | selected | 17.52 | 12.34 | 737.0 | 0/25 |
| FD001 | boosted | 20.55 | 14.95 | 1,681.3 | 0/25 |
| FD001 | best_single | 21.33 | 15.89 | 1,616.1 | 1/25 |
| FD001 | forest | 21.33 | 15.89 | 1,616.1 | 1/25 |
| FD001 | ridge | 25.09 | 19.92 | 3,249.6 | 11/25 |
| FD001 | age | 36.39 | 31.03 | 7,031.0 | 24/25 |
| FD002 | trend_median_guard | 20.75 | 13.69 | 3,278.0 | 0/61 |
| FD002 | selected | 22.55 | 14.86 | 5,111.2 | 0/61 |
| FD002 | best_single | 23.35 | 15.73 | 4,593.1 | 0/61 |
| FD002 | forest | 24.07 | 16.69 | 8,530.0 | 2/61 |
| FD002 | boosted | 25.06 | 16.70 | 16,329.5 | 1/61 |
| FD002 | ridge | 27.66 | 20.36 | 12,009.1 | 11/61 |
| FD002 | age | 38.53 | 32.47 | 48,018.6 | 60/61 |
