# Official NASA C-MAPSS benchmark

One uncapped prediction per official engine at its last recorded cycle (707 engines).
Models, preprocessing, blend weights, and interval radii were locked on training data.
The NASA score is a sum within each subset. Lower error and score are better.

| Subset | Locked model | RMSE | MAE | Boosted RMSE | Δ RMSE, paired 95% interval | NASA score | Late >10 when RUL ≤30, selected / boosted | 90% interval coverage | Mean interval width |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| FD001 | blend(boosted:regime:30:raw,tcn:regime:60:raw,0.5) | 17.52 | 12.34 | 20.55 | -3.03 [-4.90, -0.95] | 737.0 | 0/25 / 0/25 | 84.0% | 51.9 |
| FD002 | blend(boosted:regime:30:raw,tcn:regime:60:raw,0.5) | 22.55 | 14.86 | 25.06 | -2.51 [-3.94, -1.13] | 5111.2 | 0/61 / 1/61 | 92.3% | 81.4 |
| FD003 | forest:regime:30:raw | 26.28 | 17.54 | 25.64 | +0.65 [-2.95, +3.91] | 19129.4 | 0/20 / 0/20 | 100.0% | 206.8 |
| FD004 | blend(boosted:regime:30:raw,tcn:regime:30:raw,0.5) | 29.22 | 20.26 | 29.62 | -0.39 [-2.26, +1.52] | 317716.5 | 9/53 / 8/53 | 98.0% | 141.6 |

Paired intervals resample official test engines within each subset and condition on the fitted models.
The boosted baseline is the best uncapped boosted configuration by grouped validation RMSE.
A late error means the estimate gives the engine more life than it actually had.
The severe late-error column uses overestimation by more than 10 cycles.

## Accuracy and interval performance by true RUL

| Subset | RUL band | Engines | MAE | RMSE | Coverage | Mean width | Actual below interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FD001 | 0–30 | 25 | 2.28 | 2.90 | 100.0% | 45.5 | 0.0% |
| FD001 | 31–60 | 14 | 5.55 | 7.21 | 100.0% | 54.0 | 0.0% |
| FD001 | 61–100 | 28 | 13.53 | 17.27 | 85.7% | 54.0 | 7.1% |
| FD001 | 101–125 | 22 | 22.28 | 26.46 | 63.6% | 54.0 | 22.7% |
| FD001 | 126+ | 11 | 20.95 | 23.36 | 63.6% | 54.0 | 18.2% |
| FD002 | 0–30 | 61 | 2.61 | 3.17 | 100.0% | 58.0 | 0.0% |
| FD002 | 31–60 | 41 | 6.61 | 8.78 | 100.0% | 85.7 | 0.0% |
| FD002 | 61–100 | 65 | 16.25 | 22.26 | 92.3% | 89.3 | 7.7% |
| FD002 | 101–125 | 35 | 17.18 | 21.26 | 94.3% | 89.3 | 5.7% |
| FD002 | 126+ | 57 | 30.87 | 37.44 | 77.2% | 89.3 | 1.8% |
| FD003 | 0–30 | 20 | 3.81 | 4.70 | 100.0% | 146.1 | 0.0% |
| FD003 | 31–60 | 21 | 7.88 | 10.83 | 100.0% | 180.1 | 0.0% |
| FD003 | 61–100 | 27 | 22.22 | 29.90 | 100.0% | 222.0 | 0.0% |
| FD003 | 101–125 | 17 | 31.06 | 39.49 | 100.0% | 249.4 | 0.0% |
| FD003 | 126+ | 15 | 25.61 | 32.19 | 100.0% | 249.6 | 0.0% |
| FD004 | 0–30 | 53 | 6.30 | 8.49 | 100.0% | 99.1 | 0.0% |
| FD004 | 31–60 | 38 | 11.68 | 15.32 | 100.0% | 128.6 | 0.0% |
| FD004 | 61–100 | 57 | 24.59 | 30.76 | 98.2% | 156.6 | 1.8% |
| FD004 | 101–125 | 33 | 25.89 | 36.59 | 93.9% | 160.2 | 6.1% |
| FD004 | 126+ | 67 | 29.72 | 38.82 | 97.0% | 160.5 | 3.0% |

Intervals use a symmetric split-conformal residual radius from one randomly
truncated observation per separate calibration engine, with the lower endpoint
floored at zero. Nominal 90% coverage assumes comparable endpoints. The official
truncation process and specific RUL groups can exhibit different coverage.
The table reports observed coverage for this benchmark.

These results quantify accuracy within NASA's simulation and its fault scenarios.
See the Kaggle comparison and methods in [README](../../README.md).
