# FD001 and FD002 model transfer

The original NASA test errors were available for diagnosis. The new model and all
selection rules were locked by grouped training validation before the comparison.
This is a retrospective comparison on the same benchmark engines. Its paired
intervals reflect variability across those engines with the fitted models fixed.

## Official test comparison

| Subset | Model | RMSE | MAE | NASA score | Near-failure bias | >10 cycles late at RUL ≤30 | >10 cycles early at RUL ≤30 | Coverage | Mean interval width |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FD001 | previous (previous) | 17.52 | 12.34 | 737.0 | +1.09 | 0/25 | 0/25 | 84.0% | 51.9 |
| FD001 | trend_median_guard (selected) | 17.44 | 12.17 | 773.3 | +0.94 | 0/25 | 0/25 | 80.0% | 45.0 |
| FD002 | previous (previous) | 22.55 | 14.86 | 5,111.2 | +0.16 | 0/61 | 0/61 | 92.3% | 81.4 |
| FD002 | trend_median_guard (selected) | 20.75 | 13.69 | 3,278.0 | -0.05 | 0/61 | 0/61 | 93.8% | 85.7 |

Positive bias means the model estimates more remaining life than observed.

- FD001 had an RMSE change of -0.08 cycles (95% paired interval [-2.09, +1.87]). Among engines with 30 cycles or less, 0 previous severe late estimates were corrected and 0 new ones appeared.
- FD002 had an RMSE change of -1.81 cycles (95% paired interval [-2.99, -0.65]). Among engines with 30 cycles or less, 0 previous severe late estimates were corrected and 0 new ones appeared.

## Where the errors came from

| Subset | Group | Engines | Share of original squared error | Original bias | Original RMSE | New RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FD001 | history <=60 | 12 | 29.9% | +20.48 | 27.67 | 29.10 |
| FD001 | history >60 | 88 | 70.1% | -1.73 | 15.63 | 15.18 |
| FD001 | RUL 0-30 | 25 | 0.7% | +1.09 | 2.90 | 3.14 |
| FD001 | RUL 31-60 | 14 | 2.4% | -1.55 | 7.21 | 9.26 |
| FD001 | RUL 61-100 | 28 | 27.2% | +2.80 | 17.27 | 16.20 |
| FD001 | RUL 101-125 | 22 | 50.2% | +4.76 | 26.46 | 26.21 |
| FD001 | RUL >= 126 | 11 | 19.6% | -8.60 | 23.36 | 24.35 |
| FD002 | history <=60 | 39 | 35.1% | +11.54 | 34.41 | 30.16 |
| FD002 | history >60 | 220 | 64.9% | -2.90 | 19.72 | 18.59 |
| FD002 | RUL 0-30 | 61 | 0.5% | +0.16 | 3.17 | 2.67 |
| FD002 | RUL 31-60 | 41 | 2.4% | +1.60 | 8.78 | 7.00 |
| FD002 | RUL 61-100 | 65 | 24.5% | +11.09 | 22.26 | 20.33 |
| FD002 | RUL 101-125 | 35 | 12.0% | +6.08 | 21.26 | 21.14 |
| FD002 | RUL >= 126 | 57 | 60.7% | -20.99 | 37.44 | 34.16 |
| FD002 | recent switches <85% | 162 | 48.7% | +1.40 | 19.90 | 18.21 |
| FD002 | recent switches >=85% | 97 | 51.3% | -4.27 | 26.39 | 24.41 |

History-length groups, RUL groups, and regime-switch groups overlap. Operating
regime is estimated from the three settings using the original training-fitted
clusters. Both subsets mix two simulated degradation modes and the released tables
supply no per-engine fault-mode labels. The cohort errors can locate the failure
patterns. They cannot assign individual errors to a fan or compressor fault.

## Candidate selection

The guarded median-boosting design from FD003 and FD004 was prespecified for
the FD001 and FD002 transfer. Only its fitted parameters and calibration radius
changed. Both models were compared on the original engine disjoint folds.
The challenger was scored on the official endpoints regardless of the validation winner.

| Subset | Model | Grouped validation RMSE | Severe late at RUL ≤30 | Near-failure MAE |
| --- | --- | ---: | ---: | ---: |
| FD001 | trend_median_guard | 22.56 | 0/80 | 2.51 |
| FD001 | previous | 24.66 | 1/80 | 2.99 |
| FD002 | trend_median_guard | 22.07 | 0/208 | 2.62 |
| FD002 | previous | 23.82 | 4/208 | 3.39 |

Intervals were recalibrated on separate training engines using one randomly
truncated endpoint per engine. Coverage and width are empirical on this test set.

These results apply to the NASA simulation. [NASA dataset description](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
