# FD003 and FD004 prediction improvement

The original NASA test errors were available for diagnosis. The new model and all
selection rules were locked by grouped training validation before the comparison.
This is a retrospective comparison on the same benchmark engines. Its paired
intervals reflect variability across those engines with the fitted models fixed.

## Official test comparison

| Subset | Model | RMSE | MAE | NASA score | Near-failure bias | >10 cycles late at RUL ≤30 | >10 cycles early at RUL ≤30 | Coverage | Mean interval width |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FD003 | previous (previous) | 26.28 | 17.54 | 19,129.4 | +2.90 | 0/20 | 0/20 | 100.0% | 206.8 |
| FD003 | trend_median_guard (selected) | 20.01 | 13.03 | 4,943.8 | +0.38 | 0/20 | 0/20 | 100.0% | 220.5 |
| FD004 | previous (previous) | 29.22 | 20.26 | 317,716.5 | +4.09 | 9/53 | 1/53 | 98.0% | 141.6 |
| FD004 | trend_median_guard (selected) | 23.20 | 14.68 | 21,895.0 | +0.17 | 0/53 | 0/53 | 96.0% | 119.3 |

Positive bias means the model estimates more remaining life than observed.

- FD003 had an RMSE change of -6.27 cycles (95% paired interval [-8.74, -3.84]). Among engines with 30 cycles or less, 0 previous severe late estimates were corrected and 0 new ones appeared.
- FD004 had an RMSE change of -6.03 cycles (95% paired interval [-8.15, -3.98]). Among engines with 30 cycles or less, 9 previous severe late estimates were corrected and 0 new ones appeared.

## Where the errors came from

| Subset | Group | Engines | Share of original squared error | Original bias | Original RMSE | New RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FD003 | history <=60 | 6 | 25.8% | +48.08 | 54.53 | 37.79 |
| FD003 | history >60 | 94 | 74.2% | +10.74 | 23.35 | 18.30 |
| FD003 | RUL 0-30 | 20 | 0.6% | +2.90 | 4.70 | 2.98 |
| FD003 | RUL 31-60 | 21 | 3.6% | +4.25 | 10.83 | 8.14 |
| FD003 | RUL 61-100 | 27 | 34.9% | +17.51 | 29.90 | 21.49 |
| FD003 | RUL 101-125 | 17 | 38.4% | +28.16 | 39.49 | 29.97 |
| FD003 | RUL >= 126 | 15 | 22.5% | +13.31 | 32.19 | 26.75 |
| FD004 | history <=60 | 27 | 22.9% | +23.62 | 42.34 | 34.44 |
| FD004 | history >60 | 221 | 77.1% | +4.10 | 27.19 | 21.42 |
| FD004 | RUL 0-30 | 53 | 1.8% | +4.09 | 8.49 | 3.20 |
| FD004 | RUL 31-60 | 38 | 4.2% | +4.99 | 15.32 | 9.84 |
| FD004 | RUL 61-100 | 57 | 25.5% | +14.74 | 30.76 | 22.72 |
| FD004 | RUL 101-125 | 33 | 20.9% | +13.91 | 36.59 | 29.91 |
| FD004 | RUL >= 126 | 67 | 47.7% | -2.42 | 38.82 | 32.39 |
| FD004 | recent switches <85% | 154 | 71.0% | +4.59 | 31.25 | 25.15 |
| FD004 | recent switches >=85% | 94 | 29.0% | +8.91 | 25.56 | 19.57 |

History-length groups, RUL groups, and regime-switch groups overlap. Operating
regime is estimated from the three settings using the original training-fitted
clusters. Both subsets mix two simulated degradation modes and the released tables
supply no per-engine fault-mode labels. The cohort errors can locate the failure
patterns. They cannot assign individual errors to a fan or compressor fault.

## Candidate selection

Each candidate used only measurements observed up to the prediction cycle, including
30- and 75-cycle sensor slopes, changes relative to early observations, and trends
within the current operating regime. We compared mean and median boosting, extra
trees, target damping at 165 cycles, and mixtures. The optional late-life expert
reduces a point estimate only when its classifier identifies a high probability of
45 or fewer cycles remaining. Every candidate was scored on uncapped labels.

The selection rule used the original five development folds and required no increase
in severe near-failure overestimates, at most 0.5 cycles increase in near-failure
MAE, and at most two extra severe underestimates relative to the incumbent.
Among configurations within 0.5 cycles of the best eligible RMSE, the rule favored
fewer severe overestimates and a lower NASA score. The prior model could win.

| Subset | Model | Grouped validation RMSE | Severe late at RUL ≤30 | Near-failure MAE |
| --- | --- | ---: | ---: | ---: |
| FD003 | trend_median_guard | 27.41 | 1/80 | 2.56 |
| FD003 | previous | 32.23 | 4/80 | 3.57 |
| FD004 | trend_median_guard | 28.22 | 5/199 | 2.95 |
| FD004 | previous | 31.12 | 25/199 | 5.32 |

Intervals were recalibrated on separate training engines using one randomly
truncated endpoint per engine. Coverage and width are empirical on this test set.

These results apply to the NASA simulation. [NASA dataset description](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

## Post-selection check of the late-life specialist

I rescored the same fitted median-boosting component with its specialist adjustment disabled. This is a descriptive comparison on the same official endpoints.

| Subset | Configuration | RMSE | MAE at RUL ≤30 | Bias at RUL ≤30 | Severe late at RUL ≤30 |
| --- | --- | ---: | ---: | ---: | ---: |
| FD003 | Median boosting | 20.024 | 2.444 | +0.840 | 0/20 |
| FD003 | Median boosting plus specialist | 20.010 | 2.256 | +0.376 | 0/20 |
| FD004 | Median boosting | 23.199 | 2.820 | +0.675 | 0/53 |
| FD004 | Median boosting plus specialist | 23.196 | 2.582 | +0.174 | 0/53 |

The trend-based median model accounts for most of the improvement. The specialist further reduced average near-failure error and optimism on these endpoints.
