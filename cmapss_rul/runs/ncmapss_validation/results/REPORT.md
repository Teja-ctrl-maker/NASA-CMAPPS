# N-CMAPSS validation

The refit reached 12.27 flights RMSE and 10.20 MAE on
3 NASA held-out engines. The age-only RMSE was 9.48 flights.
Severe overestimates occurred on 33/93 near-failure
flights across 3/3 engines.

## Frozen C-MAPSS pipeline

Direct scoring is unsupported. The frozen FD models expect three C-MAPSS settings
and 21 sensor channels with the original cycle representation. The N-CMAPSS files
have four scenario channels and 14 measured channels at 1 Hz within each flight.
The frozen model's schema check rejects the actual N-CMAPSS inputs. No values were
invented to fill the missing channels. No frozen bundles or routes were changed.

## Held-out test of the refit design

Scenario columns are alt, Mach, TRA, T2. Measured columns are T24, T30, T48, T50, P15, P2, P21, P24, Ps30, P40, P50, Nf, Nc, Wf.
For each completed flight, compute channel medians over samples at or above that
flight's altitude 75th percentile. The model uses only current and prior flights.
Reuse the original causal trend features, median gradient booster, and downward
late-life guard. Refit the three operating-condition clusters, booster, and guard
on N-CMAPSS development engines. Train on all their available flights.
Only measured sensors and scenario settings go into the predictor. The file's
health flags, fault labels, virtual measurements, and test RUL are excluded from
features. The flight numbers build trajectories and provide age.

| Subset | NASA split | Units | Flights | 1 Hz samples |
| --- | --- | ---: | ---: | ---: |
| DS02 | dev | 6 | 446 | 5,263,447 |
| DS02 | test | 3 | 202 | 1,253,743 |

The primary protocol fits the included NASA development engines and tests each
file's NASA test engines.

For a single-file run, leave-one-engine-out is a secondary check across all
engines in that file. It uses a separate model per held-out engine, with NASA's
development/test split reserved for the primary result.

| Protocol | Test subset | Model | RMSE | MAE | MAE at RUL ≤30 | Severe late flights | Engines with severe late errors | Max near overestimate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NASA development split | DS02 | age_prior | 9.48 | 7.74 | 8.56 | 32/93 | 2/3 | 15.33 |
| NASA development split | DS02 | median | 12.79 | 10.70 | 10.65 | 51/93 | 3/3 | 26.98 |
| NASA development split | DS02 | guarded_median | 12.27 | 10.20 | 9.55 | 33/93 | 3/3 | 26.98 |
| DS02 leave one engine out | DS02 | age_prior | 9.79 | 8.22 | 7.44 | 66/279 | 4/9 | 14.62 |
| DS02 leave one engine out | DS02 | median | 9.36 | 7.96 | 6.47 | 46/279 | 6/9 | 19.23 |
| DS02 leave one engine out | DS02 | guarded_median | 9.32 | 7.84 | 6.13 | 38/279 | 5/9 | 19.20 |

Errors and lead times are in flights. Severe late means an estimate more than
10 flights above truth when 30 or fewer remain. The CSV records signed near bias,
early errors, and missed 30-flight warnings as separate metrics. Rows within an
engine are correlated, so the engine counts matter more for reliability than the
number of flights. Selected landmarks are also provided to show individual engines.
This experiment checks point predictions. It does not estimate transferable interval
coverage or real-flight failure risk from these simulated engine trajectories.

Dataset release and documentation. [NASA repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) · [Dataset paper](https://www.mdpi.com/2306-5729/6/1/5)

The interrupted NASA extraction was completed from a pinned HDF5 mirror.
The completed file matched the mirror's published SHA-256.
See provenance.json for the dataset revision and digest.
