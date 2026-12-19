# Full-rate NASA DS03 transfer

The earlier rule changed RMSE from 9.78 to 9.66 flights.
Severe near-failure overestimates changed from 16 to
10 across 465 near-failure forecasts.

NASA's original HDF5 member contains 9,822,837 1 Hz samples,
1,101 flights, and 15 engines. The existing
feature extractor used the full-rate source to select 64 samples from the upper
altitude quartile of each completed flight. Both rules received identical inputs.

The previous study stored predictions and a selected rule. I materialized the
same frozen model from the original six DS02 development engines and reproduced
all 202 saved DS02 predictions within
2.84e-14 flights before reading DS03.
DS03 was used for inference and scoring only. The bundle hash stayed fixed.

| Model | RMSE | MAE | MAE at RUL ≤30 | Severe late at RUL ≤30 | Severe late at RUL 21–30 | Severe early at RUL ≤30 | Missed 30-flight warnings | Premature 30-flight warnings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exposure | 10.04 | 8.08 | 6.36 | 32/465 | 10/150 | 70/465 | 48 | 74 |
| incumbent | 9.78 | 7.61 | 5.23 | 16/465 | 10/150 | 70/465 | 44 | 74 |
| earlier | 9.66 | 7.32 | 4.58 | 10/465 | 8/150 | 70/465 | 28 | 75 |

Severe late means a forecast more than 10 flights above true RUL.
The same absolute threshold in the opposite direction defines severe early.
Paired 95% engine-bootstrap interval for new minus old RMSE was [-0.32, +0.02] flights.
Per-engine RMSE improved on 11, increased on
3, and was unchanged on 1.
Flights are correlated within the 15 independent simulated engine histories.

| Original NASA DS03 partition | Engines | Flights | Incumbent RMSE | Earlier RMSE | Incumbent severe late | Earlier severe late |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 9 | 663 | 9.41 | 9.26 | 16/279 | 10/279 |
| test | 6 | 438 | 10.30 | 10.25 | 0/186 | 0/186 |

Both NASA DS03 partitions are external to the DS02 fit.
The dev/test partition labels are reported for transparency only. These are
the same engines that were used in the earlier decimated DS03 comparison.

Run the evaluation from AIML with python -m cmapss_rul.ncmapss_fullrate evaluate.
To save a replay, copy the frozen bundle and freeze.json to a fresh folder and
pass that folder to --output. The scoring command does not fit model parameters.

[NASA original archive listing](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) · [Dataset paper](https://www.mdpi.com/2306-5729/6/1/5)
