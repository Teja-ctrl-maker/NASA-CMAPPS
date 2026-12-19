# DS02 ensemble selection and full-rate DS03 transfer

Selected configuration: {'model': 'tree_mean', 'weight': np.float64(0.75), 'policy': 'both'}.

Compared 84 configurations of regularized ridge, extremely randomized trees,
histogram gradient boosting, and three ensembles, plus the bounded incumbent.
Used nested leave-one-engine-out DS02 development forecasts. Inner features
exclude both the inner validation engine and the outer validation engine.
Ranked eligible configurations by R². Eligibility required no deterioration in
near-failure MAE or severe errors and at most two extra premature warnings.
The locked bundle and selected configuration were written before DS03 scoring.
DS03 is a previously examined retrospective benchmark.

| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | bounded | 0.82234 | 9.462 | 4.127 | 10/465 | 40/465 |
| all | selected | 0.82443 | 9.406 | 3.798 | 10/465 | 40/465 |
| dev | bounded | 0.83454 | 9.119 | 4.296 | 10/279 | 20/279 |
| dev | selected | 0.83891 | 8.998 | 3.934 | 10/279 | 20/279 |
| test | bounded | 0.80397 | 9.958 | 3.873 | 0/186 | 20/186 |
| test | selected | 0.80262 | 9.992 | 3.594 | 0/186 | 20/186 |

Paired engine-bootstrap RMSE change, 95% interval: [-0.302, +0.081] flights.
A forecast may rise only to 10 flights. Any forecast above 10 can only fall.
A severe late error exceeds true RUL by more than 10 flights when true RUL is at most 30.
