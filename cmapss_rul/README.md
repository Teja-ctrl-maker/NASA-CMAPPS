# C-MAPSS remaining useful life prediction

Python pipeline for FD001–FD004. Each estimate is in operating cycles and uses only the selected engine's observed prefix. Benchmark results represent NASA's simulated engines. [Official benchmark](runs/benchmark/official/BENCHMARK.md). [NASA data and target definition](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)


## Final pipeline

Use one command for all four subsets. When a file contains one subset, pass `--subset`. For a mixed file, provide a `subset` column containing FD001 through FD004 on each row and omit `--subset`. Engine IDs may repeat across subsets. The output includes the selected model and one prediction and interval per subset and engine.

```powershell
python -m cmapss_rul.final predict --subset FD002 --input CMAPSS_clean/test_FD002.csv --output final_fd002_predictions.csv
python -m cmapss_rul.final predict --input mixed_sensor_histories.csv --output final_predictions.csv
```

The [final benchmark](runs/final/FINAL_BENCHMARK.md) explains the four routes and the comparison with the previous models. The routing manifest pins the saved local model bundles. To recreate the comparison, run `python -m cmapss_rul.final compare`. To recreate the manifest and tables in a fresh directory, run `python -m cmapss_rul.final build --run cmapss_rul/runs/final_reproduction`.

## Run from AIML

The pipeline uses NumPy, pandas, scikit-learn, joblib, threadpoolctl, and CPU PyTorch. The benchmark environment uses Python 3.14.6, NumPy 2.4.6, pandas 2.3.3, scikit-learn 1.9.0, joblib 1.5.3, threadpoolctl 3.5.0, and PyTorch 2.13.0+cpu. The cleaned source CSVs are in `CMAPSS_clean`. The default bundled run is in `cmapss_rul/runs/benchmark`.

```powershell
python -m unittest cmapss_rul.test_pipeline -v
python -m cmapss_rul train --run cmapss_rul/runs/reproduction
python -m cmapss_rul evaluate --run cmapss_rul/runs/reproduction
python -m cmapss_rul predict --subset FD002 --input CMAPSS_clean/test_FD002.csv --output fd002_predictions.csv
```

Use a new run directory to reproduce a benchmark. Training can also be run one subset at a time with `--subset`. The evaluator requires four completed selection manifests and the matching training files. Use `--run` with the desired model directory when predicting. Load model files that were produced by this pipeline and are under your control.

The prediction CSV requires `engine_id`, `cycle`, `setting_1` through `setting_3`, and `sensor_01` through `sensor_21`. For each engine, provide consecutive observed cycles beginning at 1. The output contains one row per engine with the last cycle, predicted RUL, and lower and upper nominal 90% prediction limits. A single observed cycle is supported. Extra input columns are ignored.

## Candidate designs from Kaggle and the literature

| Source | What the code does | Matched comparison here |
| --- | --- | --- |
| CaliforniaDog | Median, ridge, and random forest using 30-cycle summaries on FD001. Holds out whole engines and uses a 125-cycle training cap. [Notebook](https://www.kaggle.com/code/californiadog/predictive-maintenance-with-nasa-c-mapss) | Rebuild ridge and random forest from scratch, retain engine-level splitting, and compare uncapped and capped training. |
| Carl Kirstein | FD001 SVR, random forest, and stacked LSTM. Uses a random validation split on training samples in the LSTM workflow. [Notebook](https://www.kaggle.com/code/carlkirstein/predictive-maintenance-nasa-turbofan-regression) | Compare a similar model family with engine-disjoint validation and a shared test protocol. |
| Nafisur Rahman | Two-layer Keras LSTM, min–max scaling, and a built-in validation fraction. [Notebook](https://www.kaggle.com/code/nafisur/predictive-maintenance-using-lstm-on-sensor-data) | Use a compact LSTM with an explicit padding mask and fit preprocessing inside the fold. |
| DataMaverick | FD002 Transformer using 30-cycle windows. Scaling precedes the split, which is over windows derived from the training file. [Notebook](https://www.kaggle.com/code/yuanchunhong/transformer-for-remaining-useful-life-prediction) | Use a small residual TCN as the main convolutional alternative and benchmark against the official labels only after selection. [Published TCN study](https://www.mdpi.com/2076-3417/14/17/7723) |

## Validation design

- Reserve 20% of training engines per subset (rounded upward) for interval calibration. Five disjoint development folds compare the same synthetic landmarks across models. Each validation engine contributes one randomly selected available landmark per RUL band. Training samples up to 32 evenly spaced cycles per engine.
- Compare age-only, ridge, random forest, histogram gradient boosting, an LSTM, and a residual TCN. Sequence windows are 30 or 60 cycles. For FD002 and FD004 the 30-cycle candidates also compare condition-normalized readings with globally scaled readings, raw settings, and same-regime histories. All features use current or earlier readings. Training-capped candidates are sensitivity checks scored against uncapped RUL. Candidate names use model, preprocessing mode, window, and target cap in that order. The final field is raw for uncapped targets.
- During selection, a model must keep the overestimate-by-more-than-10 rate at RUL ≤30 within two percentage points of the best boosted baseline. Compare eligible candidates by RMSE and use the NASA score to break ties within half a cycle. Tree–sequence blends use predeclared tree weights of 25%, 50%, and 75%. Keep the best eligible single model when the blend improves RMSE by less than half a cycle and has no lower NASA penalty.
- Refit selected configurations on the development engines and calibrate the interval radius using one reproducible random endpoint per calibration engine. Check actual interval coverage and interval width at the official endpoints. The held-out test truncation pattern can differ from the calibration pattern, and profile-specific coverage is empirical. [Conformal RUL study](https://papers.phmsociety.org/index.php/ijphm/article/view/4724)
- The official report has predictions and paired bootstrap comparisons with uncapped boosted trees. The test files are read after all four training manifests have been locked. The reported differences reflect these test engines and the fitted models.

## Artifacts

- Each run contains one directory per subset with the model bundle, selection manifest, out-of-fold predictions, candidate scores, and calibration residuals.
- `official/BENCHMARK.md` contains the official test results and errors by RUL band. `official/predictions.csv` contains all 707 endpoint predictions, comparators, and NASA labels.
## FD003 and FD004 follow-up

The follow-up compares the original prediction models with multiscale sensor-trend models and a gated late-life specialist. It preserves the original run. Results and the retrospective test caveat are in the [follow-up report](runs/fd003_fd004_improvement/official/REPORT.md).

```powershell
python -m cmapss_rul.improvement train --run cmapss_rul/runs/improvement_reproduction
python -m cmapss_rul.improvement evaluate --run cmapss_rul/runs/improvement_reproduction
python -m cmapss_rul.improvement predict --subset FD004 --input CMAPSS_clean/test_FD004.csv --output fd004_followup_predictions.csv
```

Omit `--run` when using the saved follow-up models. The input and prediction schema is the same as the original pipeline. Use the original command for FD001 and FD002.

## N-CMAPSS DS02 follow-up

The N-CMAPSS input schema requires a refit. The [DS02 benchmark](runs/ncmapss_validation/results/REPORT.md) covers the original refit. The [age and sensor comparison](runs/ncmapss_validation/hybrid/REPORT.md) evaluates blends and regression corrections. The [flight-exposure follow-up](runs/ncmapss_validation/exposure_hybrid/REPORT.md) compares recorded-duration estimates with the age baseline and sensor hybrids.

To reproduce with the saved DS02 flight summaries, use fresh output directories and run the two modules in order.

```powershell
python -m cmapss_rul.ncmapss_hybrid --output cmapss_rul/runs/ncmapss_validation/hybrid_reproduction
python -m cmapss_rul.ncmapss_exposure --hybrid-run cmapss_rul/runs/ncmapss_validation/hybrid_reproduction --output cmapss_rul/runs/ncmapss_validation/exposure_reproduction
```

## DS02-tuned ensemble comparison

The [ensemble benchmark](runs/ncmapss_validation/ds02_ensemble_ds03/REPORT.md) compares four residual estimators and three combinations against the bounded physics rule. It uses the saved full-rate DS03 forecasts and fits the residual models on DS02 development engines only.

```powershell
python -m cmapss_rul.ncmapss_ensemble fit --output cmapss_rul/runs/ncmapss_validation/ensemble_reproduction
python -m cmapss_rul.ncmapss_ensemble score --output cmapss_rul/runs/ncmapss_validation/ensemble_reproduction
```
