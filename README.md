# C-MAPSS remaining useful life

This Python project predicts remaining operating cycles from recorded turbofan sensor histories. The final predictor selects a trained model for each of the NASA FD001–FD004 subsets.

## Run a prediction

From the repository root with Python 3.14, run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m cmapss_rul.final predict --input examples/sensor_histories.csv --output final_predictions.csv
.\.venv\Scripts\python.exe -m unittest cmapss_rul.test_pipeline -v
```

The example contains the first ten observed cycles of one NASA test engine per subset. It produces four rows with the last observed cycle, selected model, predicted RUL and nominal 90% interval. Engine IDs may repeat across subsets. The test suite uses small excerpts of NASA training histories under examples/test_fixtures, so it also runs without the full dataset. Each history needs consecutive cycles beginning at 1. See the [pipeline guide](cmapss_rul/README.md) for the input columns and a single-subset example.

The committed model bundles and routing manifest enable inference without training or downloading the full dataset. The routing manifest verifies the model and selection files before prediction. Use trusted model bundles.

## Reproduce the research

- For training or scoring FD001–FD004, obtain the [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data). Unpack the train, test and RUL text files into CMAPSSData, then run python prepare_cmapss.py from the root. This produces CMAPSS_clean. Follow the pipeline guide to train and evaluate into a new run directory.
- Full N-CMAPSS workflows require separate DS02 and DS03 HDF5 files. The fetch_ncmapss and fetch_ds03 modules accept the local destination folder. Use the default source folder cmapss_rul/runs/ncmapss_validation/source or supply the study's input path. The historical compact DS03 input used by ncmapss_earlier must also be supplied locally for that workflow.
- The [final benchmark](cmapss_rul/runs/final/FINAL_BENCHMARK.md) documents the four routes and their evaluation limits. [Project structure](docs/PROJECT_STRUCTURE.md) lists the main entry points.
