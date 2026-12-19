"""Validate NASA C-MAPSS text files and export labeled CSVs plus an audit."""
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "CMAPSSData"
CLEAN = ROOT / "CMAPSS_clean"
SETTINGS = [f"setting_{i}" for i in range(1, 4)]
SENSORS = [f"sensor_{i:02}" for i in range(1, 22)]
FEATURES = SETTINGS + SENSORS
COLUMNS = ["engine_id", "cycle"] + FEATURES
RUL = "rul_cycles"
SUBSETS = {
    "FD001": (100, 100, 1, 1),
    "FD002": (260, 259, 6, 1),
    "FD003": (100, 100, 1, 2),
    # The source files contain 249 training engines and 248 test labels.
    "FD004": (249, 248, 6, 2),
}
NONNEGATIVE_INT = re.compile(r"[0-9]+")


def read_table(path, columns, integer_columns):
    """Check every line before parsing, including the integer key syntax."""
    blank_lines = 0
    with path.open(encoding="ascii") as source:
        for line_number, line in enumerate(source, 1):
            tokens = line.split()
            if not tokens:
                blank_lines += 1
                continue
            if len(tokens) != len(columns):
                raise ValueError(f"{path.name}:{line_number}: incorrect field count")
            if any(not NONNEGATIVE_INT.fullmatch(token) for token in tokens[:integer_columns]):
                raise ValueError(f"{path.name}:{line_number}: invalid integer field")

    types = {
        column: "int64" if index < integer_columns else "float64"
        for index, column in enumerate(columns)
    }
    frame = pd.read_csv(
        path, sep=r"\s+", header=None, names=columns, dtype=types,
        float_precision="round_trip",
    )
    if frame.empty or not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{path.name}: empty table, missing value, or nonfinite value")
    return frame, blank_lines


def read_trajectory(path, expected_engines):
    frame, blank_lines = read_table(path, COLUMNS, 2)
    keys = ["engine_id", "cycle"]
    if frame.duplicated(keys).any():
        raise ValueError(f"{path.name}: duplicate engine-cycle key")
    lengths = frame.groupby("engine_id", sort=True)["cycle"].size()
    if lengths.index.tolist() != list(range(1, expected_engines + 1)):
        raise ValueError(f"{path.name}: unexpected engine IDs")
    sorted_frame = frame.sort_values(keys, ignore_index=True)
    expected_cycles = sorted_frame.groupby("engine_id").cumcount() + 1
    if not sorted_frame["cycle"].equals(expected_cycles):
        raise ValueError(f"{path.name}: a trajectory has missing or invalid cycles")
    return sorted_frame, lengths, blank_lines


def profile(frame, subset, split):
    values = frame[FEATURES]
    quartiles = values.quantile([0.25, 0.5, 0.75])
    q1, median, q3 = (quartiles.loc[q] for q in [0.25, 0.5, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    # A zero-width fence is not informative about tail behavior.
    flags = (values.lt(lower) | values.gt(upper)).sum().where(iqr.gt(0))
    return pd.DataFrame({
        "subset": subset, "split": split, "feature": FEATURES,
        "distinct_values": values.nunique(), "min": values.min(),
        "q1": q1, "median": median, "q3": q3, "max": values.max(),
        "mean": values.mean(), "sample_sd": values.std(),
        "median_absolute_deviation": values.sub(median).abs().median(),
        "tukey_flagged_readings": flags.astype("Int64"),
    }).reset_index(drop=True)


def write_csv(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n")
    restored = pd.read_csv(path, dtype=frame.dtypes.to_dict(), float_precision="round_trip")
    pd.testing.assert_frame_equal(frame, restored, check_exact=True)


def cycle_summary(values):
    return f"{values.min():g} / {values.median():g} / {values.max():g}"


def main():
    if CLEAN.exists():
        raise FileExistsError(f"{CLEAN.name} already exists. Choose a new output folder before rerunning.")

    tables = {}
    profiles = []
    summary_rows = []
    constant_rows = []
    blank_lines = 0
    for subset, (n_train, n_test, conditions, modes) in SUBSETS.items():
        train, train_lengths, train_blank = read_trajectory(RAW / f"train_{subset}.txt", n_train)
        test, test_lengths, test_blank = read_trajectory(RAW / f"test_{subset}.txt", n_test)
        rul, rul_blank = read_table(RAW / f"RUL_{subset}.txt", [RUL], 1)
        if len(rul) != n_test:
            raise ValueError(f"{subset}: expected one test RUL value per engine")
        rul.insert(0, "engine_id", test_lengths.index.to_numpy())
        train[RUL] = train["engine_id"].map(train_lengths) - train["cycle"]
        if not train.groupby("engine_id")[RUL].last().eq(0).all():
            raise ValueError(f"{subset}: training trajectories must end at RUL 0")

        tables[f"train_{subset}.csv"] = train
        tables[f"test_{subset}.csv"] = test
        tables[f"RUL_{subset}.csv"] = rul
        profiles.extend([profile(train, subset, "train"), profile(test, subset, "test")])
        constants = [feature for feature in FEATURES if train[feature].nunique() == 1]
        constant_rows.append(f"- {subset}: {', '.join(constants) or 'none'}")
        summary_rows.append(
            f"| {subset} | {conditions} | {modes} | {n_train} / {n_test} | "
            f"{len(train):,} / {len(test):,} | {cycle_summary(train_lengths)} | "
            f"{cycle_summary(test_lengths)} | {cycle_summary(rul[RUL])} |"
        )
        blank_lines += train_blank + test_blank + rul_blank

    n_rows = sum(len(table) for name, table in tables.items() if not name.startswith("RUL_"))
    n_labels = sum(len(table) for name, table in tables.items() if name.startswith("RUL_"))
    report = f"""# NASA C-MAPSS data quality and exploratory analysis

Scanned all {n_rows:,} sensor rows and all {n_labels:,} test labels across the 12 original text files.
The scan found zero missing or nonfinite values, zero duplicate engine-cycle keys,
zero trajectories with missing cycles, and {blank_lines} whitespace-only lines.

| Subset | Conditions | Fault modes | Train / test engines | Train / test rows | Train cycles min / median / max | Test observed cycles min / median / max | Test terminal RUL min / median / max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(summary_rows)}

FD001 and FD003 use one operating condition. FD002 and FD004 use six, so
their pooled sensor distributions combine operating conditions. Each row is
one simulated operating cycle and each engine contributes repeated observations.
The test runs are truncated before the end of their full trajectories. Test
lengths in the table are observed prefixes. Fault modes are specified at the
subset level in NASA's data description.

The NASA README lists FD004 as 248 training and 249 test engines. The source
trajectory files contain 249 training and 248 test engines, and the source
RUL file has 248 labels. The table reports the observed counts.

## Output schema and cleaning

- Converted whitespace-delimited records to comma-delimited CSVs with headers
  and sorted each trajectory table by engine ID and cycle. All sensor rows
  and measurements were retained. The original text files were left intact.
- The 26 original fields are engine ID, cycle, three operating settings, and
  21 sensor readings. Settings and sensors use positional names. Their
  original numerical scales are retained. Cycles and RUL are measured in cycles.
- Training RUL is the engine's final cycle minus the current cycle. RUL is zero
  on the last training row for each engine.
- Each NASA test label is paired with its engine ID by the dataset's 1-based
  ordering and is kept in a separate CSV for evaluation at the last observed
  cycle. Engine IDs are local to each subset and split and may repeat across files.
- No imputation, outlier removal, normalization, or feature selection was applied.

## Constant columns in NASA's training splits

{chr(10).join(constant_rows)}

Constants were retained so the four subsets share the same feature schema.
Treat the lists as descriptive. Choose features and fit preprocessing using
only the training engines in each validation fold. Split by engine ID within a
subset and keep the NASA test split for final evaluation. Keep RUL and engine ID
out of the model inputs.

## Feature distributions

`feature_profile.csv` summarizes all 24 measurement and setting columns by
subset and split. It includes quantiles, mean, sample standard deviation, and
unscaled median absolute deviation. Tukey counts use 1.5 times the IQR outside
each quartile and are blank where the IQR is zero. These aggregate flags can
include valid operating regimes or wear behavior. The test profiles are supplied
for descriptive QA.

Source dataset. [NASA C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data).
Reproduce with `python prepare_cmapss.py` from the AIML folder with the original
`CMAPSSData` folder present and the output folder absent. Used Python
{sys.version.split()[0]}, pandas {pd.__version__}, and NumPy {np.__version__}.
"""

    with TemporaryDirectory(prefix=".cmapss-", dir=ROOT) as temporary:
        staged = Path(temporary) / CLEAN.name
        staged.mkdir()
        for name, table in tables.items():
            write_csv(table, staged / name)
        pd.concat(profiles, ignore_index=True).to_csv(
            staged / "feature_profile.csv", index=False, lineterminator="\n"
        )
        (staged / "DATA_QUALITY.md").write_text(report, encoding="utf-8")
        staged.rename(CLEAN)
    print(report)


if __name__ == "__main__":
    main()
