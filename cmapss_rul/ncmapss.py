"""Validate a refit of the guarded median design on N-CMAPSS held-out engines."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import INPUTS, KEYS, TARGET, fit_preprocessing, validate_histories
from .fetch_ncmapss import FILES
from .final import FINAL_RUN
from .improvement import candidate_points, fit_estimators, parts_for, trend_examples

DEFAULT_OUTPUT = FINAL_RUN.with_name("ncmapss_validation")
DATASETS = {name.split("_")[1].split("-")[0]: name for name in FILES}
MODELS = ("age_prior", "median", "guarded_median")
NEAR_LIMIT = 30
SEVERE = 10


def names(data, key):
    return tuple(cell.decode("utf-8").strip() if isinstance(cell, bytes) else str(cell).strip()
                 for cell in np.ravel(data[key][:]))


def flight_bounds(aux, unit, cycle):
    last = None
    start = 0
    columns = sorted([unit, cycle])
    for begin in range(0, len(aux), 262144):
        block = aux[begin:begin + 262144, columns]
        if not len(block):
            continue
        if last is not None and np.any(block[0] != last):
            yield start, begin
            start = begin
        transitions = np.flatnonzero(np.any(np.diff(block, axis=0) != 0, axis=1)) + 1
        for index in transitions:
            stop = begin + int(index)
            yield start, stop
            start = stop
        last = block[-1]
    if last is not None:
        yield start, len(aux)


def aggregate(path, split):
    with h5py.File(path, "r") as source:
        settings = names(source, "W_var")
        sensors = names(source, "X_s_var")
        auxiliary = [name.lower() for name in names(source, "A_var")]
        unit = auxiliary.index("unit")
        cycle = auxiliary.index("cycle")
        altitude = tuple(name.lower() for name in settings).index("alt")
        scenarios = source[f"W_{split}"]
        measurements = source[f"X_s_{split}"]
        aux = source[f"A_{split}"]
        labels = source[f"Y_{split}"]
        if len({len(scenarios), len(measurements), len(aux), len(labels)}) != 1:
            raise ValueError(f"{path.name}: inconsistent sample counts")
        if len(settings) != scenarios.shape[1] or len(sensors) != measurements.shape[1]:
            raise ValueError(f"{path.name}: column metadata does not match data")
        all_rows = []
        for start, stop in flight_bounds(aux, unit, cycle):
            location = aux[start]
            w, x = scenarios[start:stop], measurements[start:stop]
            y = np.asarray(labels[start:stop]).ravel()
            if not (np.isfinite(w).all() and np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError(f"{path.name}: nonfinite values at offset {start}")
            if not np.all(y == y[0]) or y[0] < 0 or y[0] % 1:
                raise ValueError(f"{path.name}: nonconstant or invalid RUL within flight")
            high = w[:, altitude] >= np.quantile(w[:, altitude], 0.75)
            all_rows.append(np.r_[
                location[unit], location[cycle], y[0], stop - start, int(high.sum()),
                np.median(w[high], axis=0), np.median(x[high], axis=0),
            ])
    columns = KEYS + [TARGET, "samples", "high_altitude_samples", *settings, *sensors]
    flights = pd.DataFrame(all_rows, columns=columns)
    counts = KEYS + [TARGET, "samples", "high_altitude_samples"]
    if (flights[counts] % 1 != 0).any().any():
        raise ValueError(f"{path.name}: noninteger flight metadata")
    flights[counts] = flights[counts].astype("int64")
    flights = flights.sort_values(KEYS, ignore_index=True)
    if not flights.cycle.eq(flights.groupby("engine_id").cumcount() + 1).all():
        raise ValueError(f"{path.name}: invalid flight sequence")
    if not flights[TARGET].eq(flights.groupby("engine_id").cycle.transform("max") - flights.cycle).all():
        raise ValueError(f"{path.name}: supplied labels differ from final cycle minus current cycle")
    print(f"{path.name} {split}: {len(flights)} flights, {flights.engine_id.nunique()} engines", flush=True)
    return flights, settings, sensors


def verify_origin(path):
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != manifest["sha256"] or path.stat().st_size != manifest["bytes"]:
        raise ValueError(f"{path.name}: NASA member digest mismatch")
    return manifest


def load_splits(root, datasets):
    splits = {}
    details = []
    shared_schema = None
    for ds in datasets:
        filename = DATASETS[ds]
        path = root / filename
        provenance = verify_origin(path)
        for split in ("dev", "test"):
            flights, settings, sensors = aggregate(path, split)
            schema = (settings, sensors)
            if shared_schema is not None and schema != shared_schema:
                raise ValueError("N-CMAPSS files have inconsistent feature metadata")
            shared_schema = schema
            flights["original_unit"] = flights.engine_id
            flights.engine_id += 1000 * int(ds[-2:])
            flights["dataset"] = ds
            flights["split"] = split
            splits[ds, split] = flights
            details.append({
                "dataset": ds, "split": split, "engines": flights.engine_id.nunique(),
                "flights": len(flights), "samples": int(flights.samples.sum()),
                "units": sorted(flights.original_unit.unique().tolist()), "source": provenance,
            })
        if set(splits[ds, "dev"].engine_id) & set(splits[ds, "test"].engine_id):
            raise ValueError(f"{ds}: NASA development and test units overlap")
    return splits, shared_schema, details


def fit_and_evaluate(splits, schema, train_sets, test_sets, protocol):
    settings, sensors = schema
    train = pd.concat([splits[ds, "dev"] for ds in train_sets], ignore_index=True)
    test = pd.concat([splits[ds, "test"] for ds in test_sets], ignore_index=True)
    if set(train.engine_id) & set(test.engine_id):
        raise ValueError("Engine leakage")
    options = {"settings_columns": settings, "sensor_columns": sensors}
    prep = fit_preprocessing(train, "N-CMAPSS", **options, n_regimes=3)
    endpoints, features = trend_examples(train, prep, "all", **options)
    names = ["trend_median", "trend_median_guard"]
    needed = set().union(*(parts_for(name) for name in names))
    models = fit_estimators(features, endpoints[TARGET].to_numpy(), needed)
    lifetimes = train.groupby("engine_id").cycle.max().to_numpy()

    # Inference receives observations and engine/cycle IDs only.
    input_frame = test.loc[:, KEYS + list(settings) + list(sensors)]
    endpoints, features = trend_examples(input_frame, prep, "all", **options)
    pred = candidate_points(models, features, names)
    age = []
    for cycle in endpoints.cycle:
        survivors = lifetimes[lifetimes >= cycle]
        age.append(float(np.mean(survivors - cycle)) if len(survivors) else 0.0)
    estimates = endpoints[KEYS].assign(
        protocol=protocol, age_prior=age, median=pred["trend_median"],
        guarded_median=pred["trend_median_guard"],
    )
    estimates = estimates.merge(test[KEYS + ["dataset", "original_unit", TARGET]],
                                on=KEYS, validate="one_to_one")
    if len(estimates) != len(test) or not np.isfinite(estimates[list(MODELS)].to_numpy()).all():
        raise ValueError("Missing or invalid held-out predictions")
    return estimates


def metrics(frame, column):
    y = frame[TARGET].to_numpy()
    estimate = frame[column].to_numpy()
    error = estimate - y
    near = y <= NEAR_LIMIT
    non_near = ~near
    late = near & (error > SEVERE)
    close = error[near]
    return {
        "engines": frame.engine_id.nunique(), "flights": len(frame),
        "rmse": np.sqrt(np.mean(error**2)), "mae": np.mean(np.abs(error)),
        "near_flights": int(near.sum()), "near_engines": frame.loc[near, "engine_id"].nunique(),
        "near_mae": np.mean(np.abs(close)) if len(close) else np.nan,
        "near_bias": np.mean(close) if len(close) else np.nan,
        "severe_late": int(late.sum()), "severe_late_engines": frame.loc[late, "engine_id"].nunique(),
        "severe_early": int((near & (error < -SEVERE)).sum()),
        "max_near_overestimate": np.max(close) if len(close) else np.nan,
        "missed_30_flight_warning": int((near & (estimate > NEAR_LIMIT)).sum()),
        "early_30_flight_warning": int((non_near & (estimate <= NEAR_LIMIT)).sum()),
    }


def summarize(data):
    rows = []
    for protocol, group in data.groupby("protocol", sort=False):
        cohorts = list(group.groupby("dataset", sort=True))
        if len(cohorts) > 1:
            cohorts.insert(0, ("pooled", group))
        for ds, frame in cohorts:
            for model in MODELS:
                rows.append({"protocol": protocol, "dataset": ds, "model": model, **metrics(frame, model)})
    return pd.DataFrame(rows)


def write_report(summary, details, settings, sensors, output):
    primary_name = "NASA development split" if len(details) == 2 else "Pooled development"
    primary = summary[summary.protocol.eq(primary_name)]
    if primary.dataset.eq("pooled").any():
        primary = primary[primary.dataset.eq("pooled")]
    age = primary[primary.model.eq("age_prior")].iloc[0]
    guarded = primary[primary.model.eq("guarded_median")].iloc[0]
    report = [
        "# N-CMAPSS validation", "",
        f"The refit reached {guarded.rmse:.2f} flights RMSE and {guarded.mae:.2f} MAE on",
        f"{guarded.engines} NASA held-out engines. The age-only RMSE was {age.rmse:.2f} flights.",
        f"Severe overestimates occurred on {guarded.severe_late}/{guarded.near_flights} near-failure",
        f"flights across {guarded.severe_late_engines}/{guarded.near_engines} engines.", "",
        "## Frozen C-MAPSS pipeline", "",
        "Direct scoring is unsupported. The frozen FD models expect three C-MAPSS settings",
        "and 21 sensor channels with the original cycle representation. The N-CMAPSS files",
        "have four scenario channels and 14 measured channels at 1 Hz within each flight.",
        "The frozen model's schema check rejects the actual N-CMAPSS inputs. No values were",
        "invented to fill the missing channels. No frozen bundles or routes were changed.", "",
        "## Held-out test of the refit design", "",
        f"Scenario columns are {', '.join(settings)}. Measured columns are {', '.join(sensors)}.",
        "For each completed flight, compute channel medians over samples at or above that",
        "flight's altitude 75th percentile. The model uses only current and prior flights.",
        "Reuse the original causal trend features, median gradient booster, and downward",
        "late-life guard. Refit the three operating-condition clusters, booster, and guard",
        "on N-CMAPSS development engines. Train on all their available flights.",
        "Only measured sensors and scenario settings go into the predictor. The file's",
        "health flags, fault labels, virtual measurements, and test RUL are excluded from",
        "features. The flight numbers build trajectories and provide age.", "",
        "| Subset | NASA split | Units | Flights | 1 Hz samples |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for item in details:
        report.append(f"| {item['dataset']} | {item['split']} | {item['engines']} | {item['flights']} | {item['samples']:,} |")
    report += [
        "", "The primary protocol fits the included NASA development engines and tests each",
        "file's NASA test engines.",
        "Cross-subset checks use only development engines of other files." if len(details) > 2 else "",
        "For a single-file run, leave-one-engine-out is a secondary check across all",
        "engines in that file. It uses a separate model per held-out engine, with NASA's",
        "development/test split reserved for the primary result.", "",
        "| Protocol | Test subset | Model | RMSE | MAE | MAE at RUL ≤30 | Severe late flights | Engines with severe late errors | Max near overestimate |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summary.itertuples(index=False):
        report.append(
            f"| {item.protocol} | {item.dataset} | {item.model} | {item.rmse:.2f} | "
            f"{item.mae:.2f} | {item.near_mae:.2f} | {item.severe_late}/{item.near_flights} | "
            f"{item.severe_late_engines}/{item.near_engines} | {item.max_near_overestimate:.2f} |"
        )
    report += [
        "", "Errors and lead times are in flights. Severe late means an estimate more than",
        "10 flights above truth when 30 or fewer remain. The CSV records signed near bias,",
        "early errors, and missed 30-flight warnings as separate metrics. Rows within an",
        "engine are correlated, so the engine counts matter more for reliability than the",
        "number of flights. Selected landmarks are also provided to show individual engines.",
        "This experiment checks point predictions. It does not estimate transferable interval",
        "coverage or real-flight failure risk from these simulated engine trajectories.", "",
        "Dataset release and documentation. [NASA repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) · [Dataset paper](https://www.mdpi.com/2306-5729/6/1/5)", "",
    ]
    mirrors = sorted({item["source"]["resume_mirror"] for item in details if "resume_mirror" in item["source"]})
    if mirrors:
        report.extend([
            "The interrupted NASA extraction was completed from a pinned HDF5 mirror.",
            "The completed file matched the mirror's published SHA-256.",
            "See provenance.json for the dataset revision and digest.", "",
        ])
    (output / "REPORT.md").write_text("\n".join(report), encoding="utf-8")


def run(root, output, datasets):
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    splits, schema, details = load_splits(root, datasets)
    settings, sensors = schema
    direct_frame = splits[datasets[0], "test"].loc[:, KEYS + list(settings) + list(sensors)]
    try:
        validate_histories(direct_frame, "N-CMAPSS source-derived input")
    except ValueError:
        if not set(INPUTS).difference(direct_frame):
            raise
    else:
        raise AssertionError("N-CMAPSS inputs unexpectedly matched the frozen schema")
    primary = "Pooled development" if len(datasets) > 1 else "NASA development split"
    experiments = [fit_and_evaluate(splits, schema, datasets, datasets, primary)]
    for dataset in datasets:
        targets = tuple(name for name in datasets if name != dataset)
        if targets:
            experiments.append(fit_and_evaluate(
                splits, schema, (dataset,), targets, f"{dataset} development only",
            ))
    if len(datasets) == 1:
        dataset = datasets[0]
        all_engines = pd.concat([splits[dataset, "dev"], splits[dataset, "test"]], ignore_index=True)
        for held_out in all_engines.engine_id.unique():
            mask = all_engines.engine_id.eq(held_out)
            fold = {(dataset, "dev"): all_engines[~mask], (dataset, "test"): all_engines[mask]}
            experiments.append(fit_and_evaluate(
                fold, schema, datasets, datasets, f"{dataset} leave one engine out",
            ))
    prediction = pd.concat(experiments, ignore_index=True)
    summary = summarize(prediction)
    landmarks = prediction[prediction[TARGET].isin([0, 5, 10, 15, 30, 50])]
    output.mkdir(parents=True)
    prediction.to_csv(output / "predictions.csv", index=False)
    summary.to_csv(output / "metrics.csv", index=False)
    landmarks.to_csv(output / "landmarks.csv", index=False)
    pd.concat(splits.values(), ignore_index=True).to_csv(output / "flight_summary.csv", index=False)
    (output / "provenance.json").write_text(json.dumps({"splits": details, "settings": settings,
                                                         "sensor_columns": sensors}, indent=2), encoding="utf-8")
    write_report(summary, details, settings, sensors, output)
    print(f"Wrote held-out validation results to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_OUTPUT / "source")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "results")
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.source, args.output, tuple(dict.fromkeys(args.dataset or DATASETS)))
