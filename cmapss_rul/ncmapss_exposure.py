"""DS02 follow-up using recorded flight exposure and causal sensor corrections."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEYS, TARGET
from .ncmapss import metrics
from .ncmapss_hybrid import DEFAULT_RUN, SOURCE, adjust

OUTPUT = DEFAULT_RUN.with_name("exposure_hybrid")


def exposure_estimators(train, observed):
    """Use recorded seconds as a proxy for completed-flight exposure."""
    histories = [unit.sort_values("cycle").samples.to_numpy() for _, unit in train.groupby("engine_id")]
    lifetime_flights = np.array([len(unit) for unit in histories])
    lifetime_seconds = np.array([unit.sum() for unit in histories])
    typical_duration = np.mean([unit.mean() for unit in histories])
    rows = []
    for engine, group in observed.groupby("engine_id", sort=True):
        group = group.sort_values("cycle")
        samples = group.samples.to_numpy()
        for index, duration in enumerate(np.cumsum(samples)):
            cycle = index + 1
            at_risk_time = lifetime_seconds >= duration
            after_time = np.mean(lifetime_seconds[at_risk_time] - duration) if at_risk_time.any() else 0.0
            rate = (duration + 5 * typical_duration) / (cycle + 5)
            seen = min(cycle, 10)
            own_length = samples[:seen].mean()
            train_length = np.array([unit[:seen].mean() for unit in histories])
            distance = np.log(own_length / train_length)
            at_risk_flights = lifetime_flights >= cycle
            estimates = []
            for bandwidth in (0.08, 0.16):
                weights = np.exp(-0.5 * (distance / bandwidth)**2) * at_risk_flights
                # A small pooled weight protects estimates when a flight profile is unusual.
                weights += 0.10 * at_risk_flights
                point = weights @ (lifetime_flights - cycle) / weights.sum() if weights.sum() else 0.0
                estimates.append(point)
            rows.append((engine, cycle, after_time / rate, *estimates))
    return pd.DataFrame(rows, columns=KEYS + ["sample_time", "duration_kernel_narrow", "duration_kernel_wide"])


def candidates(frame):
    results = {}
    age = frame.age_prior.to_numpy()
    for offset in (0, 3, 6, 9):
        results["age", "", 0, offset] = adjust(age, offset)
    for name in ("sample_time", "duration_kernel_narrow", "duration_kernel_wide"):
        base = frame[name].to_numpy()
        for offset in (0, 3, 6):
            results[name, "", 0, offset] = adjust(base, offset)
        for sensor_name in ("residual_ridge", "sensor_blend"):
            sensor = frame[sensor_name].to_numpy()
            for weight in (0.25, 0.50):
                for offset in (0, 3):
                    blend = (1 - weight) * base + weight * np.minimum(base, sensor)
                    results[name, sensor_name, weight, offset] = adjust(blend, offset)
    return results


def select(frame):
    grid = candidates(frame)
    rows = [
        {"id": ident, "exposure": spec[0], "sensor": spec[1], "weight": spec[2], "offset": spec[3],
         **metrics(frame.assign(point=point), "point")}
        for ident, (spec, point) in enumerate(grid.items())
    ]
    benchmark = rows[0]
    table = pd.DataFrame(rows).set_index("id")
    table["eligible"] = (
        table.rmse.le(benchmark["rmse"] + 0.5)
        & table.near_mae.le(benchmark["near_mae"] + 0.5)
        & table.severe_late.le(benchmark["severe_late"])
        & table.severe_early.le(benchmark["severe_early"] + 5)
    )
    selections = {}
    for family, mask in [
        ("Exposure only", table.exposure.ne("age") & table.sensor.eq("")),
        ("Exposure + sensors", table.sensor.ne("")),
    ]:
        pool = table[mask & table.eligible]
        if len(pool):
            ident = pool.sort_values(["severe_late", "rmse"]).index[0]
        else:
            ident = table[mask].sort_values("rmse").index[0]
        selections[family] = list(grid)[ident]
    table["selected"] = [
        next((label for label, spec in selections.items() if spec == item), "")
        for item in grid
    ]
    return selections, table


def evaluate(destination, hybrid_run=DEFAULT_RUN):
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    flights = pd.read_csv(SOURCE / "flight_summary.csv")
    dev = flights[flights.split.eq("dev")]
    oof = pd.read_csv(hybrid_run / "development_predictions.csv")
    fold_parts = []
    for unit, observed in dev.groupby("engine_id"):
        fold_parts.append(exposure_estimators(
            dev[dev.engine_id.ne(unit)], observed[KEYS + ["samples"]],
        ))
    dev_features = oof.merge(pd.concat(fold_parts), on=KEYS, validate="one_to_one")
    assert len(dev_features) == len(oof) == len(dev)
    selections, dev_scores = select(dev_features)
    print(f"Locked development selections: {selections}", flush=True)

    test = flights[flights.split.eq("test")]
    base = pd.read_csv(hybrid_run / "predictions.csv")
    test_features = exposure_estimators(dev, test[KEYS + ["samples"]])
    test = base.merge(test_features, on=KEYS, validate="one_to_one")
    assert len(test) == len(base) == 202
    grid = candidates(test)
    methods = {
        "Age baseline": test.age_baseline.to_numpy(),
        "Age-only matched 3-flight correction": grid["age", "", 0, 3],
        "Age + sensor hybrid from first experiment": test.hybrid.to_numpy(),
        **{model: grid[spec] for model, spec in selections.items()},
    }
    measures = []
    for index, (model, point) in enumerate(methods.items()):
        name = f"prediction_{index}"
        test[name] = point
        measures.append({"model": model, "column": name, **metrics(test, name)})
    results = pd.DataFrame(measures)
    destination.mkdir(parents=True)
    dev_scores.to_csv(destination / "development_metrics.csv")
    test.to_csv(destination / "predictions.csv", index=False)
    results.to_csv(destination / "metrics.csv", index=False)
    (destination/"selection.json").write_text(json.dumps(selections, indent=2), encoding="utf-8")
    lines = [
        "# DS02 follow-up using recorded flight exposure", "",
        "The earlier DS02 test results were available before the follow-up. Models and",
        "thresholds for this comparison were selected on six development engines using",
        "leave-one-engine-out predictions. NASA's three test engines were then scored as",
        "a fixed, retrospective comparison.", "",
        "One analytical estimator uses recorded seconds as operating exposure. At the",
        "current accumulated exposure, it averages the residual exposure among surviving",
        "development engines and converts it to future flights using observed duration",
        "with five pseudo-flights of shrinkage toward the training average duration.",
        "The other estimator weights the conditional flight-age baseline by similarity",
        "in the first ten or fewer observed flight durations. Both use only the supplied",
        "recorded seconds, which measure coverage in the simulation data.", "",
        "The sensor variant can only lower the exposure estimate, using either the ridge",
        "residual model or the previous guarded sensor model. We also compare an age-only",
        "variant using the first hybrid's same 3-flight correction to isolate that effect.", "",
        "| Model | RMSE | MAE | Near MAE | Severe late | Severe early | Missed 30-flight warnings | Early 30-flight warnings |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.rmse:.2f} | {row.mae:.2f} | {row.near_mae:.2f} | "
            f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} | "
            f"{row.missed_30_flight_warning} | {row.early_30_flight_warning} |"
        )
    lines += ["", "Severe late means >10 flights optimistic when true RUL is at most 30 flights.",
              "The 202 flights are repeated observations on three simulated engines.", "",
              "See selection.json for the frozen configurations and development_metrics.csv for the grouped comparison.", ""]
    (destination/"REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(results[["model", "rmse", "mae", "near_mae", "severe_late", "severe_late_engines",
                   "severe_early", "early_30_flight_warning"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--hybrid-run", type=Path, default=DEFAULT_RUN)
    arguments = parser.parse_args()
    evaluate(arguments.output, arguments.hybrid_run)
