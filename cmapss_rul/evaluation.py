"""Score locked bundles and predict from observed sensor histories."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from .data import BANDS, KEYS, SUBSETS, TARGET, read_histories
from .training import FORMAT_VERSION, apply_choice, metrics, predict_components


def load_bundle(run, subset):
    folder = run / subset
    selection = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    bundle = joblib.load(folder / "model.joblib")
    if (
        bundle["version"] != FORMAT_VERSION or bundle["subset"] != subset
        or bundle["choice"] != selection["choice"]
        or bundle["comparisons"] != selection["comparisons"]
        or bundle["interval_radius"] != selection["interval_radius"]
    ):
        raise ValueError(f"{subset}: model and selection manifest do not match")
    return bundle, selection


def predict(bundle, frame):
    endpoints, components = predict_components(bundle, frame)
    point = apply_choice(components, bundle["choice"])
    radius = bundle["interval_radius"]
    prediction = endpoints[KEYS].assign(
        predicted_rul=point,
        lower_90=np.maximum(0, point - radius),
        upper_90=point + radius,
    )
    return prediction, {
        label: apply_choice(components, choice) for label, choice in bundle["comparisons"].items()
    }


def read_labels(path, expected):
    labels = pd.read_csv(path)
    if set(labels.columns) != {"engine_id", TARGET} or len(labels) != expected:
        raise ValueError(f"{path}: expected {expected} engine labels")
    if not np.array_equal(np.sort(labels.engine_id), np.arange(1, expected + 1)):
        raise ValueError(f"{path}: labels must have one entry per official engine ID")
    rul = pd.to_numeric(labels[TARGET], errors="raise")
    if not (np.isfinite(rul) & (rul >= 0) & (rul % 1 == 0)).all():
        raise ValueError(f"{path}: invalid RUL label")
    return labels.assign(rul_cycles=rul.astype("int64"))


def paired_rmse_delta(y, selected, boosted):
    rng = np.random.default_rng(34043)
    indices = rng.integers(len(y), size=(5000, len(y)))
    a = (selected - y) ** 2
    b = (boosted - y) ** 2
    difference = np.sqrt(a[indices].mean(axis=1)) - np.sqrt(b[indices].mean(axis=1))
    return np.quantile(difference, [0.025, 0.975])


def interval_metrics(group):
    if group.empty:
        return {"coverage": None, "mean_interval_width": None, "actual_below_lower": None}
    inside = group[TARGET].between(group.lower_90, group.upper_90)
    return {
        "coverage": float(inside.mean()),
        "mean_interval_width": float((group.upper_90 - group.lower_90).mean()),
        "actual_below_lower": float((group[TARGET] < group.lower_90).mean()),
    }


def evaluate(data, run):
    destination = run / "official"
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    # Require all selection manifests before opening any official test files.
    locked = {subset: load_bundle(run, subset) for subset in SUBSETS}
    for subset, (_, selection) in locked.items():
        training_file = data / f"train_{subset}.csv"
        if hashlib.sha256(training_file.read_bytes()).hexdigest() != selection["training_file_sha256"]:
            raise ValueError(f"{subset}: training file digest mismatch")
    points, metrics_rows, band_rows, decisions = [], [], [], []
    for subset, (_, count) in SUBSETS.items():
        bundle, manifest = locked[subset]
        frame = read_histories(data / f"test_{subset}.csv", expected=count)
        labels = read_labels(data / f"RUL_{subset}.csv", count)
        forecast, baselines = predict(bundle, frame)
        for name, values in baselines.items():
            forecast[name] = values
        forecast = forecast.merge(labels, on="engine_id", validate="one_to_one")
        if len(forecast) != count or forecast.engine_id.nunique() != count:
            raise ValueError(f"{subset}: incomplete prediction-label alignment")
        forecast.insert(0, "subset", subset)
        points.append(forecast)
        truth = forecast[TARGET].to_numpy()
        for column, name in [("predicted_rul", "selected"), *((key, key) for key in baselines)]:
            summary = metrics(truth, forecast[column].to_numpy())
            interval = interval_metrics(forecast) if name == "selected" else {}
            metrics_rows.append({"subset": subset, "model": name, **summary, **interval})
        for low, high in BANDS:
            group = forecast[forecast[TARGET].between(low, high if high is not None else np.inf)]
            band_rows.append({
                "subset": subset, "band": f"{low}–{high}" if high is not None else f"{low}+",
                **(metrics(group[TARGET], group.predicted_rul.to_numpy()) if len(group) else {"n": 0}),
                **interval_metrics(group),
            })
        lower, upper = paired_rmse_delta(truth, forecast.predicted_rul.to_numpy(), forecast.boosted.to_numpy())
        decisions.append({
            "subset": subset, "winner": manifest["winner"], "delta_lower": lower, "delta_upper": upper,
            "calibration_engines": len(manifest["calibration_engines"]),
            "radius": manifest["interval_radius"],
        })
    predictions = pd.concat(points, ignore_index=True)
    scores = pd.DataFrame(metrics_rows)
    bands = pd.DataFrame(band_rows)
    choices = pd.DataFrame(decisions)
    if len(predictions) != sum(count for _, count in SUBSETS.values()):
        raise AssertionError("Incorrect total official prediction count")
    report = format_report(scores, bands, choices)
    destination.mkdir()
    predictions.to_csv(destination / "predictions.csv", index=False)
    scores.to_csv(destination / "metrics.csv", index=False)
    bands.to_csv(destination / "metrics_by_rul.csv", index=False)
    choices.to_csv(destination / "selection_summary.csv", index=False)
    (destination / "BENCHMARK.md").write_text(report, encoding="utf-8")
    print(f"Scored {len(predictions)} official endpoints. See official/BENCHMARK.md in the run directory.")


def format_report(scores, bands, choices):
    lines = [
        "# Official NASA C-MAPSS benchmark", "",
        "One uncapped prediction per official engine at its last recorded cycle (707 engines).",
        "Models, preprocessing, blend weights, and interval radii were locked on training data.",
        "The NASA score is a sum within each subset. Lower error and score are better.", "",
        "| Subset | Locked model | RMSE | MAE | Boosted RMSE | Δ RMSE, paired 95% interval | NASA score | Late >10 when RUL ≤30, selected / boosted | 90% interval coverage | Mean interval width |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for info in choices.itertuples(index=False):
        result = scores[scores.subset.eq(info.subset)].set_index("model")
        model, reference = result.loc["selected"], result.loc["boosted"]
        diff = model.rmse - reference.rmse
        lines.append(
            f"| {info.subset} | {info.winner} | {model.rmse:.2f} | {model.mae:.2f} | "
            f"{reference.rmse:.2f} | {diff:+.2f} [{info.delta_lower:+.2f}, {info.delta_upper:+.2f}] | "
            f"{model.nasa_score:.1f} | {int(model.near_late_gt10)}/{int(model.near_n)} / "
            f"{int(reference.near_late_gt10)}/{int(reference.near_n)} | "
            f"{model.coverage:.1%} | {model.mean_interval_width:.1f} |"
        )
    lines += [
        "", "Paired intervals resample official test engines within each subset and condition on the fitted models.",
        "The boosted baseline is the best uncapped boosted configuration by grouped validation RMSE.",
        "A late error means the estimate gives the engine more life than it actually had.",
        "The severe late-error column uses overestimation by more than 10 cycles.", "",
        "## Accuracy and interval performance by true RUL", "",
        "| Subset | RUL band | Engines | MAE | RMSE | Coverage | Mean width | Actual below interval |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for band in bands.itertuples(index=False):
        numbers = (
            f"{band.mae:.2f} | {band.rmse:.2f} | {band.coverage:.1%} | "
            f"{band.mean_interval_width:.1f} | {band.actual_below_lower:.1%}"
        ) if band.n else "— | — | — | — | —"
        lines.append(f"| {band.subset} | {band.band} | {band.n} | {numbers} |")
    lines += [
        "", "Intervals use a symmetric split-conformal residual radius from one randomly",
        "truncated observation per separate calibration engine, with the lower endpoint",
        "floored at zero. Nominal 90% coverage assumes comparable endpoints. The official",
        "truncation process and specific RUL groups can exhibit different coverage.",
        "The table reports observed coverage for this benchmark.", "",
        "These results quantify accuracy within NASA's simulation and its fault scenarios.",
        "See the Kaggle comparison and methods in [README](../../README.md).", "",
    ]
    return "\n".join(lines)
