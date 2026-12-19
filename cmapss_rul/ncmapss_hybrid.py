"""Evaluate age-and-sensor hybrids on N-CMAPSS DS02."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET, fit_preprocessing
from .improvement import candidate_points, fit_estimators, parts_for, trend_examples
from .ncmapss import DEFAULT_OUTPUT, metrics

SOURCE = DEFAULT_OUTPUT / "results"
DEFAULT_RUN = DEFAULT_OUTPUT / "hybrid"
SENSOR_MODELS = ("residual_ridge", "residual_ridge_strong", "sensor_blend")
OFFSETS = (0, 3, 6, 9)
SENSOR_WEIGHTS = (0.25, 0.50, 0.75)


def conditional_age(cycles, lifetimes):
    remaining = np.asarray(lifetimes)[None, :] - np.asarray(cycles)[:, None]
    at_risk = remaining >= 0
    return np.divide(
        np.where(at_risk, remaining, 0).sum(axis=1),
        at_risk.sum(axis=1),
        out=np.zeros(len(cycles)), where=at_risk.any(axis=1),
    )


def conditions_model(train, settings, sensors):
    # The first ten observed flights define a reproducible reference, without health labels.
    reference = train[train.cycle.le(10)]
    model = make_pipeline(
        StandardScaler(), PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(), Ridge(alpha=20),
    )
    return model.fit(reference[settings], reference[sensors])


def conditioned_trends(frame, model, settings, sensors):
    normalized = frame[sensors].to_numpy() - model.predict(frame[settings])
    lookup = pd.Series(np.arange(len(frame)), index=frame.index)
    examples = []
    for _, group in frame.groupby("engine_id", sort=True):
        signal = normalized[lookup.loc[group.index].to_numpy()]
        for i in range(len(group)):
            history = signal[:i + 1]
            reference = history[:8].mean(axis=0)
            recent = history[-6:].mean(axis=0)
            trend = recent - history[-16:].mean(axis=0)
            examples.append(np.r_[recent, recent - reference, trend])
    return np.asarray(examples)


def estimate_components(train, observed, settings, sensors):
    if set(train.engine_id) & set(observed.engine_id) or TARGET in observed:
        raise ValueError("Observed engines must be held out and stripped of target columns")
    train = train.sort_values(KEYS, ignore_index=True)
    observed = observed.sort_values(KEYS, ignore_index=True)
    lifetimes = train.groupby("engine_id").cycle.max()
    age = conditional_age(observed.cycle, lifetimes.to_numpy())
    age_train = np.empty(len(train))
    for unit, rows in train.groupby("engine_id"):
        age_train[rows.index] = conditional_age(rows.cycle, lifetimes.drop(index=unit).to_numpy())

    normalizer = conditions_model(train, settings, sensors)
    x = conditioned_trends(train, normalizer, settings, sensors)
    x_eval = conditioned_trends(observed, normalizer, settings, sensors)
    residual = train[TARGET].to_numpy() - age_train
    result = observed[KEYS].assign(age_prior=age)
    for name, penalty in [("residual_ridge", 30), ("residual_ridge_strong", 150)]:
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=penalty))
        ridge.fit(x, residual)
        result[name] = np.maximum(0, age + np.clip(ridge.predict(x_eval), -18, 18))

    columns = {"settings_columns": settings, "sensor_columns": sensors}
    prep = fit_preprocessing(train, "N-CMAPSS", **columns, n_regimes=3)
    keys, train_trends = trend_examples(train, prep, "all", **columns)
    predicted_keys, eval_trends = trend_examples(observed, prep, "all", **columns)
    pd.testing.assert_frame_equal(predicted_keys[KEYS], result[KEYS])
    name = "trend_median_guard"
    estimators = fit_estimators(train_trends, keys[TARGET].to_numpy(), parts_for(name))
    result["sensor_blend"] = candidate_points(estimators, eval_trends, [name])[name]
    return result


def adjust(point, offset):
    """Apply a bounded downward correction, strongest below 30 predicted flights."""
    return np.maximum(0, point - offset * np.clip((55 - point) / 25, 0, 1))


def candidate_predictions(frame):
    age = frame.age_prior.to_numpy()
    series, specifications = {}, {}
    for offset in OFFSETS:
        name = f"age_offset_{offset}"
        series[name] = adjust(age, offset)
        specifications[name] = ("age", 0.0, offset)
    for model in SENSOR_MODELS:
        sensor = frame[model].to_numpy()
        for blend in SENSOR_WEIGHTS:
            for offset in OFFSETS:
                name = f"{model}_weight_{blend:g}_offset_{offset}"
                series[name] = adjust((1 - blend) * age + blend * sensor, offset)
                specifications[name] = (model, blend, offset)
    return series, specifications


def select(development):
    predictions, specs = candidate_predictions(development)
    scores = []
    for name, prediction in predictions.items():
        model, weight, offset = specs[name]
        frame = development.assign(point=prediction)
        scores.append({"candidate": name, "sensor_model": model, "sensor_weight": weight,
                       "offset": offset, **metrics(frame, "point")})
    table = pd.DataFrame(scores).set_index("candidate")
    baseline = table.loc["age_offset_0"]
    # Limit the cost of conservative predictions and keep the comparison paired by engine.
    eligible = (
        table.rmse.le(baseline.rmse + 0.5)
        & table.near_mae.le(baseline.near_mae + 0.5)
        & table.severe_early.le(baseline.severe_early + 5)
        & table.severe_late.le(baseline.severe_late)
    )
    table["eligible"] = eligible

    def best(mask):
        survivors = table[mask & eligible]
        if survivors.empty:
            survivors = table[mask].sort_values(["rmse", "severe_late"]).head(1)
        return survivors.sort_values(["severe_late", "rmse", "severe_early", "offset"]).index[0]

    age = best(table.sensor_weight.eq(0))
    hybrid = best(table.sensor_weight.gt(0))
    table["selected"] = table.index.isin([age, hybrid])
    return age, hybrid, table.reset_index()


def predictors_only(frame, settings, sensors):
    return frame.loc[:, KEYS + settings + sensors]


def write_report(destination, selection, test_scores, dev_scores, per_engine, specs):
    official = test_scores.set_index("model")
    raw = official.loc["Age-only baseline"]
    hybrid = official.loc["Selected age + sensor hybrid"]
    lines = [
        "# N-CMAPSS DS02 age and sensor model comparison", "",
        f"The selected hybrid had {hybrid.rmse:.2f} flights RMSE versus {raw.rmse:.2f} for the age-only",
        f"baseline. It made {int(hybrid.severe_late)}/{int(hybrid.near_flights)} severe near-failure overestimates",
        f"versus {int(raw.severe_late)}/{int(raw.near_flights)} for the baseline.", "",
        "The NASA split trains on six engines and scores 202 flights on three separate",
        "engines. The prior official-test results were available before this study, so this",
        "is a retrospective benchmark comparison. Candidate fitting and selection used the",
        "six development engines only. Each selection-fold engine was held out whole.", "",
        "| Model | Test RMSE | MAE | MAE at RUL ≤30 | Bias at RUL ≤30 | Severe late | Severe early | Missed 30-flight warnings | Early 30-flight warnings |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in test_scores.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.rmse:.2f} | {row.mae:.2f} | {row.near_mae:.2f} | {row.near_bias:+.2f} | "
            f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} | "
            f"{row.missed_30_flight_warning} | {row.early_30_flight_warning} |"
        )
    lines.extend([
        "", "A severe late estimate exceeds the true RUL by more than 10 flights at true RUL",
        "30 flights or less. A severe early estimate is more than 10 flights below truth in",
        "the same band. Warning counts use a 30-flight point-estimate threshold. Errors",
        "are measured in flights and measurements within an engine are correlated.", "",
        "## Models and selection", "",
        "- The analytical baseline applies the conditional expectation of remaining life to",
        "  the empirical distribution of development-engine lifetimes. At age c, average",
        "  (lifetime minus c) across development engines that survived to c.",
        "- The two ridge residual models statistically adjust the sensors for altitude,",
        "  Mach, throttle angle, and inlet temperature using a quadratic regression fitted",
        "  on the first ten flights of development engines. Ridge then predicts the",
        "  age-model residual from current sensor levels and changes over observed history.",
        "- The alternative statistical model blends the age baseline with the previously",
        "  tested guarded median gradient-boosting design.",
        "- Candidate blends use sensor weights of 25%, 50%, or 75%. The optional conservative",
        "  correction ramps in below 55 predicted flights and reaches its specified maximum",
        "  at 30. The same correction is tested without sensors as a control.",
        "- Development screening allows at most 0.5 flights of RMSE and near-MAE increase,",
        "  at most five additional severe early estimates, and no increase in severe late",
        "  estimates. It prioritizes fewer severe late estimates and then lower RMSE.",
        "  If no hybrid passes, the lowest-RMSE hybrid is reported as an exploratory challenger.", "",
        "These are empirical and statistical models. The experiment did not fit a turbine",
        "degradation physics model.", "",
    ])
    for name in selection:
        sensor, sensor_weight, offset = specs[name]
        score = dev_scores[dev_scores.candidate.eq(name)].iloc[0]
        lines.append(
            f"- {name} uses {sensor} at weight {sensor_weight:.0%} with a maximum offset of {offset} flights. "
            f"Its development RMSE was {score.rmse:.2f}, with {score.severe_late}/{score.near_flights} severe late estimates."
        )
    lines.extend(["", "### Paired engine results", "",
                  "| Engine | Near-failure flights | Baseline severe late | Hybrid severe late | Hybrid max near overestimate |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for row in per_engine.itertuples(index=False):
        lines.append(
            f"| {row.engine} | {row.near_flights} | {row.age_severe_late} | "
            f"{row.hybrid_severe_late} | {row.hybrid_max_near_overestimate:+.2f} |"
        )
    lines += ["", "Per-candidate development metrics and all test predictions are saved alongside this report.",
              "", "[NASA N-CMAPSS dataset paper](https://www.mdpi.com/2306-5729/6/1/5)", ""]
    (destination / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(destination):
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    provenance = json.loads((SOURCE / "provenance.json").read_text(encoding="utf-8"))
    settings = provenance["settings"]
    sensors = provenance["sensor_columns"]
    source = pd.read_csv(SOURCE / "flight_summary.csv")
    development = source[source.dataset.eq("DS02") & source.split.eq("dev")]
    if development.engine_id.nunique() != 6:
        raise ValueError("Unexpected NASA DS02 development split")
    parts = []
    for unit, fold in development.groupby("engine_id"):
        train = development[~development.engine_id.eq(unit)]
        predictors = predictors_only(fold, settings, sensors)
        point = estimate_components(train, predictors, settings, sensors)
        parts.append(point.merge(fold[KEYS + [TARGET]], on=KEYS, validate="one_to_one"))
        print(f"Development holdout engine {unit} complete", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    assert set(oof.engine_id) == set(development.engine_id) and len(oof) == len(development)
    age_selection, hybrid_selection, dev_scores = select(oof)
    _, specs = candidate_predictions(oof)
    print(f"Locked {age_selection} and {hybrid_selection}", flush=True)

    test = source[source.dataset.eq("DS02") & source.split.eq("test")]
    if test.engine_id.nunique() != 3 or len(test) != 202:
        raise ValueError("Unexpected NASA DS02 test split")
    components = estimate_components(development, predictors_only(test, settings, sensors), settings, sensors)
    predictions, _ = candidate_predictions(components)
    scored = components.merge(test[KEYS + [TARGET, "original_unit"]], on=KEYS, validate="one_to_one")
    scored["age_baseline"] = predictions["age_offset_0"]
    scored["age_conservative"] = predictions[age_selection]
    scored["previous_guarded"] = components.sensor_blend.to_numpy()
    scored["hybrid"] = predictions[hybrid_selection]
    benchmark = pd.read_csv(SOURCE / "predictions.csv")
    reference = benchmark[benchmark.protocol.eq("NASA development split")][KEYS + ["age_prior", "guarded_median"]]
    paired = scored.merge(reference, on=KEYS, validate="one_to_one", suffixes=("", "_reference"))
    assert len(paired) == len(scored) == len(reference)
    np.testing.assert_allclose(paired.age_baseline, paired.age_prior_reference, atol=1e-7, rtol=0)
    np.testing.assert_allclose(paired.previous_guarded, paired.guarded_median, atol=1e-6, rtol=0)
    choices = {
        "age_baseline": "Age-only baseline", "age_conservative": "Development-selected age control",
        "previous_guarded": "Previous guarded sensor model", "hybrid": "Selected age + sensor hybrid",
    }
    scores = pd.DataFrame([{"model": label, **metrics(scored, key)} for key, label in choices.items()])
    per_engine = []
    for unit, group in scored.groupby("original_unit"):
        baseline, hybrid = metrics(group, "age_baseline"), metrics(group, "hybrid")
        per_engine.append({
            "engine": unit, "near_flights": baseline["near_flights"],
            "age_severe_late": baseline["severe_late"], "hybrid_severe_late": hybrid["severe_late"],
            "hybrid_max_near_overestimate": hybrid["max_near_overestimate"],
        })
    per_engine = pd.DataFrame(per_engine)
    destination.mkdir(parents=True)
    dev_scores.to_csv(destination / "development_metrics.csv", index=False)
    oof.to_csv(destination / "development_predictions.csv", index=False)
    scored.to_csv(destination / "predictions.csv", index=False)
    scores.to_csv(destination / "metrics.csv", index=False)
    per_engine.to_csv(destination / "near_failure_by_engine.csv", index=False)
    (destination / "selection.json").write_text(json.dumps({
        "development_engines": sorted(development.original_unit.unique().tolist()),
        "age_control": age_selection, "hybrid": hybrid_selection,
        "specifications": {name: specs[name] for name in (age_selection, hybrid_selection)},
    }, indent=2), encoding="utf-8")
    write_report(destination, (age_selection, hybrid_selection), scores, dev_scores, per_engine, specs)
    print(f"Wrote predictions and comparison for {len(scored)} held-out flights.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output)
