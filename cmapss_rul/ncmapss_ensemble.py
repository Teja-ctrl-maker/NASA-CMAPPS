"""Nested DS02 comparison of residual ML ensembles and frozen DS03 evaluation."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET
from .ncmapss_earlier import PREVIOUS, bootstrap_by_engine, early_components, predict
from .ncmapss_fullrate import OUTPUT as FULL_RATE, BUNDLE, digest, estimates
from .ncmapss_hybrid import SOURCE
from .ncmapss_physics import RAW, calibrate_damage, fit_inverse, load_flights
from .ncmapss_tune import BOUNDED_OUTPUT, Rule, forecast, measures, align

OUTPUT = FULL_RATE.with_name("ds02_ensemble_ds03")
FEATURES = [
    "cycle", "damage", "short_rate", "damage_growth", "reference", "bounded",
    "exposure", "sample_time", "duration_kernel_narrow", "duration_kernel_wide",
    "linear", "exponential", "profile", "fast_exponential", "profile_nowcast",
]
METHODS = {
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=75)),
    "ridge_strong": lambda: make_pipeline(StandardScaler(), Ridge(alpha=300)),
    "extra_trees": lambda: ExtraTreesRegressor(
        n_estimators=128, max_depth=4, min_samples_leaf=12, max_features=0.75, random_state=32,
    ),
    "boosting": lambda: HistGradientBoostingRegressor(
        max_iter=80, max_leaf_nodes=5, learning_rate=0.06, min_samples_leaf=18,
        l2_regularization=12, early_stopping=False, random_state=32,
    ),
}


def features(frame, lock):
    x = early_components(frame.drop(columns=TARGET, errors="ignore"))
    x["reference"] = predict(x, lock["earlier_spec"])
    x["bounded"] = forecast(x, Rule(**lock["rule"]))
    return x


def nested_components(keys, x, latent, flights, lock):
    """Each inner forecast excludes its own engine and the outer held-out engine."""
    units = keys.engine_id.unique()
    for excluded in combinations(units, 2):
        train = ~keys.engine_id.isin(excluded).to_numpy()
        held = ~train
        development = keys.loc[train].reset_index(drop=True)
        observed = keys.loc[held, KEYS].reset_index(drop=True)
        bundle = {
            "inverse": fit_inverse(x[train], latent[train]),
            "damage": calibrate_damage(development, latent[train]),
            "exposure": development[KEYS].merge(flights, on=KEYS, validate="one_to_one"),
        }
        holdout_durations = observed.merge(flights, on=KEYS, validate="one_to_one")
        pair = estimates(bundle, observed, x[held], holdout_durations)
        pair = align(features(pair, lock), keys.loc[held])
        yield excluded, pair


def train(frame):
    error = frame[TARGET] - frame.bounded
    sizes = frame.groupby("engine_id").cycle.transform("size")
    weights = sizes.mean() / sizes
    models = {}
    for name, constructor in METHODS.items():
        model = constructor()
        if name.startswith("ridge"):
            model.fit(frame[FEATURES], error, ridge__sample_weight=weights)
        else:
            model.fit(frame[FEATURES], error, sample_weight=weights)
        models[name] = model
    return models


def corrections(models, frame):
    points = {name: model.predict(frame[FEATURES]) for name, model in models.items()}
    points["tree_mean"] = 0.5 * (points["extra_trees"] + points["boosting"])
    points["ridge_tree_mean"] = 0.5 * (points["ridge_strong"] + points["tree_mean"])
    points["median_ensemble"] = np.median(np.stack(list(points.values())[:4]), axis=0)
    return points


def apply(frame, correction, weight, policy):
    base = frame.bounded.to_numpy()
    delta = weight * np.clip(correction, -12, 12)
    if policy == "uplift_only":
        delta = np.maximum(0, delta)
    elif policy == "downward_only":
        delta = np.minimum(0, delta)
    return np.clip(base + delta, 0, np.maximum(base, 10))


def evaluate_grid(frame):
    base = measures(frame, "bounded")
    rows = [{"model": "bounded", "weight": 0.0, "policy": "both", "eligible": True, **base}]
    for method in [*METHODS, "tree_mean", "ridge_tree_mean", "median_ensemble"]:
        for weight in (0.25, 0.5, 0.75, 1.0):
            for policy in ("both", "uplift_only", "downward_only"):
                point = apply(frame, frame[method].to_numpy(), weight, policy)
                stats = measures(frame.assign(point=point), "point")
                allowed = (
                    stats["severe_early"] <= base["severe_early"]
                    and stats["severe_late"] <= base["severe_late"]
                    and stats["near_mae"] <= base["near_mae"]
                    and stats["early_30_flight_warning"] <= base["early_30_flight_warning"] + 2
                )
                rows.append({"model": method, "weight": weight, "policy": policy,
                             "eligible": allowed, **stats})
    return pd.DataFrame(rows).sort_values(["r2", "severe_late", "severe_early"],
                                         ascending=[False, True, True], kind="stable")


def fit_select(output):
    bounded = BOUNDED_OUTPUT / "selection.json"
    lock = json.loads(bounded.read_text(encoding="utf-8"))
    keys, x, latent = load_flights(RAW, "dev", labels=True)
    flights = pd.read_csv(SOURCE / "flight_summary.csv")
    keys = align(keys, flights[flights.split.eq("dev")])
    flights = flights.loc[flights.split.eq("dev"), KEYS + ["samples"]]
    if len(keys) != 446 or keys.engine_id.nunique() != 6:
        raise ValueError("Expected exactly the original DS02 development split")
    singles = features(pd.read_csv(PREVIOUS / "development_predictions.csv"), lock)
    singles = align(singles, keys)
    pairs = dict(nested_components(keys, x, latent, flights, lock))
    values = []
    for unit, outer in singles.groupby("engine_id"):
        inner = pd.concat([pair.loc[pair.engine_id.ne(unit)] for excluded, pair in pairs.items()
                           if unit in excluded], ignore_index=True)
        if set(inner.engine_id) != set(singles.engine_id) - {unit} or inner.duplicated(KEYS).any():
            raise ValueError("Nested fold membership does not match held-out engines")
        values.append(outer.assign(**corrections(train(inner), outer)))
    oof = pd.concat(values, ignore_index=True)
    scores = evaluate_grid(oof)
    winning = scores[scores.eligible].iloc[0]
    selection = {key: winning[key] for key in ("model", "weight", "policy")}
    bundle = {"selection": selection, "lock": lock, "models": train(singles)}
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump(bundle, output / "model.joblib", compress=3)
    (output / "selection.json").write_text(json.dumps({
        **selection, "ds02_units": sorted(map(int, keys.engine_id.unique())),
        "bounded_rule_sha256": digest(bounded), "bundle_sha256": digest(output / "model.joblib"),
    }, indent=2), encoding="utf-8")
    scores.to_csv(output / "ds02_candidates.csv", index=False)
    oof.to_csv(output / "ds02_oof.csv", index=False)
    print("Locked on DS02:", selection, "R2", winning.r2, flush=True)


def score_transfer(output):
    locked = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if digest(output / "model.joblib") != locked["bundle_sha256"]:
        raise ValueError("Ensemble bundle changed after DS02 selection")
    bundle = joblib.load(output / "model.joblib")
    data = pd.read_csv(FULL_RATE / "predictions.csv")
    scored = features(data, bundle["lock"])
    reference = pd.read_csv(BOUNDED_OUTPUT / "predictions.csv")
    reference = reference[KEYS+["tuned"]].rename(columns={"tuned": "saved_bounded"})
    scored = scored.merge(reference, on=KEYS, validate="one_to_one")
    np.testing.assert_allclose(scored.bounded, scored.saved_bounded, rtol=0, atol=1e-8)
    selected = bundle["selection"]
    method = selected["model"]
    scored["selected"] = scored.bounded if method == "bounded" else apply(
        scored, corrections(bundle["models"], scored)[method], selected["weight"], selected["policy"],
    )
    assert scored.selected.between(0, np.maximum(10, scored.bounded)).all()
    scored = align(scored, data)
    assert len(scored) == 1101 and scored.engine_id.nunique() == 15
    late = (scored.selected-scored[TARGET]).gt(10) & scored[TARGET].le(30)
    assert scored.loc[late, "selected"].le(scored.loc[late, "bounded"]+1e-10).all()
    results = pd.DataFrame([
        {"cohort": cohort, "model": model, **measures(group, model)}
        for cohort, group in [("all", scored), *scored.groupby("nasa_split")]
        for model in ("bounded", "selected")
    ])
    bounds = bootstrap_by_engine(scored.assign(incumbent=scored.bounded, earlier=scored.selected))
    scored.to_csv(output / "ds03_predictions.csv", index=False)
    results.to_csv(output / "ds03_metrics.csv", index=False)
    lines = ["# DS02 ensemble selection and full-rate DS03 transfer", "",
             f"Selected configuration: {selected}.", "",
             "Compared 84 configurations of regularized ridge, extremely randomized trees,",
             "histogram gradient boosting, and three ensembles, plus the bounded incumbent.",
             "Used nested leave-one-engine-out DS02 development forecasts. Inner features",
             "exclude both the inner validation engine and the outer validation engine.",
             "Ranked eligible configurations by R². Eligibility required no deterioration in",
             "near-failure MAE or severe errors and at most two extra premature warnings.",
             "The locked bundle and selected configuration were written before DS03 scoring.",
             "DS03 is a previously examined retrospective benchmark.", "",
             "| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in results.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.model} | {row.r2:.5f} | {row.rmse:.3f} | {row.near_mae:.3f} | "
                     f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} |")
    lines += ["", f"Paired engine-bootstrap RMSE change, 95% interval: [{bounds[0]:+.3f}, {bounds[1]:+.3f}] flights.",
              "A forecast may rise only to 10 flights. Any forecast above 10 can only fall.",
              "A severe late error exceeds true RUL by more than 10 flights when true RUL is at most 30.", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(results[["cohort", "model", "r2", "rmse", "near_mae", "severe_late", "severe_early"]].to_string(index=False))
    print("RMSE interval", bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        (fit_select if args.stage == "fit" else score_transfer)(args.output)
