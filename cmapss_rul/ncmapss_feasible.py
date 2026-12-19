"""Compare bounded-error regression strategies using DS02 nested engine folds."""
import argparse
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET
from .ncmapss_earlier import PREVIOUS, bootstrap_by_engine
from .ncmapss_ensemble import features, nested_components
from .ncmapss_fullrate import OUTPUT as FULL_RATE, digest
from .ncmapss_hybrid import SOURCE
from .ncmapss_physics import RAW, load_flights
from .ncmapss_tune import BOUNDED_OUTPUT, align, measures

OUTPUT = FULL_RATE.with_name("ds02_feasible_ds03")

SIGNALS = ["bounded", "cycle", "damage", "short_rate", "damage_growth",
           "exposure_gap", "profile_gap", "fast_gap", "duration_gap", "headroom"]
FAMILIES = ("huber", "ridge", "boosting")


def augment(frame):
    return frame.assign(
        exposure_gap=frame.exposure - frame.bounded,
        profile_gap=frame.profile - frame.bounded,
        fast_gap=frame.fast_exponential.clip(upper=100) - frame.bounded,
        duration_gap=frame.duration_kernel_narrow - frame.duration_kernel_wide,
        headroom=(10 - frame.bounded).clip(lower=0),
    )


def fit_models(frame):
    x = augment(frame)[SIGNALS]
    weights = 1 / frame.groupby("engine_id").cycle.transform("size")
    weights /= weights.mean()
    base = frame.bounded
    actual = frame[TARGET] - base
    feasible = np.minimum(actual, (10 - base).clip(lower=0))
    models = {}
    for mix in (0.0, 0.5, 1.0):
        residual = ((1-mix) * actual + mix * feasible).clip(-15, 15)
        for family in FAMILIES:
            if family == "ridge":
                model = make_pipeline(StandardScaler(), Ridge(alpha=120))
                model.fit(x, residual, ridge__sample_weight=weights)
            else:
                model = HistGradientBoostingRegressor(
                    loss="absolute_error" if family == "huber" else "squared_error",
                    max_iter=65, max_leaf_nodes=5, min_samples_leaf=22,
                    l2_regularization=15, early_stopping=False, random_state=17,
                ).fit(x, residual, sample_weight=weights)
            models[f"{family}_{mix:g}"] = model
    return models


def components(models, frame):
    x = augment(frame)[SIGNALS]
    points = {name: model.predict(x) for name, model in models.items()}
    for mix in (0.0, 0.5, 1.0):
        points[f"blend_{mix:g}"] = np.mean([points[f"{family}_{mix:g}"] for family in FAMILIES], axis=0)
    return points


def candidates(frame):
    yield ("bounded", 0, "both"), frame.bounded
    for method, weight, direction in product(
        [f"{family}_{mix:g}" for family in (*FAMILIES, "blend") for mix in (0., 0.5, 1.)],
        (0.25, 0.5, 0.75, 1.0), ("both", "low_only", "high_only"),
    ):
        yield (method, weight, direction), guarded(frame, method, weight, direction)


def guarded(frame, method, weight, direction):
    if method == "bounded":
        return frame.bounded.copy()
    point = frame.bounded.to_numpy()
    delta = weight * frame[method].to_numpy()
    if direction == "low_only":
        delta = np.where(point < 10, delta, 0)
    elif direction == "high_only":
        delta = np.where(point >= 10, delta, 0)
    return np.clip(point + delta, 0, np.maximum(10, point))


def fit(output):
    lock = json.loads((BOUNDED_OUTPUT / "selection.json").read_text(encoding="utf-8"))
    keys, x, latent = load_flights(RAW, "dev", labels=True)
    durations = pd.read_csv(SOURCE / "flight_summary.csv").query("split == 'dev'")
    keys = align(keys, durations)
    if len(keys) != 446 or keys.engine_id.nunique() != 6:
        raise ValueError("Unexpected DS02 development membership")
    oof = align(features(pd.read_csv(PREVIOUS / "development_predictions.csv"), lock), keys)
    parts = []
    pairs = dict(nested_components(keys, x, latent, durations[KEYS + ["samples"]], lock))
    for unit, outer in oof.groupby("engine_id"):
        inner = pd.concat([pair[pair.engine_id.ne(unit)] for excluded, pair in pairs.items()
                           if unit in excluded], ignore_index=True)
        if set(inner.engine_id) != set(oof.engine_id) - {unit} or inner.duplicated(KEYS).any():
            raise ValueError("Nested engine fold membership mismatch")
        parts.append(outer.assign(**components(fit_models(inner), outer)))
    oof_predictions = pd.concat(parts, ignore_index=True)
    baseline = measures(oof_predictions, "bounded")
    rows = []
    for (method, weight, direction), point in candidates(oof_predictions):
        stats = measures(oof_predictions.assign(point=point), "point")
        allowed = (stats["severe_late"] <= baseline["severe_late"]
                   and stats["severe_early"] <= baseline["severe_early"]
                   and stats["near_mae"] <= baseline["near_mae"]
                   and stats["early_30_flight_warning"] <= baseline["early_30_flight_warning"] + 2)
        rows.append({"method": method, "weight": weight, "direction": direction,
                     "eligible": allowed, **stats})
    scores = pd.DataFrame(rows).sort_values(["r2", "near_mae"], ascending=[False, True], kind="stable")
    winner = scores[scores.eligible].iloc[0]
    selection = {"method": winner.method, "weight": float(winner.weight), "direction": winner.direction}
    output.mkdir(parents=True, exist_ok=False)
    joblib.dump({"lock": lock, "models": fit_models(oof)}, output / "model.joblib", compress=3)
    (output / "selection.json").write_text(json.dumps({
        **selection, "sha256": digest(output / "model.joblib"),
        "training_engines": sorted(map(int, keys.engine_id.unique())),
    }, indent=2), encoding="utf-8")
    scores.to_csv(output / "ds02_candidates.csv", index=False)
    print("Locked on DS02", selection, "R2", winner.r2, flush=True)


def score(output):
    if (output / "ds03_predictions.csv").exists():
        raise FileExistsError("Scoring already complete")
    lock = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if digest(output / "model.joblib") != lock["sha256"]:
        raise ValueError("Model hash changed after DS02 selection")
    bundle = joblib.load(output / "model.joblib")
    source = pd.read_csv(FULL_RATE / "predictions.csv")
    observed = features(source, bundle["lock"])
    observed = observed.assign(**components(bundle["models"], observed))
    observed["selected"] = guarded(observed, lock["method"], lock["weight"], lock["direction"])
    expected = pd.read_csv(BOUNDED_OUTPUT / "predictions.csv")[KEYS + ["tuned"]]
    observed = observed.merge(expected, on=KEYS, validate="one_to_one")
    np.testing.assert_allclose(observed.bounded, observed.tuned, rtol=0, atol=1e-8)
    if not observed.selected.between(0, np.maximum(10, observed.bounded)).all():
        raise ValueError("Inference breached severe-overestimation bound")
    result = align(observed, source)
    if len(result) != 1101 or result.engine_id.nunique() != 15 or result.query("nasa_split == 'test'").engine_id.nunique() != 6:
        raise ValueError("Unexpected transfer cohort")
    rows = [{"cohort": label, "model": model, **measures(frame, model)}
            for label, frame in [("all", result), *result.groupby("nasa_split")]
            for model in ("bounded", "selected")]
    metrics = pd.DataFrame(rows)
    result.to_csv(output / "ds03_predictions.csv", index=False)
    metrics.to_csv(output / "ds03_metrics.csv", index=False)
    lines = ["# Bounded residual learning on DS02 and transfer to full-rate DS03", "",
             f"Selected on DS02: {lock['method']} (weight {lock['weight']}, {lock['direction']}).",
             "Compared ridge, absolute-error boosting, squared-error boosting and their blend.",
             "The 144 alternatives varied targets, weights, and where corrections applied.",
             "Candidate selection used six DS02 development engines with nested engine holdouts.",
             "Neither DS03 partition entered fitting or candidate selection. This comparison",
             "reuses previously examined DS03 engines.", "",
             "| Cohort | Model | R² | RMSE | Near-failure MAE | Severe late | Severe early |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in metrics.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.model} | {row.r2:.5f} | {row.rmse:.3f} | {row.near_mae:.3f} | "
                     f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} |")
    lines.extend(["", "Severe late means >10 flights optimistic at true RUL ≤30. The correction",
                  "cannot increase forecasts above 10 flights, so it cannot add or enlarge those errors.", ""])
    for label, group in [("all DS03", result), ("NASA test only", result.query("nasa_split == 'test'"))]:
        lo, hi = bootstrap_by_engine(group.assign(incumbent=group.bounded, earlier=group.selected))
        lines.append(f"- {label} paired engine-bootstrap RMSE change (95% interval) [{lo:+.3f}, {hi:+.3f}] flights.")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(metrics[["cohort","model","r2","rmse","near_mae","severe_late","severe_early"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        (fit if args.stage == "fit" else score)(args.output)
