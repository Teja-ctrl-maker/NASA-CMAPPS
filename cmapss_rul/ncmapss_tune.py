"""Tune one-sided prognostic corrections on DS02 and score a locked DS03 replay."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .data import KEYS, TARGET
from .ncmapss_earlier import PREVIOUS, bootstrap_by_engine, early_components, predict, summarize
from .ncmapss_fullrate import OUTPUT as FULL_RATE

OUTPUT = FULL_RATE.with_name("ds02_tuned_ds03")
BOUNDED_OUTPUT = FULL_RATE.with_name("ds02_bounded_ds03")
INPUTS = KEYS + ["damage", "exponential", "linear", "profile", "exposure"]


@dataclass(frozen=True)
class Rule:
    mode: str
    trigger: float = 0
    ramp: float = 1
    weight: float = 0


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantities(frame, original_spec):
    frame = early_components(frame.loc[:, INPUTS])
    point = predict(frame, original_spec)
    frame["reference"] = point
    # A preceding forecast decays one flight per completed flight. Allow a
    # tolerance before suppressing jumps in the point forecast.
    clock = frame["cycle"].to_numpy()
    for window in (3, 6, 12):
        endpoint = frame.assign(failure_flight=point + clock)
        old = endpoint.groupby("engine_id")["failure_flight"].transform(
            lambda values: values.rolling(window, min_periods=1).min()
        )
        frame[f"countdown_{window}"] = np.maximum(0, old.to_numpy() - clock)
    return frame


def forecast(frame, rule):
    point = frame.reference.to_numpy()
    if rule.mode == "reference":
        return point.copy()
    if rule.mode == "bounded_uplift":
        fade = np.clip((rule.trigger - frame.damage.to_numpy()) / rule.ramp, 0, 1)
        # For true RUL <= 30, a 10-flight overshoot can start above
        # true RUL + 10. Without truth, the universal safe floor is 10.
        return point + np.minimum(rule.weight * fade, np.maximum(0, 10 - point))
    if rule.mode.startswith("countdown_"):
        cap = frame[rule.mode].to_numpy() + rule.trigger
        return point - rule.weight * np.maximum(0, point - cap)
    if rule.mode == "taper":
        confidence = np.clip((point - rule.trigger) / rule.ramp, 0, 1)
        return np.maximum(0, point - rule.weight * confidence)
    # Compare different damage trigger levels and rate windows through the
    # existing exponential and development-profile alternatives.
    return np.minimum(point, predict(frame, (rule.mode, rule.trigger, rule.ramp, rule.weight)))


def grid(family):
    yield Rule("reference")
    if family == "bounded":
        for threshold, ramp, amount in product((0.5, 0.7, 0.9, 1.1), (0.1, 0.3, 0.5), (2, 4, 6, 8, 10)):
            yield Rule("bounded_uplift", threshold, ramp, amount)
        return
    for mode, trigger, ramp, weight in product(
        ("fast_exponential", "profile_nowcast", "agreement_cap"),
        (0.02, 0.04, 0.06, 0.10), (0.04, 0.08, 0.12), (0.5, 1.0),
    ):
        yield Rule(mode, trigger, ramp, weight)
    for window, tolerance, weight in product((3, 6, 12), (0, 1, 3, 5), (0.5, 1.0)):
        yield Rule(f"countdown_{window}", tolerance, 1, weight)
    for low, width, shift in product((28, 40, 50), (15, 25), (1, 2, 4)):
        yield Rule("taper", low, width, shift)


def measures(frame, key):
    return {**summarize(frame, key), "r2": r2_score(frame[TARGET], frame[key])}


def align(observed, truth):
    paired = observed.merge(truth[KEYS + [TARGET]], on=KEYS, validate="one_to_one")
    if len(paired) != len(truth) or len(paired) != len(observed):
        raise ValueError("Flight keys do not align")
    return paired


def select(development, spec, family):
    data = align(quantities(development, spec), development)
    baseline = measures(data, "reference")
    rows = []
    for rule in grid(family):
        point = forecast(data, rule)
        stats = measures(data.assign(point=point), "point")
        eligible = (
            stats["severe_late"] <= baseline["severe_late"]
            and stats["severe_early"] <= baseline["severe_early"]
            and stats["near_mae"] <= baseline["near_mae"] + 0.5
            and stats["early_30_flight_warning"] <= baseline["early_30_flight_warning"] + 2
        )
        rows.append({"rule": rule, "eligible": eligible, **stats})
    ranked = pd.DataFrame(rows).sort_values(["r2", "severe_late", "severe_early"], ascending=[False, True, True],
                                            kind="stable")
    return ranked[ranked.eligible].iloc[0].rule, ranked


def run(output, family="downward"):
    if output.exists():
        raise FileExistsError(output)
    frozen = json.loads((FULL_RATE / "freeze.json").read_text(encoding="utf-8"))
    spec = tuple(frozen["earlier_spec"])
    development_path = PREVIOUS / "development_predictions.csv"
    development = pd.read_csv(development_path)
    if len(development) != 446 or development.engine_id.nunique() != 6:
        raise ValueError("Expected original six-engine DS02 development folds")
    rule, ranking = select(development, spec, family)
    output.mkdir(parents=True)
    (output / "selection.json").write_text(json.dumps({
        "rule": asdict(rule), "earlier_spec": spec, "development_sha256": digest(development_path),
        "ds02_development_engines": sorted(development.engine_id.unique().tolist()),
    }, indent=2), encoding="utf-8")
    ranking.assign(rule=ranking.rule.map(lambda item: json.dumps(asdict(item)))).to_csv(
        output / "ds02_tuning.csv", index=False,
    )
    print(f"Locked on DS02: {rule}", flush=True)

    ds03 = pd.read_csv(FULL_RATE / "predictions.csv")
    frame = quantities(ds03, spec)
    check = frame.merge(ds03[KEYS + ["earlier", "nasa_split"]], on=KEYS, validate="one_to_one")
    np.testing.assert_allclose(check.reference, check.earlier, rtol=0, atol=1e-7)
    check["tuned"] = forecast(check, rule)
    if not np.all((check.tuned >= 0) & (check.tuned <= np.maximum(10, check.reference))):
        raise ValueError("Candidate violates its pointwise forecast bound")
    scored = align(check, ds03)
    if len(scored) != 1101 or scored.engine_id.nunique() != 15:
        raise ValueError("Incomplete full-rate DS03 cohort")
    rows = []
    for cohort, group in [("all", scored), *list(scored.groupby("nasa_split"))]:
        for key in ("earlier", "tuned"):
            rows.append({"cohort": cohort, "model": key, **measures(group, key)})
    results = pd.DataFrame(rows)
    bounds = bootstrap_by_engine(scored.drop(columns="incumbent").rename(
        columns={"earlier": "incumbent", "tuned": "earlier"}
    ))
    scored.to_csv(output / "predictions.csv", index=False)
    results.to_csv(output / "metrics.csv", index=False)
    lines = [
        "# DS02-only tuning and full-rate DS03 comparison", "",
        f"Locked rule: {rule}.", "",
        f"Ranked {len(ranking)} candidates, including the incumbent, on the original out-of-fold",
        "predictions for six DS02 development engines. Selection maximized R² subject",
        "to no additional severe late or early errors, at most 0.5 flights higher",
        "near-failure MAE, and at most two additional premature warnings in development.",
        "The selected rule was written before opening the DS03 prediction file.", "",
        "Both rules use the same full-rate DS03 observations and frozen DS02 base.",
        "The candidate either lowers the existing forecast or increases it to at most",
        "10 flights. Since true RUL is nonnegative, it cannot create or worsen a severe",
        "overestimate under the strict greater-than-10-flights definition. Its effect",
        "on overall accuracy and early errors remains an empirical question.",
        "DS03 was previously examined, so this is a retrospective comparison.", "",
        "| Cohort | Rule | R² | RMSE | Near MAE | Severe late ≤30 | Severe late 21–30 | Severe early ≤30 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results.itertuples(index=False):
        lines.append(
            f"| {row.cohort} | {row.model} | {row.r2:.5f} | {row.rmse:.3f} | {row.near_mae:.3f} | "
            f"{row.severe_late}/{row.near_flights} | {row.early_window_late_gt10}/{row.early_window_n} | "
            f"{row.severe_early}/{row.near_flights} |"
        )
    lines += ["", f"Paired engine-bootstrap 95% interval for RMSE change: {bounds[0]:+.3f} to {bounds[1]:+.3f} flights.",
              "One prediction per completed flight. A severe late error is >10 flights optimistic.", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(results[["cohort","model","r2","rmse","near_mae","severe_late","severe_early"]].to_string(index=False))
    print(f"Paired RMSE interval {bounds}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--family", choices=("downward", "bounded"), default="downward")
    args = parser.parse_args()
    run(args.output or (BOUNDED_OUTPUT if args.family == "bounded" else OUTPUT), args.family)
