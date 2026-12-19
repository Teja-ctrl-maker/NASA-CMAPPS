"""Fit life-stage stacking weights on DS02 and score the locked stack on DS03."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET
from .ncmapss_earlier import bootstrap_by_engine
from .ncmapss_ensemble import features
from .ncmapss_fullrate import OUTPUT as FULL, digest
from .ncmapss_portfolio import corrections
from .ncmapss_stack import OUT as GLOBAL, point
from .ncmapss_tune import align, measures

OUT = FULL.with_name("ds02_stage_stack_ds03")
STAGES = ("early", "late")


def late_probability(base):
    """Deterministic late-life weight from the original prediction alone."""
    return np.clip((35 - base) / 10, 0, 1)


def forecast(base, residuals, weights):
    late = late_probability(base)
    delta = (1 - late) * (residuals @ weights[0]) + late * (residuals @ weights[1])
    return np.clip(base + delta, 0, np.maximum(base, 10))


def read_global():
    locked = json.loads((GLOBAL / "selection.json").read_text(encoding="utf-8"))
    path = GLOBAL / "model.joblib"
    if digest(path) != locked["sha256"]:
        raise ValueError("Global stack digest mismatch")
    return locked, joblib.load(path)


def fit(out):
    if out.exists():
        raise FileExistsError(out)
    old, bundle = read_global()
    oof_path = GLOBAL / "ds02_stacking_inputs.csv"
    oof = pd.read_csv(oof_path)
    if (len(oof) != 446 or sorted(oof.engine_id.unique()) != old["ds02_engines"]
            or oof.duplicated(KEYS).any()):
        raise ValueError("Expected original DS02 out-of-fold observations")
    base = oof.bounded.to_numpy()
    residuals = oof[bundle["members"]].clip(-10, 10).to_numpy()
    truth = oof[TARGET].to_numpy()
    engine_size = oof.groupby("engine_id").cycle.transform("size").to_numpy()
    balanced = (1 / engine_size) / np.sum(1 / engine_size)
    n = len(bundle["members"])
    start = np.tile(bundle["weights"], 2)
    minima = np.zeros(n * 2)

    def loss(vector):
        staged = vector.reshape(2, n)
        error = forecast(base, residuals, staged) - truth
        # Six engines give limited evidence for large departures from the global fit.
        return balanced @ (error**2) + 0.8*np.sum((vector - start)**2)

    def remaining(vector):
        return 1 - vector.reshape(2, n).sum(axis=1)

    global_point = point(base, residuals, bundle["weights"])
    np.testing.assert_allclose(global_point, oof.stacked, atol=1e-8, rtol=0)
    reference = measures(oof, "stacked")

    def eligible(vector):
        d = oof.assign(candidate=forecast(base, residuals, vector.reshape(2, n)))
        scored = measures(d, "candidate")
        return (scored["severe_late"] <= reference["severe_late"]
                and scored["severe_early"] <= reference["severe_early"]
                and scored["near_mae"] <= reference["near_mae"] + 0.05
                and scored["early_30_flight_warning"] <= reference["early_30_flight_warning"] + 2)

    options = [start]
    for seed in (start, minima, np.r_[bundle["weights"], np.zeros(n)],
                 np.r_[np.zeros(n), bundle["weights"]]):
        result = minimize(loss, seed, method="SLSQP", bounds=[(0, 1)]*(2*n),
                          constraints=[{"type": "ineq", "fun": remaining}],
                          options={"ftol": 1e-9, "maxiter": 300})
        if result.success and np.min(remaining(result.x)) >= -1e-8:
            options.extend(start + shrink*(result.x-start) for shrink in (0.25, 0.5, 0.75, 1.0))
    selected = min(filter(eligible, options), key=loss).reshape(2, n)
    if np.allclose(selected[0], selected[1]):
        print("DS02 screening retained the same weights in both stages.", flush=True)
    oof["stage_stack"] = forecast(base, residuals, selected)
    lock = {
        "global_bundle_sha256": old["sha256"], "ds02_oof_sha256": digest(oof_path),
        "ds02_engines": old["ds02_engines"], "gate": "Bounded RUL: early above 35; late below 25; linear transition",
        "members": bundle["members"], "weights": selected.tolist(),
        "ds02_weight_fitting_r2": {model: measures(oof, model)["r2"] for model in ("stacked", "stage_stack")},
    }
    out.mkdir(parents=True)
    (out/"selection.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    oof[KEYS+[TARGET, "bounded", "stacked", "stage_stack"]].to_csv(out/"ds02_predictions.csv", index=False)
    print("Stage weights frozen on DS02:", selected.tolist(), flush=True)


def score(out):
    if (out/"predictions.csv").exists():
        raise FileExistsError("Already scored")
    path = out/"selection.json"
    manifest_digest = digest(path)
    stage = json.loads(path.read_text(encoding="utf-8"))
    global_lock, bundle = read_global()
    if stage["global_bundle_sha256"] != global_lock["sha256"] or stage["members"] != bundle["members"]:
        raise ValueError("Stage weights reference a different model")
    data = pd.read_csv(FULL/"predictions.csv")
    frame = features(data, bundle["baseline"])
    predicted = corrections(bundle["models"], frame)
    residuals = np.clip(np.column_stack([predicted[name] for name in bundle["members"]]), -10, 10)
    base = frame.bounded.to_numpy()
    frame["global_stack"] = point(base, residuals, bundle["weights"])
    frame["stage_stack"] = forecast(base, residuals, np.asarray(stage["weights"]))
    if not frame.stage_stack.between(0, np.maximum(10, base)).all():
        raise ValueError("Prediction bound violated")
    frame = align(frame, data)
    expected = pd.read_csv(GLOBAL/"predictions.csv")[KEYS+["stacked"]]
    frame = frame.merge(expected, on=KEYS, validate="one_to_one")
    np.testing.assert_allclose(frame.global_stack, frame.stacked, atol=1e-8, rtol=0)
    test = frame[frame.nasa_split.eq("test")]
    if len(frame) != 1101 or len(test) != 438 or test.engine_id.nunique() != 6:
        raise ValueError("Unexpected scored cohort")
    cohorts = [("All DS03", frame), ("NASA test", test)]
    rows = [{"cohort": cohort, "model": model, **measures(d, model)} for cohort,d in cohorts
            for model in ("bounded", "global_stack", "stage_stack")]
    table = pd.DataFrame(rows)
    if int(table.query("cohort == 'NASA test' and model == 'stage_stack'").severe_late.iloc[0]):
        raise AssertionError("Severe near-failure overestimate on NASA test")
    if digest(path) != manifest_digest:
        raise ValueError("Stage weights changed during scoring")
    frame.to_csv(out/"predictions.csv",index=False)
    table.to_csv(out/"metrics.csv",index=False)
    lines = [
        "# DS02 life-stage stacking and full-rate DS03 evaluation", "",
        "The base learners and full-rate inputs match the global stack. I fitted stage",
        "weights on DS02 out-of-fold base forecasts with each engine weighted equally.",
        "The loss shrinks weights toward the global stack. DS02 model screening",
        "required no additional severe late or early errors, at most 0.05 higher near",
        "MAE, and at most two additional early warnings. DS02 R² is weight-fitting",
        "performance. No DS03 labels entered weighting or screening.", "",
        "The gate depends on the bounded forecast. Above 35 flights it uses early-life",
        "weights. Below 25 it uses late-life weights. Between those forecasts it uses",
        "a linear transition. The pointwise cap prevents any uplift above 10 flights.", "",
        "| Member | Early weight | Late weight |", "| --- | ---: | ---: |",
    ]
    early,late = np.asarray(stage["weights"])
    lines.append(f"| Uncorrected bounded physics | {1-early.sum():.4f} | {1-late.sum():.4f} |")
    for name,a,b in zip(stage["members"],early,late):
        lines.append(f"| {name} | {a:.4f} | {b:.4f} |")
    lines.extend(["", "| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in table.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.model} | {row.r2:.5f} | {row.rmse:.3f} | {row.near_mae:.3f} | "
                     f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} |")
    lo,hi = bootstrap_by_engine(test.assign(incumbent=test.global_stack, earlier=test.stage_stack))
    lines.extend([
        "", f"NASA test paired 95% engine-bootstrap RMSE change [{lo:+.3f}, {hi:+.3f}] flights.",
        "Severe late means more than 10 flights optimistic at actual RUL of 30 or fewer.",
        "The DS03 engines were previously examined, so the comparison is retrospective.", "",
    ])
    (out/"REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(table[["cohort","model","r2","rmse","near_mae","severe_late"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("--output",type=Path,default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        (fit if args.stage == "fit" else score)(args.output)
