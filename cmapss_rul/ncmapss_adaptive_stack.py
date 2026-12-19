"""Learn damage-adaptive stacking weights on DS02 and score locked DS03 transfer."""
import argparse
from itertools import product
import json
from pathlib import Path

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
from .ncmapss_stage_stack import read_global
from .ncmapss_tune import align, measures

OUT = FULL.with_name("ds02_adaptive_stack_ds03")
CONDITIONS = ("low damage / slow", "low damage / fast", "high damage / slow", "high damage / fast")
SIGNALS = {"damage_growth": "six-flight damage increase", "short_rate": "six-flight log-damage growth rate"}


def calibrate_gates(frame, signal, quantiles):
    values = frame[["damage", signal]].to_numpy()
    bounds = []
    for vector in values.T:
        positive = vector[vector > 0]
        if not len(positive):
            raise ValueError("No positive damage or growth in DS02 calibration")
        low, high = np.quantile(positive, quantiles)
        bounds.append([float(low), float(max(high, low + 1e-8))])
    return bounds


def gates(frame, signal, bounds):
    low, high = np.asarray(bounds).T
    damage, rate = np.clip((frame[["damage", signal]].to_numpy()-low)/(high-low), 0, 1).T
    return np.column_stack(((1-damage)*(1-rate), (1-damage)*rate, damage*(1-rate), damage*rate))


def inputs(frame, global_weights, columns, signal, bounds):
    base = frame.bounded.to_numpy()
    stacked = frame[columns].clip(-10, 10).to_numpy()
    global_point = point(base, stacked, global_weights)
    gate = gates(frame, signal, bounds)
    design = (gate[:, :, None] * stacked[:, None, :]).reshape(len(frame), -1)
    return base, global_point, design


def project(base, global_point, design, weights):
    return np.clip(base + design @ weights.ravel(), 0, np.maximum(global_point, 10))


def fit_experts(frame, global_weights, columns, signal, bounds, penalty):
    base, reference, x = inputs(frame, global_weights, columns, signal, bounds)
    upper = np.maximum(reference, 10)
    truth = frame[TARGET].to_numpy()
    inv_count = 1 / frame.groupby("engine_id").cycle.transform("size").to_numpy()
    weight = inv_count / inv_count.sum()
    start = np.tile(global_weights, 4)
    n = len(global_weights)
    constraint = -np.kron(np.eye(4), np.ones((1, n)))

    def objective(w):
        raw = base + x @ w
        error = np.clip(raw, 0, upper) - truth
        diff = w - start
        gradient = x.T @ (2 * weight * error * (raw > 0) * (raw < upper))
        return weight @ (error**2) + penalty * (diff @ diff), gradient + 2*penalty*diff

    results = [minimize(
        objective, seed, jac=True, method="SLSQP", bounds=[(0, 1)]*(4*n),
        constraints=[{"type": "ineq", "fun": lambda w: 1 + constraint @ w,
                      "jac": lambda w: constraint}],
        options={"ftol": 1e-8, "maxiter": 200},
    ) for seed in (start, start*0.70, np.full(len(start), 0.25/n))]
    eligible = [result for result in results if result.success and np.min(1+constraint@result.x) >= -1e-8]
    if not eligible:
        return start.reshape(4, n)
    learned = np.maximum(0, min(eligible, key=lambda result: result.fun).x.reshape(4, n))
    return learned / np.maximum(1, learned.sum(axis=1, keepdims=True))


def rank(oof, bundle):
    members = bundle["members"]
    gw = bundle["weights"]
    regularization = (0.3, 1.0, 3.0)
    rows = []
    baseline = measures(oof, "stacked")
    for signal, quantiles, penalty in product(SIGNALS, ((0.15, 0.65), (0.30, 0.80)), regularization):
        predictions = np.zeros(len(oof))
        for unit, held in oof.groupby("engine_id"):
            training = oof[oof.engine_id.ne(unit)]
            bounds = calibrate_gates(training, signal, quantiles)
            weights = fit_experts(training, gw, members, signal, bounds, penalty)
            predictions[held.index] = project(*inputs(held, gw, members, signal, bounds), weights)
        error = (predictions-oof[TARGET].to_numpy())**2
        summary = measures(oof.assign(adaptive=predictions), "adaptive")
        eligible = (
            summary["severe_late"] <= baseline["severe_late"]
            and summary["severe_early"] <= baseline["severe_early"] + 2
            and summary["near_mae"] <= baseline["near_mae"] + 0.1
            and summary["early_30_flight_warning"] <= baseline["early_30_flight_warning"] + 2
        )
        rows.append({"signal": signal, "q_low": quantiles[0], "q_high": quantiles[1],
                     "penalty": penalty, "eligible": eligible,
                     "engine_mse": pd.Series(error).groupby(oof.engine_id).mean().mean(), **summary})
    table = pd.DataFrame(rows).sort_values(["eligible", "engine_mse", "r2"], ascending=[False, True, False])
    return table.iloc[0], table


def fit(out):
    if out.exists():
        raise FileExistsError(out)
    previous, bundle = read_global()
    source = GLOBAL/"ds02_stacking_inputs.csv"
    frame = pd.read_csv(source)
    if len(frame) != 446 or sorted(frame.engine_id.unique()) != previous["ds02_engines"] or frame.duplicated(KEYS).any():
        raise ValueError("Unexpected DS02 weight-fitting membership")
    winner, table = rank(frame, bundle)
    bounds = calibrate_gates(frame, winner.signal, (winner.q_low, winner.q_high))
    weights = fit_experts(frame, bundle["weights"], bundle["members"], winner.signal, bounds, winner.penalty)
    lock = {"signal": winner.signal, "gate_bounds": bounds, "weights": weights.tolist(),
            "members": bundle["members"], "penalty": float(winner.penalty),
            "ds02_guard_passed": bool(winner.eligible),
            "ds02_stack_r2": measures(frame,"stacked")["r2"], "ds02_held_weight_r2": float(winner.r2),
            "ds02_engines": previous["ds02_engines"], "ds02_input_sha256": digest(source),
            "global_bundle_sha256": previous["sha256"]}
    out.mkdir(parents=True)
    (out/"selection.json").write_text(json.dumps(lock,indent=2),encoding="utf-8")
    table.to_csv(out/"ds02_candidates.csv",index=False)
    print("Locked DS02 gate", winner.signal, bounds, "penalty", winner.penalty, "guard", winner.eligible, flush=True)


def score(out):
    if (out/"predictions.csv").exists():
        raise FileExistsError("DS03 already scored")
    manifest = out/"selection.json"
    frozen = digest(manifest)
    lock = json.loads(manifest.read_text(encoding="utf-8"))
    previous, bundle = read_global()
    members = bundle["members"]
    if lock["global_bundle_sha256"] != previous["sha256"] or lock["members"] != members:
        raise ValueError("Locked global model mismatch")
    source = pd.read_csv(FULL/"predictions.csv")
    d = features(source, bundle["baseline"])
    d = d.assign(**corrections(bundle["models"], d))
    base, old, x = inputs(d, bundle["weights"], members, lock["signal"], lock["gate_bounds"])
    d["global_stack"] = old
    d["adaptive_stack"] = project(base, old, x, np.asarray(lock["weights"]))
    if not d.adaptive_stack.between(0, np.maximum(old,10)).all():
        raise ValueError("Adaptive stack breached pointwise bound")
    d = align(d, source)
    saved = pd.read_csv(GLOBAL/"predictions.csv")[KEYS+["stacked"]]
    d = d.merge(saved,on=KEYS,validate="one_to_one")
    np.testing.assert_allclose(d.global_stack,d.stacked,rtol=0,atol=1e-8)
    test = d[d.nasa_split.eq("test")]
    if len(d)!=1101 or len(test)!=438 or test.engine_id.nunique()!=6 or digest(manifest)!=frozen:
        raise ValueError("Unexpected DS03 coverage or modified weights")
    table = pd.DataFrame([
        {"cohort": label, "model": model, **measures(frame, model)}
        for label,frame in [("All DS03",d),("NASA test",test)] for model in ("global_stack","adaptive_stack")
    ])
    if table.query("cohort == 'NASA test'").severe_late.any():
        raise ValueError("Severe late error on NASA test partition")
    lo,hi = bootstrap_by_engine(test.assign(incumbent=test.global_stack,earlier=test.adaptive_stack))
    lines = [
        "# Damage-adaptive stacking weights", "",
        f"The selected gate uses inferred damage and {SIGNALS[lock['signal']]}.",
        "There are four learned weight vectors. Smooth interpolation uses the two observed",
        "damage signals to set weights for each flight. DS02 set each gate's breakpoints.",
        "The ridge penalty shrinks expert weights toward the existing global stack.", "",
        "Selection used a leave-one-engine-out check of adaptive weights on cached DS02",
        "out-of-fold base predictions. Base predictions were generated by the previous",
        "nested DS02 engine procedure and were reused. This check does not regenerate",
        "the base predictions for every adaptive-weight fold. The global comparator",
        "was originally fitted on all six DS02 engines. No DS03 labels or inputs",
        "entered the selection or fitting of adaptive weights.", "",
        f"DS02 near-failure screening passed: {lock['ds02_guard_passed']}.",
        "An upward correction is limited to 10 flights. Larger global predictions",
        "can only decrease. This prevents new or worsened errors above 10 flights.", "",
        "| Damage / growth | Bounded physics | " + " | ".join(members) + " |",
        "| --- | ---:" + " | ---:"*len(members) + " |",
    ]
    for label,w in zip(CONDITIONS,lock["weights"]):
        lines.append("| " + " | ".join([label,f"{1-sum(w):.3f}",*[f"{v:.3f}" for v in w]]) + " |")
    lines += ["", "| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in table.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.model} | {row.r2:.5f} | {row.rmse:.3f} | {row.near_mae:.3f} | "
                     f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} |")
    lines += ["",f"NASA test paired 95% engine-bootstrap interval for RMSE change [{lo:+.3f}, {hi:+.3f}] flights.",
              "Severe late is more than 10 flights optimistic at true RUL ≤30.",
              "The six DS03 test engines were previously examined, so this is retrospective.", ""]
    (out/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    table.to_csv(out/"metrics.csv",index=False)
    d.to_csv(out/"predictions.csv",index=False)
    print(table[["cohort","model","r2","rmse","near_mae","severe_late","severe_early"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit","score"))
    parser.add_argument("--output",type=Path,default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        (fit if args.stage == "fit" else score)(args.output)
