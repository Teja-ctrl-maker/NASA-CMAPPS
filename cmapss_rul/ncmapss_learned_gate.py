"""Fit a DS02-only logistic mixture of stack weights and score full-rate DS03."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET
from .ncmapss_earlier import bootstrap_by_engine
from .ncmapss_ensemble import features
from .ncmapss_fullrate import OUTPUT as FULL, digest
from .ncmapss_hybrid import SOURCE
from .ncmapss_portfolio import corrections
from .ncmapss_stack import OUT as GLOBAL, point
from .ncmapss_stage_stack import read_global
from .ncmapss_tune import align, measures

OUT = FULL.with_name("ds02_logistic_gate_ds03")
INPUTS = ["cycle", "recorded_hours", "mean_flight_hours", "damage", "damage_growth"]


def add_exposure(frame, telemetry):
    duration = telemetry[KEYS + ["samples"]].sort_values(KEYS).copy()
    if len(duration) != len(frame) or duration.duplicated(KEYS).any() or not duration.samples.gt(0).all():
        raise ValueError("Invalid flight duration alignment")
    if not duration.cycle.eq(duration.groupby("engine_id").cumcount()+1).all():
        raise ValueError("Exposure requires full observed flight prefixes")
    duration["recorded_hours"] = duration.groupby("engine_id").samples.cumsum() / 3600
    duration["mean_flight_hours"] = duration.recorded_hours / duration.cycle
    result = frame.merge(duration.drop(columns="samples"), on=KEYS, validate="one_to_one")
    if len(result) != len(frame):
        raise ValueError("Missing recorded exposure")
    return result


def gate_features(frame, variant):
    matrix = frame[INPUTS].to_numpy(dtype=float).copy()
    if variant == "log":
        matrix[:, 1:] = np.log1p(matrix[:, 1:] * [0.02, 1, 15, 70])
    return matrix


def arrays(frame, bundle):
    base = frame.bounded.to_numpy()
    residual = frame[bundle["members"]].clip(-10, 10).to_numpy()
    prior = point(base, residual, bundle["weights"])
    return base, residual, prior


def design(frame, lock):
    x = gate_features(frame, lock["variant"])
    return np.column_stack([np.ones(len(x)), np.clip(
        (x-np.asarray(lock["mean"])) / np.asarray(lock["scale"]), -4, 4,
    )])


def infer(frame, bundle, lock):
    base, residual, previous = arrays(frame, bundle)
    gate = expit(design(frame, lock) @ np.asarray(lock["coefficients"]))
    experts = residual @ np.asarray(lock["expert_weights"]).T
    point_estimate = base + experts[:, 0] * (1-gate) + experts[:, 1] * gate
    return np.clip(point_estimate, 0, np.maximum(previous,10)), gate


def fit_gate(frame, bundle, variant, penalty, specialized=False):
    raw = gate_features(frame, variant)
    mean, scale = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-7)
    lock = {"variant": variant, "mean": mean.tolist(), "scale": scale.tolist(), "penalty": penalty}
    x = design(frame, lock)
    base, residual, reference = arrays(frame, bundle)
    ceiling = np.maximum(reference, 10)
    target = frame[TARGET].to_numpy()
    engine_weight = 1 / frame.groupby("engine_id").cycle.transform("size").to_numpy()
    engine_weight /= engine_weight.sum()
    gw = bundle["weights"]
    n = len(gw)
    n_gate = x.shape[1]
    constraint = np.column_stack((-np.kron(np.eye(2), np.ones((1,n))), np.zeros((2,n_gate))))

    tree = np.array([name.startswith(("gradient_boosting:", "random_forest:", "extra_trees:"))
                     for name in bundle["members"]])
    if specialized:
        tree_prior = gw * tree
        other_prior = gw * ~tree
        group_share = tree_prior.sum() / gw.sum()
        anchor = np.stack([tree_prior / group_share, other_prior / (1-group_share)])
        anchor_beta = np.r_[np.log((1-group_share)/group_share), np.zeros(n_gate-1)]
        bounds = [(0, int(allowed)) for allowed in np.r_[tree, ~tree]]
    else:
        anchor = np.stack([gw, gw])
        anchor_beta = np.zeros(n_gate)
        bounds = [(0, 1)] * (2*n)

    def objective(params):
        w, beta = params[:2*n].reshape(2,n), params[2*n:]
        p = expit(x@beta)
        e = residual@w.T
        raw_point = base + e[:,0]*(1-p) + e[:,1]*p
        err = np.clip(raw_point,0,ceiling)-target
        derivative = 2*engine_weight*err*(raw_point>0)*(raw_point<ceiling)
        diff = w-anchor
        beta_delta = beta-anchor_beta
        mse = engine_weight @ (err**2)
        l2 = penalty*np.sum(diff**2) + 0.12*penalty*(beta_delta@beta_delta)
        dw = np.stack([residual.T@(derivative*(1-p)), residual.T@(derivative*p)])
        db = x.T@(derivative*(e[:,1]-e[:,0])*p*(1-p))
        return mse+l2, np.r_[(dw+2*penalty*diff).ravel(), db+0.24*penalty*beta_delta]

    start = np.r_[anchor.ravel(),anchor_beta]
    solutions = []
    for index, sign in ((1,1), (2,1), (4,1), (5,1), (4,-1)):
        seed = start.copy()
        seed[:n] *= 0.8
        seed[2*n+index] = sign
        opt = minimize(
            objective, seed, jac=True, method="SLSQP",
            bounds=bounds+[(-5,5)]*n_gate,
            constraints=[{"type":"ineq","fun":lambda v: 1+constraint@v,"jac":lambda v:constraint}],
            options={"ftol":1e-8,"maxiter":180},
        )
        if opt.success and np.min(1+constraint@opt.x) >= -1e-8:
            solutions.append(opt.x)
    solution = min([start,*solutions], key=lambda value: objective(value)[0])
    weights = np.maximum(solution[:2*n].reshape(2,n),0)
    lock["expert_weights"] = (weights / np.maximum(1,weights.sum(axis=1,keepdims=True))).tolist()
    lock["coefficients"] = solution[2*n:].tolist()
    return lock


def fit(output, specialized=False):
    if output.exists():
        raise FileExistsError(output)
    reference, bundle = read_global()
    source = GLOBAL/"ds02_stacking_inputs.csv"
    ds = pd.read_csv(source)
    telemetry = pd.read_csv(SOURCE/"flight_summary.csv").query("split == 'dev'")
    if len(ds)!=446 or sorted(ds.engine_id.unique())!=reference["ds02_engines"]:
        raise ValueError("Unexpected DS02 engine membership")
    ds = add_exposure(ds,telemetry)
    np.testing.assert_allclose(ds.stacked, arrays(ds,bundle)[2], rtol=0, atol=1e-8)
    baseline = measures(ds,"stacked")
    rows = []
    for variant,penalty in product(("raw","log"), (0.25,1.0,4.0,12.0)):
        predicted = np.zeros(len(ds))
        for unit, validation in ds.groupby("engine_id"):
            model = fit_gate(ds[ds.engine_id.ne(unit)],bundle,variant,penalty,specialized)
            predicted[validation.index] = infer(validation,bundle,model)[0]
        frame = ds.assign(adaptive=predicted, squared=(ds[TARGET]-predicted)**2)
        metrics = measures(frame,"adaptive")
        eligible = (metrics["severe_late"] <= baseline["severe_late"]
                    and metrics["severe_early"] <= baseline["severe_early"]
                    and metrics["near_mae"] <= baseline["near_mae"]+0.1
                    and metrics["early_30_flight_warning"] <= baseline["early_30_flight_warning"]+2)
        rows.append({"variant":variant,"penalty":penalty,"eligible":eligible,
                     "engine_mse":frame.groupby("engine_id").squared.mean().mean(),**metrics})
    ranked = pd.DataFrame(rows).sort_values(["eligible","engine_mse","r2"],ascending=[False,True,False])
    winner = ranked.iloc[0]
    lock = fit_gate(ds,bundle,winner.variant,float(winner.penalty),specialized)
    lock.update({
        "ds02_guard_passed":bool(winner.eligible),"ds02_engines":reference["ds02_engines"],
        "ds02_oof_sha256":digest(source),"global_bundle_sha256":reference["sha256"],
        "ds02_comparator_r2":baseline["r2"],"ds02_gate_holdout_r2":float(winner.r2),
        "gate_input_names":INPUTS, "specialized_experts": specialized,
    })
    output.mkdir(parents=True)
    (output/"selection.json").write_text(json.dumps(lock,indent=2),encoding="utf-8")
    ranked.to_csv(output/"ds02_candidates.csv",index=False)
    print(f"Locked on DS02: {winner.variant}, penalty {winner.penalty}, eligible {winner.eligible}",flush=True)


def score(output):
    if (output/"predictions.csv").exists():
        raise FileExistsError("Already scored")
    manifest = output/"selection.json"
    frozen = digest(manifest)
    lock = json.loads(manifest.read_text(encoding="utf-8"))
    prior, bundle = read_global()
    if prior["sha256"] != lock["global_bundle_sha256"]:
        raise ValueError("Frozen global stack mismatch")
    ds03 = pd.read_csv(FULL/"predictions.csv")
    data = features(ds03,bundle["baseline"])
    data = add_exposure(data,ds03)
    data = data.assign(**corrections(bundle["models"],data))
    data["global_stack"] = arrays(data,bundle)[2]
    data["learned_gate"],data["gate_probability"] = infer(data,bundle,lock)
    if not data.learned_gate.between(0,np.maximum(data.global_stack,10)).all():
        raise ValueError("Forecast cap violated")
    data = align(data,ds03)
    data = data.merge(pd.read_csv(GLOBAL/"predictions.csv")[KEYS+["stacked"]],on=KEYS,validate="one_to_one")
    np.testing.assert_allclose(data.global_stack,data.stacked,rtol=0,atol=1e-8)
    test = data[data.nasa_split.eq("test")]
    if len(data)!=1101 or len(test)!=438 or test.engine_id.nunique()!=6 or digest(manifest)!=frozen:
        raise ValueError("Unexpected evaluation cohort or altered gate")
    results = pd.DataFrame([
        {"cohort": cohort,"model":model,**measures(frame,model)}
        for cohort,frame in [("All DS03",data),("NASA test",test)] for model in ("global_stack","learned_gate")
    ])
    if results.query("cohort == 'NASA test'").severe_late.any():
        raise ValueError("Unexpected severe overestimate on the NASA test partition")
    lo,hi = bootstrap_by_engine(test.assign(incumbent=test.global_stack,earlier=test.learned_gate))
    lines = [
        "# Learned exposure and damage gate on DS03", "",
        ("One expert uses only tree learners and the other only non-tree learners."
         if lock.get("specialized_experts") else "Both experts can draw on all six learners."),
        "The logistic gate blends two nonnegative weight vectors over the six existing",
        "residual learners and the uncorrected bounded forecast. Inputs are flight count,",
        "accumulated recorded hours, mean recorded flight hours, inferred damage, and",
        "the increase in inferred damage over six flights. Recorded hours are a telemetry",
        "exposure proxy. The rule uses the current completed flight and earlier flights.",
        "The final projection permits upward corrections only up to 10 flights.", "",
        "Eight gate specifications were ranked on DS02 with engine-grouped weight fits,",
        "using the existing nested out-of-fold base predictions. The base predictions",
        "were reused, and the global reference weights were fitted previously on all six",
        "DS02 development engines. This is an internal check of the gate rather than",
        "a separate independent validation cohort. DS03 did not enter fitting or tuning.", "",
        f"Selected DS02 representation: {lock['variant']}. Regularization: {lock['penalty']}.",
        f"Passed DS02 near-failure screening: {lock['ds02_guard_passed']}.",
        f"DS02 gate-fold R²: {lock['ds02_gate_holdout_r2']:.5f}.", "",
        "| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.model} | {row.r2:.5f} | {row.rmse:.3f} | {row.near_mae:.3f} | "
                     f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} |")
    lines.extend(["",f"NASA test paired 95% engine-bootstrap interval for RMSE change [{lo:+.3f}, {hi:+.3f}] flights.",
                  "Severe late means more than 10 flights optimistic at true RUL ≤30.",
                  "This comparison reuses previously examined DS03 engines.", ""])
    (output/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    results.to_csv(output/"metrics.csv",index=False)
    data.to_csv(output/"predictions.csv",index=False)
    print(results[["cohort","model","r2","rmse","near_mae","severe_late","severe_early"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--specialized",action="store_true")
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        if args.stage=="fit":
            fit(args.output,args.specialized)
        else:
            score(args.output)
