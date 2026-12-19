"""Learn constrained stacking weights on DS02 and replay on full-rate DS03."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET
from .ncmapss_earlier import PREVIOUS, bootstrap_by_engine
from .ncmapss_ensemble import features, nested_components
from .ncmapss_fullrate import OUTPUT as FULL, digest
from .ncmapss_hybrid import SOURCE
from .ncmapss_physics import RAW, load_flights
from .ncmapss_portfolio import OUT as PORTFOLIO, corrections, fit_members
from .ncmapss_tune import BOUNDED_OUTPUT, align, measures

OUT = FULL.with_name("ds02_stack_ds03")


def point(base, shifts, weights):
    # The unused simplex weight belongs to the uncorrected bounded model.
    return np.clip(base + shifts @ weights, 0, np.maximum(base, 10))


def learn_weights(frame, members):
    x = np.clip(frame[members].to_numpy(), -10, 10)
    base, truth = frame.bounded.to_numpy(), frame[TARGET].to_numpy()
    sizes = frame.groupby("engine_id").cycle.transform("size").to_numpy()
    sample_weight = (1 / sizes) / (1 / sizes).sum()
    reference = measures(frame, "bounded")

    def loss(w):
        error = point(base, x, w) - truth
        return sample_weight @ (error**2) + 0.4 * (w @ w)

    def eligible(w):
        result = measures(frame.assign(stacked=point(base, x, w)), "stacked")
        return (
            result["severe_late"] <= reference["severe_late"]
            and result["severe_early"] <= reference["severe_early"]
            and result["near_mae"] <= reference["near_mae"]
            and result["early_30_flight_warning"] <= reference["early_30_flight_warning"] + 2
        )

    n = len(members)
    zero = np.zeros(n)
    proposals = [zero]
    for seed in [zero, np.full(n, 0.5/n), *list(np.eye(n)*0.5)]:
        result = minimize(loss, seed, method="SLSQP", bounds=[(0, 1)]*n,
                          constraints=[{"type": "ineq", "fun": lambda w: 1 - w.sum()}],
                          options={"ftol": 1e-9, "maxiter": 250})
        if result.success and result.x.sum() <= 1 + 1e-8:
            proposals.extend(fraction * result.x for fraction in (0.25, 0.5, 0.75, 1.0))
    choices = [w for w in proposals if eligible(w)]
    return min(choices, key=loss)


def fit(out):
    if out.exists():
        raise FileExistsError(out)
    portfolio = json.loads((PORTFOLIO/"selection.json").read_text(encoding="utf-8"))
    members = portfolio["members_retained"]
    baseline = json.loads((BOUNDED_OUTPUT/"selection.json").read_text(encoding="utf-8"))
    keys, x, latent = load_flights(RAW, "dev", labels=True)
    durations = pd.read_csv(SOURCE/"flight_summary.csv").query("split == 'dev'")
    keys = align(keys, durations)
    if sorted(keys.engine_id.unique()) != portfolio["ds02_engines"] or len(keys) != 446:
        raise ValueError("Expected the original DS02 development engines")
    outer_features = align(features(pd.read_csv(PREVIOUS/"development_predictions.csv"), baseline), keys)
    inner_features = dict(nested_components(keys, x, latent, durations[KEYS+["samples"]], baseline))
    folds = []
    for unit, outer in outer_features.groupby("engine_id"):
        inner = pd.concat([
            frame[frame.engine_id.ne(unit)] for pair, frame in inner_features.items() if unit in pair
        ], ignore_index=True)
        if set(inner.engine_id) != set(outer_features.engine_id) - {unit} or inner.duplicated(KEYS).any():
            raise ValueError("Unexpected nested holdout membership")
        fitted = fit_members(inner)
        prediction = corrections({name: fitted[name] for name in members}, outer)
        folds.append(outer.assign(**prediction))
        print(f"Generated stacking inputs for DS02 engine {unit}", flush=True)
    oof = pd.concat(folds, ignore_index=True)
    weights = learn_weights(oof, members)
    oof["stacked"] = point(oof.bounded.to_numpy(), oof[members].clip(-10,10).to_numpy(), weights)
    fitted = fit_members(outer_features)
    out.mkdir(parents=True)
    bundle_path = out/"model.joblib"
    joblib.dump({
        "baseline": baseline, "members": members, "weights": weights,
        "models": {name: fitted[name] for name in members},
    }, bundle_path, compress=3)
    lock = {"weights": dict(zip(members, weights.tolist())),
            "incumbent_weight": float(1-weights.sum()), "sha256": digest(bundle_path),
            "ds02_engines": portfolio["ds02_engines"]}
    (out/"selection.json").write_text(json.dumps(lock,indent=2), encoding="utf-8")
    oof.to_csv(out/"ds02_stacking_inputs.csv", index=False)
    print("Stack locked on DS02", lock["weights"], flush=True)


def score(out):
    if (out/"predictions.csv").exists():
        raise FileExistsError("Stack already scored")
    lock = json.loads((out/"selection.json").read_text(encoding="utf-8"))
    bundle_path = out/"model.joblib"
    if digest(bundle_path) != lock["sha256"]:
        raise ValueError("Frozen stack hash mismatch")
    bundle = joblib.load(bundle_path)
    ds03 = pd.read_csv(FULL/"predictions.csv")
    frame = features(ds03, bundle["baseline"])
    members = bundle["members"]
    derived = corrections(bundle["models"], frame)
    shift = np.clip(np.column_stack([derived[name] for name in members]), -10, 10)
    frame["stacked"] = point(frame.bounded.to_numpy(), shift, bundle["weights"])
    frame = align(frame, ds03)
    baseline = pd.read_csv(BOUNDED_OUTPUT/"predictions.csv")[KEYS+["tuned"]]
    frame = frame.merge(baseline,on=KEYS,validate="one_to_one")
    np.testing.assert_allclose(frame.bounded,frame.tuned,rtol=0,atol=1e-8)
    if not frame.stacked.between(0,np.maximum(10,frame.bounded)).all():
        raise ValueError("Stack breached the overestimate bound")
    test = frame[frame.nasa_split.eq("test")]
    if len(frame)!=1101 or len(test)!=438 or test.engine_id.nunique()!=6:
        raise ValueError("Unexpected full-rate DS03 evaluation cohort")
    rows = [{"cohort": cohort,"model": key,**measures(data,key)}
            for cohort,data in [("All DS03",frame),("NASA test",test)]
            for key in ("bounded","stacked")]
    scores = pd.DataFrame(rows)
    if int(scores.query("cohort == 'NASA test' and model == 'stacked'").severe_late.iloc[0]) != 0:
        raise AssertionError("Large overestimate appeared on NASA test engines")
    frame.to_csv(out/"predictions.csv",index=False)
    scores.to_csv(out/"metrics.csv",index=False)
    oof = pd.read_csv(out/"ds02_stacking_inputs.csv")
    lines = [
        "# Full-rate DS03 transfer with learned stacking weights", "",
        "The six candidate learners were screened on DS02 in the preceding portfolio run.",
        "The base residuals used nested DS02 engine holdouts. Nonnegative stacking",
        "weights were estimated on the resulting DS02 out-of-fold predictions by minimizing",
        "engine-weighted squared error with a fixed penalty on concentrated weights.",
        "DS02 fit metrics for the stack use the same forecasts used to learn the weights.",
        "The stack and weights were locked before DS03 scoring. DS03 has been examined",
        "in prior experiments, so this remains a retrospective test.", "",
        "| Member | Learned weight |", "| --- | ---: |",
        f"| Uncorrected bounded physics | {lock['incumbent_weight']:.4f} |",
    ]
    for name,value in lock["weights"].items():
        lines.append(f"| {name} | {value:.4f} |")
    lines.extend([
        "", f"DS02 weight-fitting R² was {measures(oof,'bounded')['r2']:.5f} for the bounded model",
        f"and {measures(oof,'stacked')['r2']:.5f} for the stack.", "",
        "| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in scores.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.model} | {row.r2:.5f} | {row.rmse:.3f} | {row.near_mae:.3f} | "
                     f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} |")
    lo,hi = bootstrap_by_engine(test.assign(incumbent=test.bounded,earlier=test.stacked))
    lines.extend([
        "", f"NASA test paired 95% engine-bootstrap interval for RMSE change [{lo:+.3f}, {hi:+.3f}] flights.",
        "Severe late means >10 flights optimistic at actual RUL ≤30. A forecast can",
        "rise only to 10 flights, so it cannot introduce or worsen severe late errors.", "",
    ])
    (out/"REPORT.md").write_text("\n".join(lines),encoding="utf-8")
    print(scores[["cohort","model","r2","rmse","near_mae","severe_late","severe_early"]].to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("--output",type=Path,default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        (fit if args.stage=="fit" else score)(args.output)
