"""Compare a pruned regression portfolio on DS02 and transfer its winner to DS03."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, HuberRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET
from .ncmapss_earlier import PREVIOUS, bootstrap_by_engine
from .ncmapss_ensemble import features, nested_components
from .ncmapss_fullrate import OUTPUT as FULL, digest
from .ncmapss_hybrid import SOURCE
from .ncmapss_physics import RAW, load_flights
from .ncmapss_tune import BOUNDED_OUTPUT, align, measures

OUT = FULL.with_name("ds02_portfolio_ds03")
INPUTS = ["bounded", "cycle", "damage", "short_rate", "damage_growth",
          "rate_disagreement", "profile_gap", "exposure_gap", "duration_gap", "safe_upward"]
ESTIMATORS = {
    "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=100)),
    "elastic_net": lambda: make_pipeline(StandardScaler(), ElasticNet(alpha=0.45, l1_ratio=0.35)),
    "huber": lambda: make_pipeline(RobustScaler(), HuberRegressor(alpha=5, max_iter=2000)),
    "svr": lambda: make_pipeline(StandardScaler(), SVR(C=4, epsilon=2)),
    "kernel_ridge": lambda: make_pipeline(StandardScaler(), KernelRidge(alpha=4, kernel="rbf")),
    "knn": lambda: make_pipeline(RobustScaler(), KNeighborsRegressor(n_neighbors=38, weights="distance")),
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=150, max_depth=4, min_samples_leaf=18, max_features=0.8, random_state=33,
    ),
    "extra_trees": lambda: ExtraTreesRegressor(
        n_estimators=150, max_depth=5, min_samples_leaf=16, max_features=0.8, random_state=33,
    ),
    "gradient_boosting": lambda: GradientBoostingRegressor(
        n_estimators=85, max_depth=2, min_samples_leaf=22, loss="huber", random_state=33,
    ),
}
WEIGHTS = (0.25, 0.5, 0.75, 1.0)
POLICIES = ("all", "below10", "above10", "agreed")


def signals(frame):
    return frame.assign(
        rate_disagreement=(frame.fast_exponential-frame.exponential).clip(-60, 60),
        profile_gap=frame.profile_nowcast-frame.bounded,
        exposure_gap=frame.exposure-frame.bounded,
        duration_gap=frame.duration_kernel_narrow-frame.duration_kernel_wide,
        safe_upward=(10-frame.bounded).clip(lower=0),
    )[INPUTS]


def fit_members(frame):
    x = signals(frame)
    residual = (frame[TARGET] - frame.bounded).clip(-20, 20)
    headroom = (10-frame.bounded).clip(lower=0)
    fitted = {}
    for target, y in {
        "raw": residual, "feasible_mix": 0.75 * residual + 0.25 * np.minimum(residual, headroom),
    }.items():
        for method, factory in ESTIMATORS.items():
            fitted[f"{method}:{target}"] = factory().fit(x, y)
    return fitted


def corrections(models, frame):
    x = signals(frame)
    return {name: model.predict(x) for name, model in models.items()}


def apply(frame, correction, fraction, policy):
    base = frame.bounded.to_numpy()
    shift = fraction * np.clip(correction, -10, 10)
    if policy == "below10":
        shift = np.where(base < 10, shift, 0)
    elif policy == "above10":
        shift = np.where(base >= 10, shift, 0)
    elif policy == "agreed":
        physics_hint = np.median(np.stack([frame.profile_nowcast, frame.fast_exponential, frame.linear]), axis=0)
        shift = np.where((physics_hint-base) * shift > 0, shift, 0)
    return np.clip(base + shift, 0, np.maximum(10, base))


def comparison(frame, spec, baseline, base_engine):
    members, weights, fraction, policy = spec
    delta = sum(frame[name].to_numpy()*w for name,w in zip(members, weights))
    point = apply(frame, delta, fraction, policy)
    assessed = frame.assign(point=point, squared=(point-frame[TARGET])**2)
    measured = measures(assessed, "point")
    engine = assessed.groupby("engine_id").squared.mean().reindex(base_engine.index)-base_engine
    return {
        "spec": spec,
        "eligible": (measured["severe_late"] <= baseline["severe_late"]
                     and measured["severe_early"] <= baseline["severe_early"]
                     and measured["near_mae"] <= baseline["near_mae"]
                     and measured["early_30_flight_warning"] <= baseline["early_30_flight_warning"] + 2),
        "engine_mse_change": engine.mean(),
        "worst_engine_mse_change": engine.max(),
        **measured,
    }


def rank(rows):
    return pd.DataFrame(rows).sort_values(
        ["engine_mse_change", "worst_engine_mse_change", "r2"], ascending=[True, True, False], kind="stable",
    )


def select(oof):
    baseline = measures(oof, "bounded")
    base_engine = oof.assign(squared=(oof.bounded-oof[TARGET])**2).groupby("engine_id").squared.mean()
    member_names = [f"{name}:{target}" for name in ESTIMATORS for target in ("raw", "feasible_mix")]
    single = [
        comparison(oof, ((name,), (1.0,), w, policy), baseline, base_engine)
        for name, w, policy in product(member_names, WEIGHTS, POLICIES)
    ]
    screened = rank(single).query("eligible and engine_mse_change < 0").copy()
    screened["family"] = screened.spec.map(lambda spec: spec[0][0].split(":")[0])
    surviving = [spec[0][0] for spec in screened.drop_duplicates("family").head(6).spec]
    mixed = []
    for count in (2, 3):
        for combination in combinations(surviving, count):
            variants = [(0.25, 0.75), (0.5, 0.5), (0.75, 0.25)] if count == 2 else [(1/3,)*3]
            for weights, fraction, policy in product(variants, WEIGHTS, POLICIES):
                mixed.append(comparison(oof, (combination, weights, fraction, policy), baseline, base_engine))
    reference = {"spec": ((), (), 0.0, "all"), "eligible": True, "engine_mse_change": 0.0,
                 "worst_engine_mse_change": 0.0, **baseline}
    table = rank([reference, *single, *mixed])
    return surviving, table, table[table.eligible].iloc[0].spec


def fit(out):
    if out.exists():
        raise FileExistsError(out)
    lock = json.loads((BOUNDED_OUTPUT/"selection.json").read_text(encoding="utf-8"))
    keys, x, latent = load_flights(RAW, "dev", labels=True)
    flight = pd.read_csv(SOURCE/"flight_summary.csv").query("split == 'dev'")
    keys = align(keys, flight)
    if len(keys) != 446 or keys.engine_id.nunique() != 6:
        raise ValueError("Unexpected DS02 development membership")
    prior = align(features(pd.read_csv(PREVIOUS/"development_predictions.csv"), lock), keys)
    pairs = dict(nested_components(keys, x, latent, flight[KEYS+["samples"]], lock))
    held = []
    for unit, outer in prior.groupby("engine_id"):
        inner = pd.concat([p[p.engine_id.ne(unit)] for pair,p in pairs.items() if unit in pair], ignore_index=True)
        if set(inner.engine_id) != set(prior.engine_id)-{unit} or inner.duplicated(KEYS).any():
            raise ValueError("Nested fold membership mismatch")
        held.append(outer.assign(**corrections(fit_members(inner), outer)))
        print(f"Scored DS02 validation engine {unit}", flush=True)
    survivors, candidate_scores, spec = select(pd.concat(held, ignore_index=True))
    models = fit_members(prior) if spec[0] else {}
    out.mkdir(parents=True)
    bundle = out/"model.joblib"
    joblib.dump({"models": {name: models[name] for name in spec[0]}, "lock": lock, "spec": spec}, bundle)
    (out/"selection.json").write_text(json.dumps({
        "spec": spec, "members_retained": survivors, "bundle_sha256": digest(bundle),
        "candidate_count": len(candidate_scores)-1, "ds02_engines": sorted(map(int, keys.engine_id.unique())),
    }, indent=2), encoding="utf-8")
    candidate_scores.to_csv(out/"ds02_candidates.csv", index=False)
    print(f"Locked DS02 candidate {spec}. Compared {len(candidate_scores)-1} configurations.", flush=True)


def score(out):
    if (out/"ds03_predictions.csv").exists():
        raise FileExistsError("DS03 already scored")
    locked = json.loads((out/"selection.json").read_text(encoding="utf-8"))
    if locked["bundle_sha256"] != digest(out/"model.joblib"):
        raise ValueError("Bundle differs from locked DS02 model")
    bundle = joblib.load(out/"model.joblib")
    ds03 = pd.read_csv(FULL/"predictions.csv")
    frame = features(ds03, bundle["lock"])
    members, weights, fraction, policy = bundle["spec"]
    delta = np.zeros(len(frame))
    predicted = corrections(bundle["models"], frame)
    for name, weight in zip(members, weights):
        delta += weight * predicted[name]
    frame["selected"] = apply(frame, delta, fraction, policy)
    frame = align(frame, ds03)
    original = pd.read_csv(BOUNDED_OUTPUT/"predictions.csv")[KEYS+["tuned"]]
    frame = frame.merge(original, on=KEYS, validate="one_to_one")
    np.testing.assert_allclose(frame.bounded, frame.tuned, rtol=0, atol=1e-8)
    if len(frame) != 1101 or frame.engine_id.nunique() != 15:
        raise ValueError("Incomplete DS03 scoring")
    severe = frame[TARGET].le(30) & (frame.selected-frame[TARGET]).gt(10)
    if not frame.loc[severe,"selected"].le(frame.loc[severe,"bounded"]).all():
        raise ValueError("New or worsened severe overestimate")
    cohorts = [("all", frame), *frame.groupby("nasa_split")]
    result = pd.DataFrame([
        {"cohort": name, "model": method, **measures(data, method)}
        for name,data in cohorts for method in ("bounded","selected")
    ])
    lines = [
        "# DS02 regression portfolio and full-rate DS03 comparison", "",
        f"Evaluated {locked['candidate_count']} single-model or ensemble configurations.",
        "Base methods span penalized and robust regression, kernel regression, nearest",
        "neighbors, bagged trees, and boosting. Nested engine holdouts on DS02 produced",
        "the residual predictions. Weak members were pruned using engine-averaged error",
        "and near-failure constraints. DS03 did not enter screening, fitting or ranking.",
        "DS03 is a previously examined benchmark, so the comparison is retrospective.", "",
        f"Surviving members: {', '.join(locked['members_retained'])}.",
        f"Locked choice: {bundle['spec']}.", "",
        "| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.model} | {row.r2:.5f} | {row.rmse:.3f} | {row.near_mae:.3f} | "
                     f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} |")
    lines.append("")
    for label,d in cohorts:
        if label!="dev":
            lo,hi = bootstrap_by_engine(d.assign(incumbent=d.bounded, earlier=d.selected))
            lines.append(f"- {label} paired 95% engine-bootstrap RMSE change [{lo:+.3f}, {hi:+.3f}] flights.")
    lines.extend(["", "A severe late error exceeds true RUL by more than 10 flights at true RUL ≤30.",
                  "The new rule can raise forecasts only up to 10 flights, preserving the severe-error bound.",
                  "The saved incumbent model is the comparator."])
    result.to_csv(out/"ds03_metrics.csv", index=False)
    frame.to_csv(out/"ds03_predictions.csv", index=False)
    (out/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(result[["cohort","model","r2","rmse","near_mae","severe_late","severe_early"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit","score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        (fit if args.stage == "fit" else score)(args.output)
