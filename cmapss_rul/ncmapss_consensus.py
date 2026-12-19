"""Select a constrained physics consensus on DS02 and replay on full-rate DS03."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .data import KEYS, TARGET
from .ncmapss_earlier import PREVIOUS, bootstrap_by_engine
from .ncmapss_ensemble import features
from .ncmapss_fullrate import OUTPUT as FULL
from .ncmapss_tune import BOUNDED_OUTPUT, align, measures

OUT = FULL.with_name("ds02_consensus_ds03")


def forecast(frame, rule):
    signal, weight, mode, limit = rule
    point = frame.bounded.to_numpy()
    if mode == "none":
        return point.copy()
    profile = frame.profile_nowcast.to_numpy()
    fast = frame.fast_exponential.to_numpy()
    raw = {
        "profile": profile, "fast": fast, "consensus": 0.5 * (profile + fast),
        "conservative_consensus": np.maximum(profile, fast),
        "linear_consensus": np.median(np.stack([frame.linear, profile, fast]), axis=0),
    }[signal]
    delta = np.clip(raw - point, -limit, limit)
    if mode == "low":
        delta = np.where(point < 10, delta, 0)
    if mode == "low+high":
        delta = np.where((point < 10) | (point >= 50), delta, 0)
    if mode == "high":
        delta = np.where(point >= 50, delta, 0)
    return np.clip(point + weight * delta, 0, np.maximum(point, 10))


def main(output):
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads((BOUNDED_OUTPUT / "selection.json").read_text(encoding="utf-8"))
    dev = pd.read_csv(PREVIOUS / "development_predictions.csv")
    if len(dev) != 446 or dev.engine_id.nunique() != 6:
        raise ValueError("Expected six DS02 held-engine trajectories")
    train = align(features(dev, lock), dev)
    baseline = measures(train, "bounded")
    grid = [("bounded", 0, "none", 0), *product(
        ("profile", "fast", "consensus", "conservative_consensus", "linear_consensus"),
        (0.25, 0.5, 0.75), ("low", "low+high", "high", "all"), (2, 5, 8),
    )]
    rows = []
    for rule in grid:
        d = train.assign(point=forecast(train, rule))
        scores = measures(d, "point")
        per_engine = d.assign(difference=(d.point-d[TARGET])**2-(d.bounded-d[TARGET])**2)
        engine_delta = per_engine.groupby("engine_id").difference.mean()
        allowed = (scores["severe_early"] <= baseline["severe_early"]
                   and scores["severe_late"] <= baseline["severe_late"]
                   and scores["near_mae"] <= baseline["near_mae"]
                   and scores["early_30_flight_warning"] <= baseline["early_30_flight_warning"] + 2)
        rows.append({"rule": rule, "eligible": allowed, "engine_balanced_mse_change": engine_delta.mean(),
                     "worst_engine_mse_change": engine_delta.max(), **scores})
    ranked = pd.DataFrame(rows).sort_values(["engine_balanced_mse_change", "worst_engine_mse_change"],
                                           kind="stable")
    selection = ranked[ranked.eligible].iloc[0].rule
    output.mkdir(parents=True)
    (output/"selection.json").write_text(json.dumps({"rule": selection, "engines": sorted(map(int,dev.engine_id.unique()))},
                                                    indent=2), encoding="utf-8")
    ranked.to_csv(output/"ds02_candidates.csv", index=False)
    print("Locked DS02 consensus", selection, flush=True)

    source = pd.read_csv(FULL/"predictions.csv")
    result = align(features(source, lock), source)
    result["selected"] = forecast(result, selection)
    saved = pd.read_csv(BOUNDED_OUTPUT/"predictions.csv")[KEYS+["tuned"]]
    result = result.merge(saved,on=KEYS,validate="one_to_one")
    np.testing.assert_allclose(result.bounded,result.tuned,atol=1e-8,rtol=0)
    if len(result)!=1101 or result.query("nasa_split == 'test'").engine_id.nunique()!=6:
        raise ValueError("Unexpected transfer cohort")
    if not result.selected.between(0,np.maximum(result.bounded,10)).all():
        raise ValueError("Forecast bound violated")
    cohorts = [("all",result),*result.groupby("nasa_split")]
    summary = pd.DataFrame([
        {"cohort": group, "model": model, **measures(d,model)}
        for group,d in cohorts for model in ("bounded","selected")])
    result.to_csv(output/"ds03_predictions.csv",index=False)
    summary.to_csv(output/"ds03_metrics.csv",index=False)
    lines = ["# DS02 physics-consensus comparison", "",
             f"Selected rule: {selection}.", "",
             "Candidates use the same frozen DS02 gas-path forecast. They vary physics",
             "signals, correction amounts, and RUL bands. Grouped DS02 development",
             "selection ranks eligible rules by average per-engine squared error.",
             "The original bounded forecast remains in the candidate set.", "",
             "| Cohort | Model | R² | RMSE | Near MAE | Severe late | Severe early |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary.itertuples(index=False):
        lines.append(f"| {row.cohort} | {row.model} | {row.r2:.5f} | {row.rmse:.3f} | {row.near_mae:.3f} | "
                     f"{row.severe_late}/{row.near_flights} | {row.severe_early}/{row.near_flights} |")
    lines.extend(["", "The rule was frozen before scoring. DS03 is a retrospective benchmark."])
    for group,d in cohorts:
        if group != "dev":
            lo,hi=bootstrap_by_engine(d.assign(incumbent=d.bounded,earlier=d.selected))
            lines.append(f"- {group} paired engine-bootstrap 95% interval for RMSE change [{lo:+.3f}, {hi:+.3f}] flights.")
    (output/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(summary[["cohort","model","r2","rmse","near_mae","severe_late"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    main(parser.parse_args().output)
