"""Retrospective comparison on already-released FD003 and FD004 test endpoints."""
import numpy as np
import pandas as pd

from .data import BANDS, DEFAULT_DATA, KEYS, SETTINGS, SUBSETS, TARGET, nearest, read_histories
from .evaluation import interval_metrics, load_bundle, paired_rmse_delta, read_labels
from .improvement import SUBSETS_TO_IMPROVE, load_challenger, prediction_frame, score
from .training import DEFAULT_RUN


def get_regime_history(history, prep):
    values = history[SETTINGS].to_numpy()
    scaled = (values - prep["setting_center"]) / prep["setting_scale"]
    regime = nearest(scaled, prep["centers"])
    history = history[KEYS].assign(regime=regime)
    records = []
    for engine, group in history.groupby("engine_id"):
        recent = group.regime.to_numpy()[-30:]
        records.append({
            "engine_id": engine,
            "recent_regimes": len(np.unique(recent)),
            "recent_switch_fraction": float((recent[1:] != recent[:-1]).mean()) if len(recent) > 1 else 0.0,
        })
    return pd.DataFrame(records)


def grouped_diagnostics(frame):
    groups = {"all": frame, "history <=60": frame[frame.cycle <= 60],
              "history >60": frame[frame.cycle > 60]}
    for low, high in BANDS:
        name = f"RUL {low}-{high}" if high is not None else f"RUL >= {low}"
        groups[name] = frame[frame[TARGET].between(low, high if high is not None else np.inf)]
    if frame.recent_regimes.max() > 1:
        groups["recent switches <85%"] = frame[frame.recent_switch_fraction < 0.85]
        groups["recent switches >=85%"] = frame[frame.recent_switch_fraction >= 0.85]
    sse = ((frame.previous - frame[TARGET]) ** 2).sum()
    items = []
    for name, group in groups.items():
        if group.empty:
            continue
        y = group[TARGET].to_numpy()
        item = {
            "group": name,
            "previous_sse_share": float(((group.previous - y) ** 2).sum() / sse),
        }
        for tag, col in [("previous", "previous"), ("selected", "predicted_rul")]:
            values = score(y, group[col].to_numpy())
            item.update({f"{tag}_{key}": value for key, value in values.items()})
        item.update(interval_metrics(group))
        items.append(item)
    return pd.DataFrame(items)


def evaluate_challengers(output, subsets=SUBSETS_TO_IMPROVE, fixed_transfer=False):
    dest = output / "official"
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    locked = {subset: load_challenger(output, subset) for subset in subsets}
    original = pd.read_csv(DEFAULT_RUN / "official" / "predictions.csv")
    results, all_points, diagnostics = [], [], []
    for subset, winner in locked.items():
        count = SUBSETS[subset][1]
        history = read_histories(DEFAULT_DATA / f"test_{subset}.csv", expected=count)
        labels = read_labels(DEFAULT_DATA / f"RUL_{subset}.csv", count)
        old = original.loc[original.subset.eq(subset), KEYS + [TARGET, "predicted_rul", "lower_90", "upper_90"]]
        old = old.rename(columns={TARGET: "previous_label", "predicted_rul": "previous",
                                  "lower_90": "previous_lower_90", "upper_90": "previous_upper_90"})
        baseline, _ = load_bundle(DEFAULT_RUN, subset)
        points = prediction_frame(winner, history)
        points = points.merge(old, on=KEYS, validate="one_to_one").merge(labels, on="engine_id", validate="one_to_one")
        points = points.merge(get_regime_history(history, baseline["prep"]), on="engine_id", validate="one_to_one")
        assert len(points) == count and points[TARGET].eq(points.previous_label).all()
        points = points.drop(columns="previous_label")
        points.insert(0, "subset", subset)
        y = points[TARGET].to_numpy()
        previous = points.previous.to_numpy()
        chosen = points.predicted_rul.to_numpy()
        lower, upper = paired_rmse_delta(y, chosen, previous)
        near = y <= 30
        old_late = previous[near] - y[near] > 10
        new_late = chosen[near] - y[near] > 10
        original_interval = points.assign(lower_90=points.previous_lower_90, upper_90=points.previous_upper_90)
        for name, prediction, interval in [
            ("previous", previous, original_interval), (winner["candidate"], chosen, points)
        ]:
            role = "previous" if interval is original_interval else "selected"
            results.append({"subset": subset, "role": role, "candidate": name, **score(y, prediction),
                            **interval_metrics(interval),
                            "delta_rmse_ci_low": lower if role == "selected" else None,
                            "delta_rmse_ci_high": upper if role == "selected" else None,
                            "severe_late_fixed": int((old_late & ~new_late).sum()) if role == "selected" else None,
                            "severe_late_added": int((~old_late & new_late).sum()) if role == "selected" else None})
        all_points.append(points)
        diagnostics.append(grouped_diagnostics(points).assign(subset=subset))
    points = pd.concat(all_points, ignore_index=True)
    summary = pd.DataFrame(results)
    breakdown = pd.concat(diagnostics, ignore_index=True)
    dest.mkdir(parents=True)
    points.to_csv(dest / "predictions.csv", index=False)
    summary.to_csv(dest / "metrics.csv", index=False)
    breakdown.to_csv(dest / "error_breakdown.csv", index=False)
    report = make_report(output, summary, breakdown, subsets, fixed_transfer)
    (dest / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Scored {len(points)} endpoints. See official/REPORT.md in the run directory.")


def make_report(output, summary, breakdown, subsets, fixed_transfer):
    lines = [
        "# FD001 and FD002 model transfer" if fixed_transfer else "# FD003 and FD004 prediction improvement", "",
        "The original NASA test errors were available for diagnosis. The new model and all",
        "selection rules were locked by grouped training validation before the comparison.",
        "This is a retrospective comparison on the same benchmark engines. Its paired",
        "intervals reflect variability across those engines with the fitted models fixed.", "",
        "## Official test comparison", "",
        "| Subset | Model | RMSE | MAE | NASA score | Near-failure bias | >10 cycles late at RUL ≤30 | >10 cycles early at RUL ≤30 | Coverage | Mean interval width |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.subset} | {row.candidate} ({row.role}) | {row.rmse:.2f} | {row.mae:.2f} | "
            f"{row.nasa_score:,.1f} | {row.near_bias:+.2f} | {row.near_late_gt10}/{row.near_n} | "
            f"{row.near_early_gt10}/{row.near_n} | {row.coverage:.1%} | {row.mean_interval_width:.1f} |"
        )
    lines.extend(["", "Positive bias means the model estimates more remaining life than observed.", ""])
    for subset, group in summary.groupby("subset"):
        base, selected = list(group.itertuples(index=False))
        lines.append(
            f"- {subset} had an RMSE change of {selected.rmse - base.rmse:+.2f} cycles "
            f"(95% paired interval [{selected.delta_rmse_ci_low:+.2f}, {selected.delta_rmse_ci_high:+.2f}]). "
            f"Among engines with 30 cycles or less, {int(selected.severe_late_fixed)} previous severe late estimates "
            f"were corrected and {int(selected.severe_late_added)} new ones appeared."
        )
    lines.extend([
        "", "## Where the errors came from", "",
        "| Subset | Group | Engines | Share of original squared error | Original bias | Original RMSE | New RMSE |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in breakdown.itertuples(index=False):
        if row.group == "all":
            continue
        lines.append(
            f"| {row.subset} | {row.group} | {row.previous_n} | {row.previous_sse_share:.1%} | "
            f"{row.previous_bias:+.2f} | {row.previous_rmse:.2f} | {row.selected_rmse:.2f} |"
        )
    lines.extend([
        "", "History-length groups, RUL groups, and regime-switch groups overlap. Operating",
        "regime is estimated from the three settings using the original training-fitted",
        "clusters. Both subsets mix two simulated degradation modes and the released tables",
        "supply no per-engine fault-mode labels. The cohort errors can locate the failure",
        "patterns. They cannot assign individual errors to a fan or compressor fault.", "",
        "## Candidate selection", "",
        "Each candidate used only measurements observed up to the prediction cycle, including",
        "30- and 75-cycle sensor slopes, changes relative to early observations, and trends",
        "within the current operating regime. We compared mean and median boosting, extra",
        "trees, target damping at 165 cycles, and mixtures. The optional late-life expert",
        "reduces a point estimate only when its classifier identifies a high probability of",
        "45 or fewer cycles remaining. Every candidate was scored on uncapped labels.", "",
        "The selection rule used the original five development folds and required no increase",
        "in severe near-failure overestimates, at most 0.5 cycles increase in near-failure",
        "MAE, and at most two extra severe underestimates relative to the incumbent.",
        "Among configurations within 0.5 cycles of the best eligible RMSE, the rule favored",
        "fewer severe overestimates and a lower NASA score. The prior model could win.", "",
        "| Subset | Model | Grouped validation RMSE | Severe late at RUL ≤30 | Near-failure MAE |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for subset in subsets:
        table = pd.read_csv(output / subset / "validation_metrics.csv")
        shown = table if fixed_transfer else table[table.selected | table.candidate.eq("previous")]
        for row in shown.itertuples(index=False):
            lines.append(
                f"| {subset} | {row.candidate} | {row.rmse:.2f} | "
                f"{row.near_late_gt10}/{row.near_n} | {row.near_mae:.2f} |"
            )
    lines.extend([
        "", "Intervals were recalibrated on separate training engines using one randomly",
        "truncated endpoint per engine. Coverage and width are empirical on this test set.", "",
        "These results apply to the NASA simulation. [NASA dataset description](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)", "",
    ])
    if fixed_transfer:
        first = lines.index("Each candidate used only measurements observed up to the prediction cycle, including")
        last = next(i for i in range(first, len(lines)) if lines[i].startswith("| Subset"))
        lines[first:last] = [
            "The guarded median-boosting design from FD003 and FD004 was prespecified for",
            "the FD001 and FD002 transfer. Only its fitted parameters and calibration radius",
            "changed. Both models were compared on the original engine disjoint folds.",
            "The challenger was scored on the official endpoints regardless of the validation winner.", "",
        ]
    return "\n".join(lines)
