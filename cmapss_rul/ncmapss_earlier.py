"""Assess an earlier sensor-damage trigger on DS02 and transfer it to DS03."""
import argparse
import hashlib
import pickletools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET

from .ncmapss import DEFAULT_OUTPUT, metrics
from .ncmapss_physics import DEST as PREVIOUS, RAW, candidates as old_candidates, components, gas_path, load_flights
from .ncmapss_hybrid import SOURCE

OUTPUT = DEFAULT_OUTPUT / "earlier_physics"
COMPACT = DEFAULT_OUTPUT / "source/DS03_compact_source.pkl"
COMPACT_REVISION = "b915997ff8d571f4e9d091954d6556835f212ded"
COMPACT_DIGEST = "c091077acba202e7b2bfc30226aa177db32f6a5333f0a41d15a40a70a586b5a0"
SCENARIO = ["alt", "Mach", "TRA", "T2"]
MEASURED = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
OLD_SPEC = ("exponential", 0.08, 1.0)
MODELS = ["exposure", "incumbent", "earlier"]
BAND_LIMITS = (21, 30)


def early_components(frame):
    frames = []
    for _, group in frame.groupby("engine_id", sort=True):
        part = group.sort_values("cycle").copy()
        d = part.damage.to_numpy()
        profile = part.profile.to_numpy()
        lookback = np.minimum(6, np.arange(len(part)))
        recent_index = np.arange(len(part)) - lookback
        early_index = np.maximum(0, recent_index - 6)
        # A short log-growth window can react to sustained acceleration faster than the previous 14-flight rate.
        log_d = np.log(np.maximum(d, 0.025))
        short = (log_d - log_d[recent_index]) / np.maximum(1, lookback)
        previous = (log_d[recent_index] - log_d[early_index]) / np.maximum(1, recent_index - early_index)
        short_rate = np.clip(0.75 * short + 0.25 * previous, 0.03, 0.16)
        fast = np.maximum(0, -np.log(np.maximum(d, 0.025)) / short_rate)
        profile_slope = np.maximum(0, (profile[recent_index] - profile) / np.maximum(1, lookback))
        nowcast = np.maximum(0, profile - 1.5 * profile_slope)
        part["short_rate"] = short
        part["damage_growth"] = d - d[recent_index]
        part["fast_exponential"] = fast
        part["profile_nowcast"] = nowcast
        part["agreement_cap"] = np.maximum(fast, nowcast)
        part["incumbent"] = old_candidates(part)[OLD_SPEC]
        frames.append(part)
    return pd.concat(frames).sort_values(KEYS, ignore_index=True)


def predict(frame, spec):
    name, trigger, ramp, weight = spec
    reference = frame.incumbent.to_numpy()
    cap = frame[name].to_numpy()
    # Require a sustained increase in the inferred cumulative damage before tightening the forecast.
    growth = frame.damage_growth.to_numpy()
    rates = frame.short_rate.to_numpy()
    confidence = np.clip((frame.damage.to_numpy() - trigger) / ramp, 0, 1)
    confidence *= (growth >= 0.012) & (rates >= 0.02)
    return reference - weight * confidence * np.maximum(0, reference - cap)


def summarize(frame, key):
    numbers = metrics(frame, key)
    band = frame[TARGET].between(*BAND_LIMITS)
    error = frame[key] - frame[TARGET]
    numbers.update({
        "early_window_n": int(band.sum()),
        "early_window_late_gt10": int((band & error.gt(10)).sum()),
        "early_window_mae": float(error[band].abs().mean()),
    })
    return numbers


def select(development):
    base = summarize(development, "incumbent")
    rows = []
    for mode in ("fast_exponential", "profile_nowcast", "agreement_cap"):
        for trigger in (0.025, 0.06, 0.10):
            for ramp in (0.05, 0.10):
                for weight in (0.5, 1.0):
                    spec = (mode, trigger, ramp, weight)
                    score = summarize(development.assign(earlier=predict(development, spec)), "earlier")
                    allowed = (
                        score["rmse"] <= base["rmse"] and score["near_mae"] <= base["near_mae"]
                        and score["severe_early"] <= base["severe_early"] + 2
                        and score["severe_late"] <= base["severe_late"]
                        and score["early_30_flight_warning"] <= base["early_30_flight_warning"] + 4
                    )
                    rows.append({"spec": spec, "eligible": allowed, **score})
    candidates = pd.DataFrame(rows)
    eligible = candidates[candidates.eligible]
    found = not eligible.empty
    winner_pool = eligible if found else candidates
    # Optimize the requested early warning window subject to the overall development checks.
    winner = winner_pool.sort_values(
        ["early_window_late_gt10", "early_window_mae", "rmse", "early_30_flight_warning"]
    ).iloc[0]
    candidates["selected"] = candidates.spec.map(lambda row: row == winner.spec)
    candidates = pd.concat([
        pd.DataFrame([{"spec": "incumbent", "eligible": True, "selected": False, **base}]), candidates,
    ], ignore_index=True)
    return winner.spec, found, candidates


def score(frame, spec, dataset):
    processed = early_components(frame)
    processed["earlier"] = predict(processed, spec)
    reports = []
    for key in MODELS:
        reports.append({"dataset": dataset, "model": key, **summarize(processed, key)})
    by_engine = pd.DataFrame([
        {"dataset": dataset, "engine": int(unit), "model": key, **summarize(group, key)}
        for unit, group in processed.groupby("engine_id")
        for key in ("incumbent", "earlier")
    ])
    if not np.isfinite(processed[MODELS].to_numpy()).all():
        raise ValueError("Nonfinite forecast")
    return processed, pd.DataFrame(reports), by_engine


def ds02(output):
    if output.exists():
        raise FileExistsError(output)
    dev = early_components(pd.read_csv(PREVIOUS / "development_predictions.csv"))
    spec, eligible, development = select(dev)
    held_out = pd.read_csv(PREVIOUS / "predictions_and_diagnostic_states.csv")
    result, metrics, by_engine = score(held_out, spec, "DS02")
    np.testing.assert_allclose(result.incumbent, result.physics_challenger, rtol=0, atol=1e-7)
    output.mkdir(parents=True)
    (output / "selection.json").write_text(json.dumps({
        "earlier_spec": spec, "development_eligible": eligible,
        "trained_on": "Six DS02 development engines", "prior_spec": OLD_SPEC,
    }, indent=2), encoding="utf-8")
    development.to_csv(output / "development_metrics.csv", index=False)
    metrics.to_csv(output / "ds02_metrics.csv", index=False)
    result.to_csv(output / "ds02_predictions.csv", index=False)
    by_engine.to_csv(output / "ds02_by_engine.csv", index=False)
    print("Locked earlier trigger:", spec, "eligible:", eligible, flush=True)
    print(metrics[["model", "rmse", "near_mae", "severe_late", "early_window_late_gt10",
                   "severe_early", "early_30_flight_warning"]].to_string(index=False))
    print(by_engine[["engine","model","rmse","early_window_late_gt10"]].to_string(index=False))


def compact_ds03(path):
    """Read typed data buffers directly. The pickle is never executed or unpickled."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != COMPACT_DIGEST:
        raise ValueError("Compact DS03 source digest mismatch")
    ops = list(pickletools.genops(data))
    buffers = [value for op, value, _ in ops if op.name == "BYTEARRAY8"]
    text = [value for op, value, _ in ops if op.name == "SHORT_BINUNICODE"]
    columns = ["unit", "cycle", "Fc", "hs", *MEASURED, *SCENARIO, "RUL"]
    offset = text.index("unit")
    if text[offset:offset + 23] != columns or len(buffers) != 3:
        raise ValueError("Unexpected compact frame layout")
    count = 633875
    if [len(b) for b in buffers] != [count * 8, count * 22 * 2, count * 8]:
        raise ValueError("Unexpected compact buffer size")
    telemetry = np.frombuffer(buffers[1], dtype="<f2").reshape(22, count)
    y = np.frombuffer(buffers[2], dtype="<f8")
    # The publisher's converter added 10 to DS03 unit numbers, which range from 1 to 15.
    mask = (telemetry[0] >= 11) & (telemetry[0] <= 25)
    table = pd.DataFrame(telemetry[:, mask].T.astype(np.float64), columns=columns[:-1])
    table["RUL"] = y[mask]
    if not np.isfinite(table.to_numpy()).all() or sorted(table.unit.unique()) != list(range(11, 26)):
        raise ValueError("Invalid DS03 rows or engine IDs")
    return table


def external_examples(table):
    records, measures = [], []
    for (tag, cycle), flight in table.groupby(["unit", "cycle"], sort=True):
        if flight.RUL.nunique() != 1:
            raise ValueError("RUL is not invariant within a sampled flight")
        w, x = flight[SCENARIO].to_numpy(), flight[MEASURED].to_numpy()
        upper = np.flatnonzero(w[:, 0] >= np.quantile(w[:, 0], 0.75))
        points = upper[np.linspace(0, len(upper) - 1, 64, dtype=int)]
        measures.append(gas_path(w[points], x[points], SCENARIO, MEASURED))
        records.append((3000 + int(tag) - 10, int(cycle), int(flight.RUL.iloc[0]), 100 * len(flight)))
    flights = pd.DataFrame(records, columns=KEYS + [TARGET, "samples"])
    if not flights.cycle.eq(flights.groupby("engine_id").cumcount() + 1).all():
        raise ValueError("Compact data is missing a recorded flight")
    if not flights[TARGET].eq(flights.groupby("engine_id").cycle.transform("max") - flights.cycle).all():
        raise ValueError("Compact DS03 labels do not align with flight endpoints")
    return flights, np.asarray(measures)


def bootstrap_by_engine(frame):
    rows = []
    for _, g in frame.groupby("engine_id"):
        a = (g.incumbent - g[TARGET]).to_numpy()
        b = (g.earlier - g[TARGET]).to_numpy()
        rows.append((np.sum(a**2), np.sum(b**2), len(g)))
    values = np.asarray(rows)
    rng = np.random.default_rng(2611)
    indices = rng.integers(len(values), size=(5000, len(values)))
    sums = values[indices].sum(axis=1)
    difference = np.sqrt(sums[:, 1] / sums[:, 2]) - np.sqrt(sums[:, 0] / sums[:, 2])
    return np.quantile(difference, [0.025, 0.975]).tolist()


def ds03(output, compact):
    if (output / "ds03_metrics.csv").exists():
        raise FileExistsError(output / "ds03_metrics.csv")
    locked = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    spec = tuple(locked["earlier_spec"])
    dev, train_x, true_states = load_flights(RAW, "dev", labels=True)
    ds02_flights = pd.read_csv(SOURCE / "flight_summary.csv")
    dev = dev.merge(ds02_flights[KEYS + [TARGET]], on=KEYS, validate="one_to_one")
    flights, test_x = external_examples(compact_ds03(compact))
    test = flights[KEYS]
    result, _ = components(dev, train_x, true_states, test, test_x, pd.concat([ds02_flights, flights]))
    # Target is joined only after the gas-path and exposure components have been calculated.
    result = result.merge(flights, on=KEYS, validate="one_to_one")
    prediction, metrics, by_engine = score(result, spec, "DS03")
    prediction.to_csv(output / "ds03_predictions.csv", index=False)
    metrics.to_csv(output / "ds03_metrics.csv", index=False)
    by_engine.to_csv(output / "ds03_by_engine.csv", index=False)
    (output / "ds03_provenance.json").write_text(json.dumps({
        "source": f"https://github.com/alovberg/tiny-N-CMAPSS/tree/{COMPACT_REVISION}",
        "sha256": COMPACT_DIGEST, "units": 15, "flights": len(flights),
        "telemetry": "Every 100th sample within each engine, stored at half precision",
        "duration_proxy": "Retained sample count times 100 for each completed flight",
        "training": "DS02 development only; no DS03 fit or tuning",
        "paired_rmse_delta_engine_bootstrap_95": bootstrap_by_engine(prediction),
    }, indent=2), encoding="utf-8")
    print(metrics[["dataset", "model", "rmse", "near_mae", "severe_late", "early_window_late_gt10",
                   "severe_early", "early_30_flight_warning"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--compact", type=Path, default=COMPACT)
    parser.add_argument("--external", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.external:
            ds03(args.output, args.compact)
        else:
            ds02(args.output)
