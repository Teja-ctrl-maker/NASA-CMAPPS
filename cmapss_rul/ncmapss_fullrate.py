"""Replay the locked DS02 model, then infer on NASA's original full-rate DS03."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import KEYS, TARGET
from .fetch_ncmapss import URL
from .ncmapss import DEFAULT_OUTPUT, flight_bounds, verify_origin
from .ncmapss_earlier import OUTPUT as EARLIER, OLD_SPEC, bootstrap_by_engine, score, summarize
from .ncmapss_exposure import exposure_estimators
from .ncmapss_hybrid import SOURCE, adjust
from .ncmapss_physics import RAW, calibrate_damage, fit_inverse, forecast_damage, load_flights, predict_inverse

OUTPUT = DEFAULT_OUTPUT / "full_rate_ds03"
FILE = RAW.with_name("N-CMAPSS_DS03-012.h5")
BUNDLE = "frozen_ds02.joblib"
SPLITS = ("dev", "test")


def write_json(path, values):
    path.write_text(json.dumps(values, indent=2), encoding="utf-8")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def estimates(bundle, keys, telemetry, durations):
    measured_state = predict_inverse(bundle["inverse"], telemetry)
    damage = forecast_damage(bundle["damage"], keys, measured_state)
    exposure = exposure_estimators(bundle["exposure"], durations)
    frame = keys.join(damage).merge(exposure, on=KEYS, validate="one_to_one")
    if len(frame) != len(keys):
        raise ValueError("Missing inference components")
    frame["exposure"] = adjust(frame.duration_kernel_narrow.to_numpy(), 3)
    return frame


def freeze(root):
    if (root / BUNDLE).exists() or (root / "freeze.json").exists():
        raise FileExistsError("Frozen bundle already exists")
    lock_path = EARLIER / "selection.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if tuple(lock["prior_spec"]) != OLD_SPEC:
        raise ValueError("The incumbent rule differs from the earlier run")
    flights = pd.read_csv(SOURCE / "flight_summary.csv")
    labels = flights[KEYS + [TARGET]]
    dev, train_x, latent = load_flights(RAW, "dev", labels=True)
    dev = dev.merge(labels, on=KEYS, validate="one_to_one")
    if dev.engine_id.nunique() != 6 or len(dev) != 446:
        raise ValueError("The earlier model used six DS02 development engines")
    bundle = {
        "inverse": fit_inverse(train_x, latent),
        "damage": calibrate_damage(dev, latent),
        "exposure": dev[KEYS].merge(flights[KEYS + ["samples"]], on=KEYS, validate="one_to_one"),
        "earlier_spec": tuple(lock["earlier_spec"]),
        "prior_spec": OLD_SPEC,
    }
    test, test_x, _ = load_flights(RAW, "test", labels=False)
    duration = test.merge(flights[KEYS + ["samples"]], on=KEYS, validate="one_to_one")
    reconstructed = estimates(bundle, test, test_x, duration)
    reconstructed = reconstructed.merge(labels, on=KEYS, validate="one_to_one")
    replay, _, _ = score(reconstructed, bundle["earlier_spec"], "DS02 replay")
    prior = pd.read_csv(EARLIER / "ds02_predictions.csv")
    paired = replay.merge(prior, on=KEYS, validate="one_to_one", suffixes=("", "_prior"))
    if len(paired) != len(prior) or len(paired) != 202:
        raise ValueError("Original DS02 replay is incomplete")
    maximum_difference = 0.0
    for column in ("exposure", "incumbent", "earlier", TARGET):
        delta = (paired[column] - paired[f"{column}_prior"]).abs().max()
        maximum_difference = max(maximum_difference, float(delta))
        np.testing.assert_allclose(paired[column], paired[f"{column}_prior"], atol=1e-6, rtol=0)
    root.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, root / BUNDLE, compress=3)
    write_json(root / "freeze.json", {
        "bundle_sha256": digest(root / BUNDLE),
        "earlier_selection_sha256": digest(lock_path),
        "earlier_spec": bundle["earlier_spec"], "prior_spec": OLD_SPEC,
        "calibration": "Deterministic materialization from the six original DS02 development engines only",
        "replay_flights": len(paired), "replay_max_absolute_difference": maximum_difference,
    })
    print(f"Froze DS02 bundle. Maximum difference from 202 existing DS02 predictions: {maximum_difference:.3g} flights.")


def metadata(path, labels=False):
    records = []
    with h5py.File(path, "r") as source:
        for split in SPLITS:
            a = source[f"A_{split}"]
            if labels:
                y = source[f"Y_{split}"]
                if len(y) != len(a):
                    raise ValueError("DS03 label and metadata sample counts differ")
            for start, stop in flight_bounds(a, 0, 1):
                info = a[start, :2]
                if not np.isfinite(info).all() or np.any(info < 1) or np.any(info % 1):
                    raise ValueError("Invalid DS03 engine/cycle metadata")
                engine, cycle = (int(i) for i in info)
                row = [3000 + engine, cycle, split, stop - start]
                if labels:
                    value = int(y[start, 0])
                    if value < 0 or not np.all(y[start:stop] == value):
                        raise ValueError("Inconsistent NASA flight RUL")
                    row.append(value)
                records.append(row)
    cols = KEYS + ["nasa_split", "samples"] + ([TARGET] if labels else [])
    frame = pd.DataFrame(records, columns=cols).sort_values(KEYS, ignore_index=True)
    if not frame.cycle.eq(frame.groupby("engine_id").cumcount() + 1).all():
        raise ValueError("Full-rate DS03 engine flight series is incomplete")
    if labels and not frame[TARGET].eq(frame.groupby("engine_id").cycle.transform("max") - frame.cycle).all():
        raise ValueError("NASA flight labels disagree with run-to-failure cycle")
    return frame


def fullrate(root, source):
    if (root / "predictions.csv").exists():
        raise FileExistsError(root / "predictions.csv")
    locked = json.loads((root / "freeze.json").read_text(encoding="utf-8"))
    if digest(root / BUNDLE) != locked["bundle_sha256"]:
        raise ValueError("Frozen model hash mismatch")
    bundle = joblib.load(root / BUNDLE)
    if list(bundle["earlier_spec"]) != locked["earlier_spec"] or bundle["prior_spec"] != OLD_SPEC:
        raise ValueError("Unexpected bundle rules")
    origin = verify_origin(source)
    if origin["source"] != URL or Path(origin["member"]).name != FILE.name or not origin.get("crc32"):
        raise ValueError("Expected the CRC-verified member of NASA's official archive")
    duration = metadata(source)
    estimates_by_split = []
    for split in SPLITS:
        ids, observations, _ = load_flights(source, split, labels=False, engine_offset=3000)
        order = ids.sort_values(KEYS).index.to_numpy()
        ids = ids.iloc[order].reset_index(drop=True)
        frame = estimates(bundle, ids, observations[order], duration[duration.nasa_split.eq(split)])
        estimates_by_split.append(frame.assign(nasa_split=split))
        print(f"Scored {ids.engine_id.nunique()} DS03 {split} engines using frozen parameters.", flush=True)
    truth = metadata(source, labels=True)
    evaluated = pd.concat(estimates_by_split, ignore_index=True).merge(
        truth, on=KEYS + ["nasa_split"], validate="one_to_one",
    )
    compact = pd.read_csv(EARLIER / "ds03_predictions.csv")
    check = evaluated.merge(compact[KEYS + [TARGET]], on=KEYS, validate="one_to_one", suffixes=("", "_compact"))
    assert len(check) == len(compact) == len(evaluated) == 1101 and evaluated.engine_id.nunique() == 15
    np.testing.assert_array_equal(check[TARGET], check[f"{TARGET}_compact"])
    prediction, metrics, by_engine = score(evaluated, bundle["earlier_spec"], "DS03 full rate")
    subset_rows = []
    for split, group in prediction.groupby("nasa_split", sort=False):
        for model in ("exposure", "incumbent", "earlier"):
            subset_rows.append({"nasa_split": split, "model": model, **summarize(group, model)})
    split_metrics = pd.DataFrame(subset_rows)
    details = {
        "nasa_member": origin, "engines": 15, "flights": 1101,
        "source_1hz_rows": int(truth.samples.sum()),
        "rmse_delta_95_paired_engine_bootstrap": bootstrap_by_engine(prediction),
        "frozen_bundle_sha256": digest(root / BUNDLE),
    }
    if details["frozen_bundle_sha256"] != locked["bundle_sha256"]:
        raise ValueError("Frozen model changed while scoring")
    prediction.to_csv(root / "predictions.csv", index=False)
    metrics.to_csv(root / "metrics.csv", index=False)
    by_engine.to_csv(root / "metrics_by_engine.csv", index=False)
    split_metrics.to_csv(root / "metrics_by_nasa_split.csv", index=False)
    write_json(root / "provenance.json", details)
    report(root, locked, details, metrics, by_engine, split_metrics)
    print(metrics[["model", "rmse", "mae", "near_mae", "severe_late", "early_window_late_gt10",
                   "severe_early", "missed_30_flight_warning", "early_30_flight_warning"]].to_string(index=False))


def report(root, locked, details, metrics, by_engine, split_metrics):
    old = metrics[metrics.model.eq("incumbent")].iloc[0]
    new = metrics[metrics.model.eq("earlier")].iloc[0]
    engine = by_engine.pivot(index="engine", columns="model", values="rmse")
    delta = engine.earlier - engine.incumbent
    lo, hi = details["rmse_delta_95_paired_engine_bootstrap"]
    lines = [
        "# Full-rate NASA DS03 transfer", "",
        f"The earlier rule changed RMSE from {old.rmse:.2f} to {new.rmse:.2f} flights.",
        f"Severe near-failure overestimates changed from {int(old.severe_late)} to",
        f"{int(new.severe_late)} across {int(new.near_flights)} near-failure forecasts.", "",
        f"NASA's original HDF5 member contains {details['source_1hz_rows']:,} 1 Hz samples,",
        f"{details['flights']:,} flights, and {details['engines']} engines. The existing",
        "feature extractor used the full-rate source to select 64 samples from the upper",
        "altitude quartile of each completed flight. Both rules received identical inputs.", "",
        "The previous study stored predictions and a selected rule. I materialized the",
        "same frozen model from the original six DS02 development engines and reproduced",
        f"all {locked['replay_flights']} saved DS02 predictions within",
        f"{locked['replay_max_absolute_difference']:.3g} flights before reading DS03.",
        "DS03 was used for inference and scoring only. The bundle hash stayed fixed.", "",
        "| Model | RMSE | MAE | MAE at RUL ≤30 | Severe late at RUL ≤30 | Severe late at RUL 21–30 | Severe early at RUL ≤30 | Missed 30-flight warnings | Premature 30-flight warnings |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics.itertuples(index=False):
        lines.append(
            f"| {row.model} | {row.rmse:.2f} | {row.mae:.2f} | {row.near_mae:.2f} | "
            f"{row.severe_late}/{row.near_flights} | {row.early_window_late_gt10}/{row.early_window_n} | "
            f"{row.severe_early}/{row.near_flights} | {row.missed_30_flight_warning} | "
            f"{row.early_30_flight_warning} |"
        )
    lines.extend([
        "", "Severe late means a forecast more than 10 flights above true RUL.",
        "The same absolute threshold in the opposite direction defines severe early.",
        f"Paired 95% engine-bootstrap interval for new minus old RMSE was [{lo:+.2f}, {hi:+.2f}] flights.",
        f"Per-engine RMSE improved on {int((delta < -1e-9).sum())}, increased on",
        f"{int((delta > 1e-9).sum())}, and was unchanged on {int((delta.abs() <= 1e-9).sum())}.",
        "Flights are correlated within the 15 independent simulated engine histories.", "",
        "| Original NASA DS03 partition | Engines | Flights | Incumbent RMSE | Earlier RMSE | Incumbent severe late | Earlier severe late |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for split, group in split_metrics.groupby("nasa_split", sort=False):
        a, b = (group[group.model.eq(model)].iloc[0] for model in ("incumbent", "earlier"))
        lines.append(
            f"| {split} | {int(b.engines)} | {int(b.flights)} | {a.rmse:.2f} | {b.rmse:.2f} | "
            f"{int(a.severe_late)}/{int(a.near_flights)} | {int(b.severe_late)}/{int(b.near_flights)} |"
        )
    lines.extend([
        "", "Both NASA DS03 partitions are external to the DS02 fit.",
        "The dev/test partition labels are reported for transparency only. These are",
        "the same engines that were used in the earlier decimated DS03 comparison.", "",
        "Run the evaluation from AIML with python -m cmapss_rul.ncmapss_fullrate evaluate.",
        "To save a replay, copy the frozen bundle and freeze.json to a fresh folder and",
        "pass that folder to --output. The scoring command does not fit model parameters.", "",
        "[NASA original archive listing](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) · [Dataset paper](https://www.mdpi.com/2306-5729/6/1/5)", "",
    ])
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=FILE)
    arguments = parser.parse_args()
    with threadpool_limits(limits=2):
        if arguments.stage == "freeze":
            freeze(arguments.output)
        else:
            fullrate(arguments.output, arguments.source)
