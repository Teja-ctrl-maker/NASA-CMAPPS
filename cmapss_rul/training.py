"""Model selection and calibration using NASA training engines only."""
import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .data import DEFAULT_DATA, SUBSETS, build_examples, fit_preprocessing, read_histories
from .models import Candidate, fit, infer

DEFAULT_RUN = Path(__file__).resolve().parent / "runs" / "benchmark"
FORMAT_VERSION = 1


def candidates(subset):
    options = [Candidate(kind) for kind in ("age", "ridge", "forest", "boosted")]
    options += [Candidate(kind, window=size) for kind in ("lstm", "tcn") for size in (30, 60)]
    options += [Candidate(kind, cap=125) for kind in ("boosted", "lstm", "tcn")]
    if subset in {"FD002", "FD004"}:
        options += [Candidate(kind, mode="raw") for kind in ("boosted", "lstm", "tcn")]
    return options


def metrics(y, prediction):
    y = np.asarray(y)
    error = prediction - y
    close = y <= 30
    return {
        "n": len(y),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.abs(error).mean()),
        "nasa_score": float(np.expm1(np.where(error > 0, error / 10, -error / 13)).sum()),
        "near_n": int(close.sum()),
        "near_mae": float(np.abs(error[close]).mean()) if close.any() else None,
        "near_late_gt10": int((error[close] > 10).sum()),
        "near_late_rate": float((error[close] > 10).mean()) if close.any() else None,
    }


def split(ids, seed):
    shuffled = np.random.default_rng(seed).permutation(ids)
    n_cal = math.ceil(len(ids) * 0.2)
    return shuffled[:n_cal], np.array_split(shuffled[n_cal:], 5)


def make_examples(frame, prep, option, role):
    return build_examples(
        frame, prep, option.mode, option.window, role, sequences=option.neural,
    )


def predict_components(bundle, histories, role="latest"):
    predictions, endpoint = {}, None
    for candidate, fitted in bundle["models"]:
        examples = make_examples(histories, bundle["prep"], candidate, role)
        if endpoint is None:
            endpoint = examples.frame
        elif not endpoint.equals(examples.frame):
            raise AssertionError("Model components disagree on endpoint keys")
        predictions[candidate.name] = infer(candidate, fitted, examples)
    if not all(np.isfinite(values).all() for values in predictions.values()):
        raise ValueError("A model returned nonfinite predictions")
    return endpoint, predictions


def apply_choice(predictions, choice):
    return sum(predictions[name] * weight for name, weight in choice.items())


def selection(oof, options):
    truth = oof.rul_cycles.to_numpy()
    singles = {option.name: {option.name: 1.0} for option in options}
    scores = {key: metrics(truth, oof[key].to_numpy()) for key in singles}
    boosted = min(
        (option.name for option in options if option.kind == "boosted" and option.cap is None),
        key=lambda name: (scores[name]["rmse"], scores[name]["nasa_score"], name),
    )
    limit = scores[boosted]["near_late_rate"] + 0.02
    usable = [option.name for option in options if option.cap is None]
    eligible = [name for name in usable if scores[name]["near_late_rate"] <= limit]
    configs = dict(singles)
    for option in options:
        if not option.neural or option.cap is not None:
            continue
        for tree_fraction in (0.25, 0.50, 0.75):
            name = f"blend({boosted},{option.name},{tree_fraction:g})"
            choice = {boosted: tree_fraction, option.name: 1 - tree_fraction}
            configs[name] = choice
            scores[name] = metrics(truth, apply_choice(oof, choice).to_numpy())
            if scores[name]["near_late_rate"] <= limit:
                eligible.append(name)

    def choose(names):
        best_rmse = min(scores[name]["rmse"] for name in names)
        shortlist = [name for name in names if scores[name]["rmse"] <= best_rmse + 0.5]
        return min(shortlist, key=lambda name: (scores[name]["nasa_score"], scores[name]["rmse"], name))

    single = choose([name for name in eligible if name in singles])
    winner = choose(eligible)
    if winner not in singles:
        improvement = scores[single]["rmse"] - scores[winner]["rmse"]
        if improvement < 0.5 and scores[winner]["nasa_score"] >= scores[single]["nasa_score"]:
            winner = single
    table = pd.DataFrame([
        {"candidate": name, **score, "eligible": name in eligible, "selected": name == winner}
        for name, score in scores.items()
    ]).sort_values("rmse")
    comparisons = {"boosted": singles[boosted], "best_single": singles[single]}
    comparisons.update({kind: singles[f"{kind}:regime:30:raw"] for kind in ("age", "ridge", "forest")})
    return winner, configs[winner], comparisons, table


def train_subset(data, run, subset):
    subset_dir = run / subset
    if subset_dir.exists() and any(item.name != "model.tmp" for item in subset_dir.iterdir()):
        raise FileExistsError(f"{subset_dir} already exists. Use an unused run directory.")
    source = data / f"train_{subset}.csv"
    frame = read_histories(source, training=True, expected=SUBSETS[subset][0])
    cal_ids, folds = split(frame.engine_id.unique(), 1700 + int(subset[-1]))
    development = frame[~frame.engine_id.isin(cal_ids)]
    calibration = frame[frame.engine_id.isin(cal_ids)]
    options = candidates(subset)
    pieces = []
    for fold, validation_ids in enumerate(folds, 1):
        train = development[~development.engine_id.isin(validation_ids)]
        validation = development[development.engine_id.isin(validation_ids)]
        assert not set(train.engine_id) & set(validation.engine_id)
        assert not set(train.engine_id) & set(cal_ids)
        prep = fit_preprocessing(train, subset)
        lifetimes = train.groupby("engine_id").cycle.max().to_numpy()
        examples_cache = {}
        for option in options:
            key = (option.mode, option.window, option.neural)
            if key not in examples_cache:
                examples_cache[key] = (
                    make_examples(train, prep, option, "train"),
                    make_examples(validation, prep, option, "validation"),
                )
            train_examples, valid_examples = examples_cache[key]
            fitted = fit(option, train_examples, lifetimes, 300 + fold)
            if option == options[0]:
                result = valid_examples.frame.assign(fold=fold)
            else:
                pd.testing.assert_frame_equal(result[valid_examples.frame.columns], valid_examples.frame)
            result[option.name] = infer(option, fitted, valid_examples)
        pieces.append(result)
        print(f"{subset} fold {fold}/5", flush=True)

    oof = pd.concat(pieces, ignore_index=True)
    assert oof.groupby("engine_id").fold.nunique().eq(1).all()
    assert set(oof.engine_id) == set(development.engine_id)
    winner, choice, comparisons, table = selection(oof, options)
    required = set(choice)
    for baseline in comparisons.values():
        required.update(baseline)
    prep = fit_preprocessing(development, subset)
    lifetimes = development.groupby("engine_id").cycle.max().to_numpy()
    models = []
    for option in options:
        if option.name in required:
            examples = make_examples(development, prep, option, "train")
            models.append((option, fit(option, examples, lifetimes, 9801)))

    bundle = {
        "version": FORMAT_VERSION, "subset": subset, "prep": prep, "models": models,
        "choice": choice, "comparisons": comparisons,
    }
    cal_frame, cal_components = predict_components(bundle, calibration, "calibration")
    point = apply_choice(cal_components, choice)
    residuals = np.abs(point - cal_frame.rul_cycles.to_numpy())
    rank = math.ceil(0.90 * (len(residuals) + 1))
    bundle["interval_radius"] = float(np.sort(residuals)[rank - 1])
    manifest = {
        "version": FORMAT_VERSION, "subset": subset, "winner": winner, "choice": choice,
        "comparisons": comparisons, "candidates": [asdict(option) for option in options],
        "training_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "validation_folds": [ids.tolist() for ids in folds], "calibration_engines": cal_ids.tolist(),
        "calibration_rank": rank, "interval_radius": bundle["interval_radius"],
    }

    subset_dir.mkdir(parents=True, exist_ok=True)
    temporary = subset_dir / "model.tmp"
    joblib.dump(bundle, temporary, compress=3)
    restored = joblib.load(temporary)
    _, roundtrip = predict_components(restored, calibration, "calibration")
    np.testing.assert_allclose(point, apply_choice(roundtrip, choice), rtol=0, atol=1e-5)
    temporary.replace(subset_dir / "model.joblib")
    oof.to_csv(subset_dir / "validation_predictions.csv", index=False)
    table.to_csv(subset_dir / "validation_metrics.csv", index=False)
    cal_frame.assign(predicted_rul=point, absolute_error=residuals).to_csv(
        subset_dir / "calibration_predictions.csv", index=False,
    )
    (subset_dir / "selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{subset} locked {winner}, calibration radius {bundle['interval_radius']:.2f}", flush=True)


def run_training(data, run, subsets):
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for subset in subsets:
            train_subset(data, run, subset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--subset", choices=SUBSETS, action="append")
    args = parser.parse_args()
    run_training(args.data, args.run, args.subset or SUBSETS)
