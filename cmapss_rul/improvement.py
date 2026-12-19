"""Engine-grouped FD003/FD004 challenger study and prediction entry point."""
import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .data import DEFAULT_DATA, KEYS, SETTINGS, SENSORS, SUBSETS, TARGET, endpoint_indices, fit_preprocessing, nearest, read_histories
from .evaluation import load_bundle
from .training import DEFAULT_RUN, apply_choice, metrics, predict_components

SUBSETS_TO_IMPROVE = ("FD003", "FD004")
DEFAULT_OUTPUT = DEFAULT_RUN.with_name("fd003_fd004_improvement")
TRAIN_SEED = 23
OPTIONS = {
    "trend_mean": ("mean", None, 0.0),
    "trend_median": ("median", None, 0.0),
    "trend_softcap": ("mean", 165, 0.0),
    "trend_trees": ("extra", None, 0.0),
    "trend_blend": ("blend", None, 0.0),
    "trend_blend_guard": ("blend", None, 0.65),
    "trend_softcap_guard": ("mean", 165, 0.65),
    "trend_median_guard": ("median", None, 0.65),
}


def moment(recent):
    """Causal level, scatter and trend over a nonempty trailing window."""
    x = np.arange(len(recent), dtype=float)
    x -= x.mean()
    slope = x @ recent / max(x @ x, 1)
    return recent.mean(axis=0), recent.std(axis=0), slope


def trend_examples(frame, prep, role, *, settings_columns=SETTINGS, sensor_columns=SENSORS):
    records, rows = [], []
    for engine_id, history in frame.groupby("engine_id", sort=True):
        settings = history[list(settings_columns)].to_numpy()
        settings = (settings - prep["setting_center"]) / prep["setting_scale"]
        regimes = nearest(settings, prep["centers"])
        sensors = history[list(sensor_columns)].to_numpy()
        signal = np.clip(
            (sensors - prep["regime_center"][regimes]) / prep["regime_scale"][regimes], -12, 12,
        )
        targets = history[TARGET].to_numpy() if TARGET in history else np.full(len(signal), np.nan)
        for index in endpoint_indices(len(signal), int(engine_id), role, TRAIN_SEED):
            prefix = signal[:index + 1]
            early = prefix[:15].mean(axis=0)
            recent10 = prefix[-10:]
            mean10 = recent10.mean(axis=0)
            mean30, sd30, slope30 = moment(prefix[-30:])
            mean75, _, slope75 = moment(prefix[-75:])
            same = prefix[regimes[:index + 1] == regimes[index]]
            same_recent = same[-12:].mean(axis=0)
            same_early = same[:5].mean(axis=0)
            global_mean = prefix.mean(axis=0)
            records.append((engine_id, index + 1, targets[index]))
            rows.append(np.concatenate((
                [(index + 1) / 200, np.log1p(len(same))], settings[index], prefix[-1],
                mean10, mean30, mean75, sd30, slope30, slope75,
                mean10 - early, mean30 - global_mean, same_recent, same_recent - same_early,
            )))
    return pd.DataFrame(records, columns=KEYS + [TARGET]), np.asarray(rows, dtype=np.float32)


def booster(loss="squared_error", leaves=13):
    return HistGradientBoostingRegressor(
        max_iter=180, learning_rate=0.07, max_leaf_nodes=leaves,
        min_samples_leaf=19, l2_regularization=8, early_stopping=False,
        loss=loss, random_state=42,
    )


def fit_estimators(features, y, needed=None):
    available = {"mean", "median", "softcap", "extra", "gate", "late"}
    needed = available if needed is None else needed
    weight = np.where(y > 190, 0.55, 1)
    estimators = {}
    if "mean" in needed:
        estimators["mean"] = booster().fit(features, y, sample_weight=weight)
    if "median" in needed:
        estimators["median"] = booster("absolute_error").fit(features, y, sample_weight=weight)
    if "softcap" in needed:
        estimators["softcap"] = booster().fit(features, np.minimum(y, 165))
    if "extra" in needed:
        estimators["extra"] = ExtraTreesRegressor(
            n_estimators=160, min_samples_leaf=5, max_features=0.55, n_jobs=2, random_state=42,
        ).fit(features, y, sample_weight=weight)
    if "gate" in needed:
        estimators["gate"] = HistGradientBoostingClassifier(
            max_iter=130, learning_rate=0.07, max_leaf_nodes=9, min_samples_leaf=22,
            l2_regularization=8, early_stopping=False, random_state=42,
        ).fit(features, y <= 45)
        close = y <= 65
        estimators["late"] = booster("absolute_error", leaves=9).fit(features[close], y[close])
    return estimators


def parts_for(name):
    kind, cap, guard = OPTIONS[name]
    parts = {"mean", "extra"} if kind == "blend" else {"softcap" if cap else kind}
    if guard:
        parts |= {"gate", "late"}
    return parts


def candidate_points(estimators, features, names):
    needed = set().union(*(parts_for(name) for name in names))
    pieces = {
        key: estimators[key].predict(features) for key in needed if key != "gate"
    }
    if "gate" in needed:
        probability = estimators["gate"].predict_proba(features)[:, 1]
        gate = np.clip((probability - 0.30) / 0.55, 0, 1)
    result = {}
    for name in names:
        kind, cap, guard = OPTIONS[name]
        if kind == "blend":
            point = 0.5 * (pieces["mean"] + pieces["extra"])
        else:
            point = pieces["softcap" if cap else kind]
        if guard:
            # The specialist only pulls predictions down at sufficiently high near-failure probability.
            point = point - guard * gate * np.maximum(0, point - pieces["late"])
        result[name] = np.maximum(point, 0.0)
    return result


def score(y, prediction):
    result = metrics(y, prediction)
    error = prediction - y
    near = y <= 30
    result["bias"] = float(error.mean())
    result["near_bias"] = float(error[near].mean()) if near.any() else np.nan
    result["near_early_gt10"] = int((error[near] < -10).sum())
    return result


def choose(oof, challenger_names=OPTIONS):
    truth = oof[TARGET].to_numpy()
    candidates = ["previous", *challenger_names]
    results = pd.DataFrame([{"candidate": name, **score(truth, oof[name].to_numpy())} for name in candidates])
    results = results.set_index("candidate")
    baseline = results.loc["previous"]
    allowed = (
        results.near_late_rate.le(baseline.near_late_rate)
        & results.near_mae.le(baseline.near_mae + 0.5)
        & results.near_early_gt10.le(baseline.near_early_gt10 + 2)
    )
    best_rmse = results.loc[allowed, "rmse"].min()
    finalist = results[allowed & results.rmse.le(best_rmse + 0.50)]
    winner = finalist.sort_values(["near_late_gt10", "nasa_score", "rmse"]).index[0]
    results["eligible"] = allowed
    results["selected"] = results.index == winner
    return winner, results.reset_index().sort_values("rmse")


def train_challenger(subset, output, fixed_candidate=None):
    prior_bundle, manifest = load_bundle(DEFAULT_RUN, subset)
    source = DEFAULT_DATA / f"train_{subset}.csv"
    data = read_histories(source, training=True, expected=SUBSETS[subset][0])
    calibration_ids = set(manifest["calibration_engines"])
    calibration = data[data.engine_id.isin(calibration_ids)]
    development = data[~data.engine_id.isin(calibration_ids)]
    names = (fixed_candidate,) if fixed_candidate else tuple(OPTIONS)
    parts = []
    needed = set().union(*(parts_for(name) for name in names))
    for fold, validation_ids in enumerate(manifest["validation_folds"], 1):
        train = development[~development.engine_id.isin(validation_ids)]
        validation = development[development.engine_id.isin(validation_ids)]
        assert not set(train.engine_id) & set(validation.engine_id)
        prep = fit_preprocessing(train, subset)
        train_points, features = trend_examples(train, prep, "train")
        validation_points, validation_features = trend_examples(validation, prep, "validation")
        estimators = fit_estimators(features, train_points[TARGET].to_numpy(), needed)
        points = candidate_points(estimators, validation_features, names)
        parts.append(validation_points.assign(fold=fold, **points))
        print(f"{subset} challenger fold {fold}/5", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    previous = pd.read_csv(DEFAULT_RUN / subset / "validation_predictions.csv")
    previous["previous"] = apply_choice(previous, prior_bundle["choice"])
    keys = KEYS + [TARGET, "fold"]
    oof = oof.merge(previous[keys + ["previous"]], on=keys, how="left", validate="one_to_one")
    assert len(oof) == len(previous) and oof.previous.notna().all()
    winner, results = choose(oof, names)
    if fixed_candidate:
        # Score this prespecified transfer candidate even if the incumbent wins validation.
        winner = fixed_candidate

    bundle = {"candidate": winner, "subset": subset}
    if winner == "previous":
        bundle["previous"] = prior_bundle
    else:
        prep = fit_preprocessing(development, subset)
        examples, features = trend_examples(development, prep, "train")
        estimators = fit_estimators(features, examples[TARGET].to_numpy(), parts_for(winner))
        bundle.update(prep=prep, estimators=estimators)
    points, prediction = forecast(bundle, calibration, "calibration")
    residuals = np.abs(points[TARGET].to_numpy() - prediction)
    rank = math.ceil(0.90 * (len(residuals) + 1))
    bundle["radius"] = float(np.sort(residuals)[rank - 1])
    folder = output / subset
    folder.mkdir(parents=True, exist_ok=False)
    joblib.dump(bundle, folder / "model.joblib", compress=3)
    restored = joblib.load(folder / "model.joblib")
    _, check = forecast(restored, calibration, "calibration")
    np.testing.assert_allclose(prediction, check, atol=1e-5, rtol=0)
    oof.to_csv(folder / "validation_predictions.csv", index=False)
    results.assign(fitted=results.candidate.eq(winner)).to_csv(folder / "validation_metrics.csv", index=False)
    points.assign(predicted_rul=prediction, absolute_error=residuals).to_csv(
        folder / "calibration_predictions.csv", index=False,
    )
    (folder / "selection.json").write_text(
        json.dumps({"subset": subset, "candidate": winner, "interval_radius": bundle["radius"]}, indent=2),
        encoding="utf-8",
    )
    print(f"{subset} challenger locked: {winner}, interval radius={bundle['radius']:.2f}", flush=True)


def forecast(bundle, frame, role):
    if bundle["candidate"] == "previous":
        previous = bundle["previous"]
        rows, component = predict_components(previous, frame, role)
        return rows, apply_choice(component, previous["choice"])
    points, features = trend_examples(frame, bundle["prep"], role)
    name = bundle["candidate"]
    return points, candidate_points(bundle["estimators"], features, [name])[name]


def load_challenger(output, subset):
    folder = output / subset
    manifest = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    bundle = joblib.load(folder / "model.joblib")
    if manifest["candidate"] != bundle["candidate"] or manifest["subset"] != subset or bundle["subset"] != subset:
        raise ValueError(f"Invalid challenger bundle for {subset}")
    return bundle


def prediction_frame(bundle, frame):
    points, estimate = forecast(bundle, frame, "latest")
    radius = bundle["radius"]
    return points[KEYS].assign(
        predicted_rul=estimate,
        lower_90=np.maximum(0, estimate - radius),
        upper_90=estimate + radius,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate", "predict"))
    parser.add_argument("--run", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--subset", choices=SUBSETS_TO_IMPROVE)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.command == "train":
            for subset in ((args.subset,) if args.subset else SUBSETS_TO_IMPROVE):
                if (args.run / subset).exists():
                    parser.error(f"{subset} already exists in {args.run}")
                train_challenger(subset, args.run)
        elif args.command == "evaluate":
            from .improvement_analysis import evaluate_challengers
            evaluate_challengers(args.run)
        else:
            if not (args.subset and args.input and args.output):
                parser.error("predict requires --subset, --input, and --output")
            bundle = load_challenger(args.run, args.subset)
            predictions = prediction_frame(bundle, read_histories(args.input))
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                predictions.to_csv(stream, index=False)
            print(f"Wrote {len(predictions)} engine predictions.")


if __name__ == "__main__":
    main()
