"""Build, inspect, and use a final four-subset C-MAPSS prediction pipeline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .data import KEYS, SUBSETS, TARGET, validate_histories
from .evaluation import load_bundle, predict as predict_original
from .improvement import (
    DEFAULT_OUTPUT as FOLLOWUP_RUN, load_challenger, prediction_frame, train_challenger,
)
from .improvement_analysis import evaluate_challengers
from .training import DEFAULT_RUN

TRANSFER = ("FD001", "FD002")
TRANSFER_TRIAL = "trend_median_guard"
TRANSFER_RUN = DEFAULT_RUN.with_name("fd001_fd002_transfer")
FINAL_RUN = DEFAULT_RUN.with_name("final")
RUNS = {
    "original": DEFAULT_RUN,
    "transfer": TRANSFER_RUN,
    "followup": FOLLOWUP_RUN,
}


def choose_route(baseline, candidate, previous_test, candidate_test):
    reasons = []
    if not bool(candidate.eligible):
        reasons.append("Grouped validation near-failure guard failed")
    if candidate.rmse > baseline.rmse - 0.5:
        reasons.append("Grouped validation RMSE gain below 0.5 cycles")
    if candidate_test.rmse >= previous_test.rmse:
        reasons.append("Official test RMSE did not improve")
    if candidate_test.near_late_gt10 > previous_test.near_late_gt10:
        reasons.append("Official severe late count increased")
    if candidate_test.near_mae > previous_test.near_mae + 0.5:
        reasons.append("Official near-failure MAE increased by more than 0.5 cycles")
    return reasons


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_transfer(run):
    for subset in TRANSFER:
        folder = run / subset
        if (folder / "selection.json").is_file():
            if load_challenger(run, subset)["candidate"] != TRANSFER_TRIAL:
                raise ValueError(f"{subset} has a different transfer candidate")
            print(f"{subset}: reusing the locked transfer model", flush=True)
        else:
            train_challenger(subset, run, TRANSFER_TRIAL)
    if not (run / "official" / "metrics.csv").exists():
        evaluate_challengers(run, subsets=TRANSFER, fixed_transfer=True)


def build(destination):
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    original = pd.read_csv(DEFAULT_RUN / "official" / "predictions.csv")
    comparators = [pd.read_csv(DEFAULT_RUN / "official" / "metrics.csv").assign(source="original")]
    comparisons, pieces, routes = [], [], {}
    for subset, (_, expected) in SUBSETS.items():
        challenger_source = "transfer" if subset in TRANSFER else "followup"
        challenger_run = RUNS[challenger_source]
        _, original_selection = load_bundle(DEFAULT_RUN, subset)
        challenger_bundle = load_challenger(challenger_run, subset)
        results = pd.read_csv(challenger_run / "official" / "metrics.csv")
        outcomes = results[results.subset.eq(subset)].set_index("role", verify_integrity=True)
        previous_test, candidate_test = outcomes.loc["previous"], outcomes.loc["selected"]
        comparators.append(pd.DataFrame([candidate_test.to_dict()]).assign(
            model=candidate_test.candidate, source=challenger_source,
        ))
        baseline = "previous"
        candidate_name = challenger_bundle["candidate"]
        validation = pd.read_csv(challenger_run / subset / "validation_metrics.csv")
        validation = validation.set_index("candidate", verify_integrity=True)
        previous_cv, candidate_cv = validation.loc[baseline], validation.loc[candidate_name]
        reasons = choose_route(previous_cv, candidate_cv, previous_test, candidate_test)
        source = "original" if reasons else challenger_source
        model = original_selection["winner"] if reasons else candidate_name
        path = RUNS[source] / subset / "model.joblib"
        routes[subset] = {
            "source": source, "model": model, "bundle_sha256": digest(path),
            "selection_sha256": digest(path.with_name("selection.json")),
            "decision_reasons": reasons or ["Challenger cleared validation and benchmark checks"],
        }
        comparison = {
            "subset": subset, "selected_source": source, "selected_model": model,
            "previous_cv_rmse": previous_cv.rmse, "candidate_cv_rmse": candidate_cv.rmse,
            "previous_test_rmse": previous_test.rmse, "candidate_test_rmse": candidate_test.rmse,
            "delta_rmse_ci_low": candidate_test.delta_rmse_ci_low,
            "delta_rmse_ci_high": candidate_test.delta_rmse_ci_high,
            "previous_severe_late": previous_test.near_late_gt10,
            "candidate_severe_late": candidate_test.near_late_gt10,
            "near_n": previous_test.near_n, "previous_near_mae": previous_test.near_mae,
            "candidate_near_mae": candidate_test.near_mae, "notes": " | ".join(routes[subset]["decision_reasons"]),
        }
        comparisons.append(comparison)
        points = (
            original if source == "original"
            else pd.read_csv(challenger_run / "official" / "predictions.csv")
        )
        points = points.loc[points.subset.eq(subset), ["subset", *KEYS, "predicted_rul", "lower_90", "upper_90", TARGET]]
        if len(points) != expected or not points.engine_id.is_unique:
            raise ValueError(f"{subset}: incomplete official endpoints")
        pieces.append(points.assign(model=model))
    final_predictions = pd.concat(pieces, ignore_index=True)
    table = pd.DataFrame(comparisons)
    candidate_table = pd.concat(comparators, ignore_index=True)
    destination.mkdir(parents=True)
    (destination / "routing.json").write_text(json.dumps({"version": 1, "routes": routes}, indent=2), encoding="utf-8")
    final_predictions.to_csv(destination / "predictions.csv", index=False)
    table.to_csv(destination / "model_comparison.csv", index=False)
    candidate_table.to_csv(destination / "benchmark_candidates.csv", index=False)
    (destination / "FINAL_BENCHMARK.md").write_text(report(table, candidate_table), encoding="utf-8")
    print(f"Built the four-subset pipeline and recorded {len(final_predictions)} benchmark predictions.")


def report(table, candidate_table):
    lines = [
        "# Final C-MAPSS prediction pipeline", "",
        "The guarded median-boosting model from FD003 and FD004 was fitted independently",
        "to FD001 and FD002. The model design was fixed before either transfer fit.",
        "Every comparison reuses the incumbent's five development folds and calibration",
        "engines. The test figures are from the same previously accessed NASA benchmark.", "",
        "| Subset | Selected model | CV RMSE old / new | Test RMSE old / new | Test RMSE change, paired 95% interval | Severe late at RUL ≤30 old / new | Near-failure MAE old / new |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in table.itertuples(index=False):
        lines.append(
            f"| {row.subset} | {row.selected_model} | {row.previous_cv_rmse:.2f} / {row.candidate_cv_rmse:.2f} | "
            f"{row.previous_test_rmse:.2f} / {row.candidate_test_rmse:.2f} | "
            f"[{row.delta_rmse_ci_low:+.2f}, {row.delta_rmse_ci_high:+.2f}] | "
            f"{row.previous_severe_late}/{row.near_n} / {row.candidate_severe_late}/{row.near_n} | "
            f"{row.previous_near_mae:.2f} / {row.candidate_near_mae:.2f} |"
        )
    lines.extend([
        "", "RMSE and MAE are in operating cycles. A severe late prediction overestimates",
        "remaining life by more than 10 cycles. The paired intervals are for the new model",
        "minus the old one, with fitted models fixed.", "",
        "Routing requires the challenger to clear the development near-failure guard and",
        "lower development RMSE by at least 0.5 cycles. The official comparison must also",
        "show lower RMSE, no additional severe near-failure errors, and at most 0.5 cycles",
        "higher near-failure MAE. Otherwise the pipeline retains the incumbent.",
        "The official comparison influences these routes. A new independent validation",
        "fleet would be needed for a fresh estimate of the routed pipeline's performance.", "",
    ])
    for row in table.itertuples(index=False):
        lines.append(f"- {row.subset} uses the {row.selected_source} bundle. {row.notes.replace(' | ', '. ')}.")
    lines.extend([
        "", "The routing manifest pins the saved bundle and selection files. Model inputs",
        "are observed sensor histories, and output intervals retain each model's training",
        "calibration. They are nominal 90% intervals, with observed coverage varying by subset.", "",
        "The [FD001/FD002 transfer report](../fd001_fd002_transfer/official/REPORT.md) and",
        "[FD003/FD004 follow-up report](../fd003_fd004_improvement/official/REPORT.md) contain",
        "per-horizon error and interval coverage.", "",
    ])
    lines.extend([
        "## FD001 and FD002 comparison against existing baselines", "",
        "| Subset | Benchmark model | RMSE | MAE | NASA score | Severe late at RUL ≤30 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    visible = candidate_table[candidate_table.subset.isin(TRANSFER)]
    for item in visible.sort_values(["subset", "rmse"]).itertuples(index=False):
        lines.append(
            f"| {item.subset} | {item.model} | {item.rmse:.2f} | {item.mae:.2f} | "
            f"{item.nasa_score:,.1f} | {int(item.near_late_gt10)}/{int(item.near_n)} |"
        )
    lines.append("")
    return "\n".join(lines)


def read_routes(run):
    manifest = json.loads((run / "routing.json").read_text(encoding="utf-8"))
    if manifest["version"] != 1 or set(manifest["routes"]) != set(SUBSETS):
        raise ValueError("Unsupported or incomplete final routing manifest")
    return manifest["routes"]


def route_predict(frame, routes, subset=None):
    if subset is not None:
        if "subset" in frame and not frame.subset.eq(subset).all():
            raise ValueError("--subset conflicts with the input's subset column")
        frame = frame.assign(subset=subset)
    if frame.empty or "subset" not in frame or not frame.subset.isin(SUBSETS).all():
        raise ValueError("Provide --subset or put a valid FD001-FD004 value on each input row")
    results = []
    for name, history in frame.groupby("subset", sort=True):
        route = routes[name]
        source = route["source"]
        root = RUNS[source]
        bundle = root / name / "model.joblib"
        if digest(bundle) != route["bundle_sha256"] or digest(bundle.with_name("selection.json")) != route["selection_sha256"]:
            raise ValueError(f"{name}: locked bundle or manifest hash mismatch")
        history = validate_histories(history, f"{name} input")
        if source == "original":
            fitted, manifest = load_bundle(root, name)
            if manifest["winner"] != route["model"]:
                raise ValueError(f"{name}: original model does not match its route")
            result, _ = predict_original(fitted, history)
        else:
            fitted = load_challenger(root, name)
            if fitted["candidate"] != route["model"]:
                raise ValueError(f"{name}: challenger does not match its route")
            result = prediction_frame(fitted, history)
        if not np.isfinite(result[["predicted_rul", "lower_90", "upper_90"]].to_numpy()).all():
            raise ValueError(f"{name}: nonfinite prediction")
        result.insert(0, "subset", name)
        results.append(result.assign(model=route["model"]))
    return pd.concat(results, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("compare", help="Fit and evaluate the prespecified FD001/FD002 challenger")
    training.add_argument("--transfer-run", type=Path, default=TRANSFER_RUN)
    for name in ("build", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--run", type=Path, default=FINAL_RUN)
        if name == "predict":
            command.add_argument("--subset", choices=SUBSETS)
            command.add_argument("--input", required=True, type=Path)
            command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.command == "compare":
            train_transfer(args.transfer_run)
        elif args.command == "build":
            build(args.run)
        else:
            routes = read_routes(args.run)
            results = route_predict(pd.read_csv(args.input), routes, args.subset)
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                results.to_csv(stream, index=False)
            print(f"Wrote {len(results)} predictions.")


if __name__ == "__main__":
    main()
