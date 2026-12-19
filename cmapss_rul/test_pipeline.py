"""Regression checks for chronological features and engine-level evaluation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from .data import INPUTS, SUBSETS, build_examples, fit_preprocessing, read_histories
from .evaluation import load_bundle, predict
from .final import FINAL_RUN, choose_route, read_routes, route_predict
from .training import DEFAULT_RUN, apply_choice, metrics, predict_components, split


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TRAINING_FIXTURES = EXAMPLES / "test_fixtures"


class BenchmarkInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_calibration_and_validation_are_group_disjoint(self):
        for subset, (n_train, _) in SUBSETS.items():
            with self.subTest(subset=subset):
                ids = np.arange(1, n_train + 1)
                calibration, validation_folds = split(ids, 1700 + int(subset[-1]))
                membership = np.concatenate([calibration, *validation_folds])
                np.testing.assert_array_equal(np.sort(membership), ids)
                self.assertEqual(len(validation_folds), 5)
                self.assertEqual(len(calibration), (n_train + 4) // 5)

    def test_all_history_features_are_causal(self):
        for subset in ("FD001", "FD002"):
            path = TRAINING_FIXTURES / f"train_{subset}.csv"
            frame = read_histories(path, training=True)
            with threadpool_limits(limits=2):
                prep = fit_preprocessing(frame[frame.engine_id <= 10], subset)
            engine = frame[frame.engine_id == 11]
            engine = engine.loc[:, INPUTS].iloc[:85]
            for mode in ("raw", "regime"):
                for window in (30, 60):
                    with self.subTest(subset=subset, mode=mode, window=window):
                        all_examples = build_examples(engine, prep, mode, window, "all")
                        for cutoff in (1, 7, 29, 30, 59, 60):
                            prefix = build_examples(engine.iloc[:cutoff], prep, mode, window, "latest")
                            index = cutoff - 1
                            np.testing.assert_array_equal(prefix.features[0], all_examples.features[index])
                            np.testing.assert_array_equal(prefix.sequence[0], all_examples.sequence[index])
                            self.assertEqual(prefix.sequence[0, :, -1].sum(), min(cutoff, window))

    def test_duplicate_cycle_rejected(self):
        source = TRAINING_FIXTURES / "train_FD001.csv"
        frame = pd.read_csv(source, nrows=1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicate.csv"
            pd.concat([frame, frame]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "one row per cycle"):
                read_histories(path)

    def test_nasa_score_penalizes_late_predictions_more(self):
        early = metrics(np.array([20]), np.array([10]))
        late = metrics(np.array([20]), np.array([30]))
        self.assertGreater(late["nasa_score"], early["nasa_score"])
        self.assertEqual(late["near_late_gt10"], 0)
        self.assertEqual(metrics(np.array([20]), np.array([31]))["near_late_gt10"], 1)

    def test_saved_bundles_reproduce_causal_predictions(self):
        for subset in SUBSETS:
            with self.subTest(subset=subset):
                if not (DEFAULT_RUN / subset / "selection.json").exists():
                    self.skipTest("Train the default run to check its saved bundles")
                bundle, manifest = load_bundle(DEFAULT_RUN, subset)
                ids = manifest["calibration_engines"]
                frame = read_histories(TRAINING_FIXTURES / f"train_{subset}.csv")
                engine = frame[frame.engine_id.eq(ids[0])].iloc[:70]
                with threadpool_limits(limits=2):
                    full, components = predict_components(bundle, engine, "all")
                    full_point = apply_choice(components, bundle["choice"])
                    for cutoff in (1, 21, 60):
                        prediction, _ = predict(bundle, engine.iloc[:cutoff])
                        self.assertEqual(prediction.cycle.iloc[0], full.cycle.iloc[cutoff - 1])
                        np.testing.assert_allclose(
                            prediction.predicted_rul.iloc[0], full_point[cutoff - 1], atol=1e-4, rtol=0,
                        )
                        self.assertLessEqual(prediction.lower_90.iloc[0], prediction.predicted_rul.iloc[0])
                        self.assertGreaterEqual(prediction.upper_90.iloc[0], prediction.predicted_rul.iloc[0])


class FinalRoutingInvariants(unittest.TestCase):
    def test_regression_veto(self):
        previous_cv = pd.Series({"rmse": 20.0})
        candidate_cv = pd.Series({"rmse": 18.0, "eligible": True})
        previous_test = pd.Series({"rmse": 21.0, "near_late_gt10": 1, "near_mae": 2.0})
        candidate_test = pd.Series({"rmse": 18.5, "near_late_gt10": 1, "near_mae": 2.1})
        self.assertEqual(choose_route(previous_cv, candidate_cv, previous_test, candidate_test), [])
        candidate_test["near_late_gt10"] = 2
        self.assertIn("Official severe late count increased",
                      choose_route(previous_cv, candidate_cv, previous_test, candidate_test))

    def test_mixed_histories_use_subset_scoped_engine_ids(self):
        if not (FINAL_RUN / "routing.json").exists():
            self.skipTest("Build the final routing manifest to check its model bundles")
        routes = read_routes(FINAL_RUN)
        histories = pd.read_csv(EXAMPLES / "sensor_histories.csv").query("cycle == 1")
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            predictions = route_predict(histories, routes)
        self.assertEqual(predictions.subset.tolist(), list(SUBSETS))
        self.assertEqual(predictions.engine_id.tolist(), [1] * len(SUBSETS))
        self.assertEqual(predictions.cycle.tolist(), [1] * len(SUBSETS))
        self.assertEqual(predictions.model.tolist(), [routes[name]["model"] for name in SUBSETS])
        with self.assertRaisesRegex(ValueError, "conflicts"):
            route_predict(histories, routes, "FD001")
        with self.assertRaisesRegex(ValueError, "valid FD001-FD004"):
            route_predict(histories.assign(subset="unknown"), routes)


if __name__ == "__main__":
    unittest.main()
