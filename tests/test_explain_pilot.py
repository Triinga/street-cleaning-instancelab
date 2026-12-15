import unittest

import numpy as np

from instancelab.analysis import AnalysisError, AnalysisFeature, FeatureTable, preprocess_for_pca
from instancelab.explain import (
    auc,
    feature_effects,
    fit_logistic,
    predict_by_network,
)
from instancelab.outcomes import (
    FAILED_PERFORMANCE,
    TIMEOUT,
    VALID,
    VERIFIED,
    REPORTED,
    RunOutcome,
    analyze_outcomes,
    relative_performance_matrix,
)
from instancelab.pilot import fit_pilot
from instancelab.targets import TargetMatrix

FEATURES = (
    AnalysisFeature("signal", "identity", "test"),
    AnalysisFeature("noise", "identity", "test"),
)


def make_table(rows):
    return FeatureTable(
        sources=tuple(f"{index}.txt" for index in range(len(rows))),
        feature_names=("signal", "noise"),
        values=tuple(rows),
    )


class AucTests(unittest.TestCase):
    def test_auc_extremes_and_ties(self):
        self.assertEqual(auc([3, 4, 1, 2], [True, True, False, False]), 1.0)
        self.assertEqual(auc([1, 2, 3, 4], [True, True, False, False]), 0.0)
        self.assertEqual(auc([1, 1], [True, False]), 0.5)
        self.assertIsNone(auc([1, 2], [True, True]))


class NetworkHoldoutTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        rows, labels, networks = [], [], []
        # Eight networks with three variants each; "good" depends on signal.
        for network in range(8):
            for variant in range(3):
                signal = network - 3.5 + 0.1 * variant
                rows.append((signal, float(rng.normal())))
                labels.append(signal > 0)
                networks.append(f"city{network}")
        self.table = make_table(rows)
        self.networks = networks
        self.matrix = TargetMatrix(
            "near_best",
            tuple(f"i{index}" for index in range(len(rows))),
            ("informed", "hopeless"),
            tuple((label, False if index % 12 else True) for index, label in enumerate(labels)),
        )

    def test_signal_is_found_on_held_out_networks(self):
        results = {r.algorithm: r for r in predict_by_network(
            self.table, self.matrix, self.networks, FEATURES
        )}
        informed = results["informed"]
        self.assertEqual(informed.status, "evaluated")
        self.assertEqual(informed.networks, 8)
        # Held-out networks next to the boundary are the hard ones.
        self.assertGreaterEqual(informed.balanced_accuracy, 0.8)
        self.assertEqual(informed.baseline_balanced_accuracy, 0.5)
        self.assertGreater(informed.improvement, 0.3)
        weights = dict(informed.weights)
        self.assertGreater(weights["signal"], abs(weights["noise"]))
        self.assertIn("signal (+)", informed.row()["strongest_features"])
        # Only two good instances: not modelled.
        self.assertEqual(results["hopeless"].status, "too few contrasting instances")

    def test_feature_effects_rank_the_signal(self):
        effects = {
            (e.feature, e.algorithm): e
            for e in feature_effects(self.table, self.matrix, FEATURES)
        }
        self.assertEqual(effects[("signal", "informed")].auc, 1.0)
        self.assertLess(abs(effects[("noise", "informed")].auc - 0.5), 0.3)

    def test_logistic_regression_separates_and_regularizes(self):
        x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        weak = fit_logistic(x, y, ridge=10.0)
        strong = fit_logistic(x, y, ridge=0.1)
        self.assertGreater(weak[1], 0)
        self.assertGreater(strong[1], weak[1])

    def test_misaligned_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            predict_by_network(self.table, self.matrix, self.networks[:-1], FEATURES)


class PilotTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(30, 3))
        self.table = FeatureTable(
            sources=tuple(f"{i}.txt" for i in range(30)),
            feature_names=("a", "b", "c"),
            values=tuple(tuple(float(v) for v in row) for row in x),
        )
        self.features = tuple(AnalysisFeature(n, "identity", "test") for n in ("a", "b", "c"))
        self.prepared = preprocess_for_pca(self.table, self.features)
        standardized = np.asarray(self.prepared.standardized_values)
        # Performance follows feature c, which has the least feature variance
        # weight in PCA terms once a and b are made to dominate below.
        self.performance = np.column_stack(
            (standardized[:, 2], -standardized[:, 2], np.full(30, 0.7))
        )

    def test_pilot_reconstructs_performance_and_drops_constant_columns(self):
        result = fit_pilot(
            self.prepared,
            self.performance,
            ("follows_c", "opposes_c", "constant"),
        )
        self.assertEqual(result.algorithms, ("follows_c", "opposes_c"))
        self.assertEqual(result.left_out_algorithms, ("constant",))
        self.assertGreater(result.quality.performance_r2, 0.99)
        self.assertEqual(len(result.coordinates), 30)
        again = result.project(self.table)
        for expected, actual in zip(result.coordinates, again):
            self.assertAlmostEqual(expected[0], actual[0])
            self.assertAlmostEqual(expected[1], actual[1])

    def test_pilot_beats_a_projection_that_ignores_performance(self):
        standardized = np.asarray(self.prepared.standardized_values)
        ignores_c = standardized[:, :2]
        result = fit_pilot(
            self.prepared,
            self.performance,
            ("follows_c", "opposes_c", "constant"),
            pca_coordinates=ignores_c,
        )
        self.assertLess(result.pca_quality.performance_r2, 0.5)
        self.assertGreater(result.quality.performance_r2, result.pca_quality.performance_r2)

    def test_rejects_shapes_and_constant_performance(self):
        with self.assertRaises(AnalysisError):
            fit_pilot(self.prepared, self.performance[:5], ("a", "b", "c"))
        with self.assertRaises(AnalysisError):
            fit_pilot(self.prepared, np.ones((30, 1)), ("flat",))


class RelativePerformanceMatrixTests(unittest.TestCase):
    def test_failures_become_zero_and_missing_columns_are_dropped(self):
        analysis = analyze_outcomes(
            ("a", "b"),
            (
                RunOutcome("a", "dp", VALID, VERIFIED, "t", score=0.8),
                RunOutcome("b", "dp", TIMEOUT, REPORTED, "t"),
                RunOutcome("a", "greedy", VALID, VERIFIED, "t", score=0.4),
                RunOutcome("b", "greedy", VALID, VERIFIED, "t", score=0.5),
                RunOutcome("a", "beam", VALID, VERIFIED, "t", score=0.8),
            ),
        )
        algorithms, rows, left_out = relative_performance_matrix(analysis)
        self.assertEqual(algorithms, ("dp", "greedy"))
        self.assertEqual(left_out, ("beam",))
        self.assertEqual(rows, ((1.0, 0.5), (FAILED_PERFORMANCE, 1.0)))


if __name__ == "__main__":
    unittest.main()
