import unittest

import numpy as np

from instancelab.analysis import AnalysisFeature, FeatureTable
from instancelab.recommend import (
    MODEL,
    TRACK_RECORD,
    evaluate_by_network,
    fit_recommender,
    recommend,
    recommend_held_out,
)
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


class RecommenderTests(unittest.TestCase):
    """'low' is good on negative signal, 'high' on positive signal."""

    def setUp(self):
        rng = np.random.default_rng(3)
        rows, labels, networks = [], [], []
        for network in range(8):
            for variant in range(3):
                signal = network - 3.5 + 0.1 * variant
                rows.append((signal, 0.1 * float(rng.normal())))
                # "rare" does not depend on the features: good on the first
                # variant, not good on the second, never run on the third.
                labels.append((signal < 0, signal > 0, None if variant == 2 else variant == 0))
                networks.append(f"city{network}")
        self.table = make_table(rows)
        self.networks = networks
        self.matrix = TargetMatrix(
            "near_best",
            tuple(f"i{index}" for index in range(len(rows))),
            ("low", "high", "rare"),
            tuple(labels),
        )

    def test_recommendation_follows_the_signal(self):
        recommender = fit_recommender(self.table, self.matrix, self.networks, FEATURES)
        high = recommend(recommender, make_table(((4.0, 0.0),)), FEATURES)
        low = recommend(recommender, make_table(((-4.0, 0.0),)), FEATURES)
        self.assertEqual(high.algorithm, "high")
        self.assertEqual(low.algorithm, "low")
        self.assertGreater(high.chances[0].probability, 0.8)
        self.assertEqual(high.chances[0].method, MODEL)

    def test_too_few_contrasting_instances_use_track_record(self):
        recommender = fit_recommender(self.table, self.matrix, self.networks, FEATURES)
        result = recommend(recommender, make_table(((0.0, 0.0),)), FEATURES)
        rare = next(chance for chance in result.chances if chance.algorithm == "rare")
        self.assertEqual(rare.method, MODEL)  # 8 good, 8 not good, 8 unknown
        self.assertEqual((rare.good, rare.decided), (8, 16))

        never = TargetMatrix(
            "near_best",
            self.matrix.instances,
            ("never",),
            tuple((False,) for _ in self.matrix.instances),
        )
        result = recommend(
            fit_recommender(self.table, never, self.networks, FEATURES),
            make_table(((0.0, 0.0),)),
            FEATURES,
        )
        self.assertEqual(result.chances[0].method, TRACK_RECORD)
        self.assertAlmostEqual(result.chances[0].probability, 1 / 26)

    def test_neighbours_are_the_closest_reference_instances(self):
        recommender = fit_recommender(self.table, self.matrix, self.networks, FEATURES)
        result = recommend(recommender, make_table(((3.6, 0.0),)), FEATURES)
        self.assertEqual(len(result.neighbours), 3)
        self.assertTrue(all(n.network in {"city6", "city7"} for n in result.neighbours))
        self.assertTrue(all("high" in n.good_algorithms for n in result.neighbours))
        distances = [n.distance for n in result.neighbours]
        self.assertEqual(distances, sorted(distances))
        self.assertEqual(len(result.rows()), 3)
        self.assertEqual(len(result.neighbour_rows()), 3)

    def test_far_away_instances_are_flagged(self):
        recommender = fit_recommender(self.table, self.matrix, self.networks, FEATURES)
        near = recommend(recommender, make_table(((1.0, 0.0),)), FEATURES)
        far = recommend(recommender, make_table(((40.0, 0.0),)), FEATURES)
        self.assertTrue(near.familiar)
        self.assertFalse(far.familiar)
        self.assertEqual(far.algorithm, "high")

    def test_held_out_evaluation_beats_single_best_and_random(self):
        evaluation = evaluate_by_network(self.table, self.matrix, self.networks, FEATURES)
        self.assertEqual(evaluation.networks, 8)
        self.assertEqual(len(evaluation.choices), 24)
        # Errors are expected only next to the boundary, in networks 3 and 4.
        self.assertGreaterEqual(evaluation.recommended_hit_rate, 0.75)
        self.assertLess(evaluation.single_best_hit_rate, evaluation.recommended_hit_rate)
        self.assertLess(evaluation.random_hit_rate, evaluation.recommended_hit_rate)
        self.assertEqual(evaluation.best_possible_rate, 1.0)
        self.assertEqual(len(evaluation.summary_rows()), 4)
        self.assertEqual(len(evaluation.rows()), 24)

    def test_held_out_recommendation_does_not_see_its_network(self):
        result = recommend_held_out(
            self.table, self.matrix, self.networks, "i23", FEATURES
        )
        self.assertEqual(result.algorithm, "high")
        self.assertTrue(all(n.network != "city7" for n in result.neighbours))

    def test_instances_without_any_label_are_skipped(self):
        matrix = TargetMatrix(
            "near_best",
            self.matrix.instances,
            ("low",),
            tuple((None,) if index == 0 else (row[0],) for index, row in enumerate(self.matrix.labels)),
        )
        evaluation = evaluate_by_network(self.table, matrix, self.networks, FEATURES)
        self.assertEqual(len(evaluation.choices), 23)

    def test_input_errors(self):
        with self.assertRaises(ValueError):
            fit_recommender(self.table, self.matrix, self.networks[:-1], FEATURES)
        recommender = fit_recommender(self.table, self.matrix, self.networks, FEATURES)
        with self.assertRaises(ValueError):
            recommend(recommender, make_table(((1.0, 0.0), (2.0, 0.0))), FEATURES)
        with self.assertRaises(ValueError):
            evaluate_by_network(self.table, self.matrix, ["one"] * 24, FEATURES)


if __name__ == "__main__":
    unittest.main()
