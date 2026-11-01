import unittest

from instancelab.analysis import AnalysisError, AnalysisFeature, FeatureTable
from instancelab.performance import AlgorithmResult, analyze_algorithm_performance


class PerformanceAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.table = FeatureTable(
            sources=("a", "b", "c", "d"),
            feature_names=("size", "demand"),
            values=((1.0, 0.1), (2.0, 0.4), (4.0, 0.2), (8.0, 0.9)),
        )
        self.features = (
            AnalysisFeature("size", "log1p", "test"),
            AnalysisFeature("demand", "identity", "test"),
        )
        self.results = tuple(
            AlgorithmResult(name, algorithm, score, score, 1.0)
            for name, left, right in (
                ("A", 0.2, 0.7),
                ("B", 0.4, 0.6),
                ("C", 0.5, 0.8),
                ("D", 0.9, 0.3),
            )
            for algorithm, score in (("greedy", left), ("dp", right))
        )

    def test_builds_complete_score_matrix_and_correlations(self):
        analysis = analyze_algorithm_performance(
            self.table,
            ("A", "B", "C", "D"),
            self.results,
            self.features,
        )

        self.assertEqual(analysis.algorithms, ("dp", "greedy"))
        self.assertEqual(len(analysis.score_rows()), 4)
        self.assertEqual(len(analysis.summaries), 2)
        self.assertEqual(len(analysis.correlations), 4)
        self.assertEqual(sum(summary.best_count for summary in analysis.summaries), 4)

    def test_rejects_incomplete_score_matrix(self):
        with self.assertRaisesRegex(AnalysisError, "complete score matrix"):
            analyze_algorithm_performance(
                self.table,
                ("A", "B", "C", "D"),
                self.results[:-1],
                self.features,
            )

    def test_rejects_duplicate_result_rows(self):
        with self.assertRaisesRegex(AnalysisError, "duplicate"):
            analyze_algorithm_performance(
                self.table,
                ("A", "B", "C", "D"),
                (*self.results, self.results[0]),
                self.features,
            )


if __name__ == "__main__":
    unittest.main()
