import unittest

from instancelab.outcomes import (
    FAILED,
    INVALID,
    MISSING,
    REPORTED,
    TIMEOUT,
    VALID,
    VERIFIED,
    OutcomeError,
    RunOutcome,
    analyze_outcomes,
)
from instancelab.performance import verified_score_matrix


def run(instance, algorithm, status=VALID, score=None, evidence=VERIFIED, seconds=None):
    return RunOutcome(
        instance=instance,
        algorithm=algorithm,
        status=status,
        evidence=evidence,
        source="test",
        score=score,
        coverage=score,
        efficiency=score,
        seconds=seconds,
    )


class RunOutcomeTests(unittest.TestCase):
    def test_rejects_inconsistent_outcomes(self):
        with self.assertRaises(OutcomeError):
            run("a", "x", status="DONE", score=0.5)
        with self.assertRaises(OutcomeError):
            run("a", "x", status=VALID, score=None)
        with self.assertRaises(OutcomeError):
            run("a", "x", score=1.2)
        with self.assertRaises(OutcomeError):
            run("a", "x", score=0.5, evidence="guessed")


class OutcomeAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.outcomes = (
            run("easy", "dp", score=1.0, seconds=2.0),
            run("easy", "greedy", score=0.995, seconds=1.0),
            run("easy", "beam", score=0.6),
            run("capped", "dp", score=0.48),
            run("capped", "greedy", score=0.43),
            run("capped", "beam", status=TIMEOUT, evidence=REPORTED, seconds=900.0),
            run("broken", "dp", status=INVALID),
            run("broken", "greedy", status=FAILED, evidence=REPORTED),
            run("ignored", "dp", score=0.1),
        )

    def test_relative_measures_and_missing_pairs(self):
        analysis = analyze_outcomes(
            ("easy", "capped", "broken", "unrun"),
            self.outcomes,
            upper_bounds={"capped": 0.48},
            epsilon=0.01,
        )

        self.assertEqual(analysis.algorithms, ("beam", "dp", "greedy"))
        self.assertEqual(analysis.cell("unrun", "dp").status, MISSING)
        self.assertIsNone(analysis.cell("unrun", "dp").good)
        self.assertEqual(analysis.cell("broken", "beam").status, MISSING)

        greedy_easy = analysis.cell("easy", "greedy")
        self.assertAlmostEqual(greedy_easy.rel_best, 0.995)
        self.assertTrue(greedy_easy.good)
        self.assertFalse(analysis.cell("easy", "beam").good)
        self.assertAlmostEqual(analysis.cell("capped", "greedy").rel_best, 0.43 / 0.48)
        self.assertAlmostEqual(analysis.cell("capped", "dp").rel_bound, 1.0)
        self.assertFalse(analysis.cell("capped", "beam").good)
        self.assertIsNone(analysis.cell("capped", "beam").rel_best)

        summaries = {summary.instance: summary for summary in analysis.instance_summaries}
        self.assertEqual(summaries["easy"].near_best_count, 2)
        self.assertAlmostEqual(summaries["easy"].near_best_share, 2 / 3)
        self.assertEqual(summaries["capped"].best_algorithms, ("dp",))
        self.assertAlmostEqual(summaries["capped"].best_rel_bound, 1.0)
        self.assertIsNone(summaries["broken"].best_score)
        self.assertEqual(summaries["unrun"].attempted, 0)
        self.assertIsNone(summaries["unrun"].near_best_share)
        self.assertNotIn("ignored", analysis.instances)

        by_algorithm = {summary.algorithm: summary for summary in analysis.algorithm_summaries}
        self.assertEqual(by_algorithm["dp"].count(VALID), 2)
        self.assertEqual(by_algorithm["dp"].count(INVALID), 1)
        self.assertEqual(by_algorithm["dp"].count(MISSING), 1)
        self.assertEqual(by_algorithm["dp"].attempted, 3)
        self.assertEqual(by_algorithm["dp"].good_count, 2)
        self.assertEqual(by_algorithm["beam"].count(TIMEOUT), 1)
        self.assertEqual(by_algorithm["dp"].median_seconds, 2.0)

        rows = analysis.algorithm_rows()
        self.assertEqual(
            set(rows[0]),
            {
                "algorithm", "attempted", "valid", "invalid", "failed", "timeout",
                "missing", "good", "mean_rel_best", "median_seconds",
            },
        )
        self.assertEqual(len(analysis.cell_rows()), 12)

    def test_epsilon_widens_the_near_best_set(self):
        strict = analyze_outcomes(("easy",), self.outcomes, epsilon=0.0)
        loose = analyze_outcomes(("easy",), self.outcomes, epsilon=0.5)
        self.assertEqual(strict.instance_summaries[0].near_best_count, 1)
        self.assertEqual(loose.instance_summaries[0].near_best_count, 3)
        with self.assertRaises(OutcomeError):
            analyze_outcomes(("easy",), self.outcomes, epsilon=1.0)

    def test_duplicate_pairs_are_rejected(self):
        with self.assertRaises(OutcomeError):
            analyze_outcomes(("easy",), self.outcomes + (run("easy", "dp", score=0.9),))


class VerifiedScoreMatrixTests(unittest.TestCase):
    def test_keeps_the_largest_complete_verified_matrix(self):
        outcomes = (
            run("a", "dp", score=1.0),
            run("a", "greedy", score=0.6),
            run("a", "beam", score=0.9),
            run("b", "dp", score=0.9),
            run("b", "greedy", score=0.5),
            run("b", "beam", score=0.8, evidence=REPORTED),
            run("c", "dp", status=INVALID),
            run("c", "greedy", score=0.4, evidence=REPORTED),
        )
        kept, results, left_out = verified_score_matrix(("a", "b", "c"), outcomes)

        self.assertEqual(kept, ("a", "b"))
        self.assertEqual(left_out, ("c",))
        self.assertEqual(
            sorted({result.algorithm for result in results}), ["dp", "greedy"]
        )
        self.assertEqual(len(results), 4)


if __name__ == "__main__":
    unittest.main()
