import csv
import io
import unittest

from instancelab.analysis import FeatureTable
from instancelab.footprints import (
    FootprintError,
    build_footprint,
    convex_hull_area,
    delaunay,
    triangle_area,
)
from instancelab.matilda import FAILED_PERFORMANCE, build_matilda_metadata
from instancelab.outcomes import (
    FAILED,
    INVALID,
    REPORTED,
    TIMEOUT,
    VALID,
    VERIFIED,
    RunOutcome,
    analyze_outcomes,
)
from instancelab.targets import TargetError, build_target_matrix


def run(instance, algorithm, status=VALID, score=None, seconds=None):
    return RunOutcome(
        instance, algorithm, status,
        VERIFIED if status in (VALID, INVALID) else REPORTED,
        "test", score=score, seconds=seconds,
    )


GRID = [(float(x), float(y)) for y in range(4) for x in range(4)]


class TriangulationTests(unittest.TestCase):
    def test_grid_triangulation_covers_the_hull_without_overlap(self):
        triangles = delaunay(GRID)
        self.assertEqual(len(triangles), 18)
        total = sum(triangle_area(*(GRID[i] for i in t)) for t in triangles)
        self.assertAlmostEqual(total, convex_hull_area(GRID))
        self.assertAlmostEqual(convex_hull_area(GRID), 9.0)

    def test_degenerate_inputs(self):
        self.assertEqual(delaunay([(0, 0), (1, 1)]), ())
        self.assertEqual(delaunay([(0, 0), (1, 1), (2, 2)]), ())
        self.assertEqual(len(delaunay([(0, 0), (1, 0), (0, 1), (0, 1)])), 1)
        self.assertEqual(convex_hull_area([(0, 0), (1, 1)]), 0.0)


class FootprintTests(unittest.TestCase):
    def test_footprint_of_one_good_region(self):
        # Left half good, right half not good.
        labels = [x <= 1 for x, _ in GRID]
        footprint = build_footprint(GRID, labels, max_edge=1.0)

        self.assertAlmostEqual(footprint.area, 3.0 / 9.0)
        self.assertEqual(footprint.purity, 1.0)
        self.assertEqual(footprint.coverage, 1.0)
        self.assertEqual(footprint.good_inside, 8)
        self.assertAlmostEqual(footprint.density, (8 / 16) / (3 / 9))

    def test_impure_triangles_and_long_edges_are_removed(self):
        points = [(0, 0), (4, 0), (0, 4), (1, 1)]
        # Edges of 4 and 5.7 exceed half of the 5.7 diameter.
        footprint = build_footprint(points, [True, True, True, False], max_edge=0.5)
        self.assertTrue(footprint.empty)
        self.assertEqual(footprint.coverage, 0.0)

        impure = build_footprint(
            points, [True, True, True, False], max_edge=1.0, min_purity=0.8
        )
        self.assertTrue(impure.empty)
        tolerant = build_footprint(
            points, [True, True, True, False], max_edge=1.0, min_purity=0.7
        )
        self.assertEqual(len(tolerant.triangles), 1)
        self.assertEqual(tolerant.purity, 0.75)

    def test_unknown_labels_are_ignored(self):
        labels = [True if x <= 1 else None for x, _ in GRID]
        footprint = build_footprint(GRID, labels, max_edge=1.0)
        self.assertEqual(footprint.labelled_total, 8)
        self.assertEqual(footprint.area, 1.0)

    def test_too_few_good_instances_and_bad_parameters(self):
        self.assertTrue(build_footprint(GRID, [False] * 16).empty)
        with self.assertRaises(FootprintError):
            build_footprint(GRID, [True])
        with self.assertRaises(FootprintError):
            build_footprint(GRID, [True] * 16, min_purity=2.0)


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.analysis = analyze_outcomes(
            ("a", "b", "c"),
            (
                run("a", "dp", score=1.0, seconds=10.0),
                run("a", "beam", score=1.0, seconds=40.0),
                run("a", "greedy", score=0.6, seconds=1.0),
                run("b", "dp", score=0.9, seconds=0.2),
                run("b", "beam", score=0.9, seconds=0.9),
                run("b", "greedy", status=TIMEOUT, seconds=900.0),
                run("c", "dp", status=INVALID),
                run("c", "beam", score=0.5),
                run("c", "greedy", status=FAILED),
            ),
        )

    def test_near_best_and_finished(self):
        near_best = build_target_matrix(self.analysis, "near_best")
        self.assertEqual(near_best.column("greedy"), (False, False, False))
        self.assertEqual(near_best.label("c", "beam"), True)
        finished = build_target_matrix(self.analysis, "finished")
        self.assertEqual(finished.column("greedy"), (True, False, False))
        self.assertEqual(finished.column("dp"), (True, True, False))

    def test_fast_near_best_uses_speed_factor_and_slack(self):
        fast = build_target_matrix(self.analysis, "fast_near_best", speed_factor=2.0)
        # a: fastest near-best 10 s, beam takes 40 s.
        self.assertEqual(fast.label("a", "dp"), True)
        self.assertEqual(fast.label("a", "beam"), False)
        # b: 0.9 s is within the one-second slack of 0.2 s.
        self.assertEqual(fast.label("b", "beam"), True)
        # c: beam is near-best but has no time, so speed is unknown.
        self.assertIsNone(fast.label("c", "beam"))
        self.assertEqual(fast.label("c", "dp"), False)
        lenient = build_target_matrix(self.analysis, "fast_near_best", speed_factor=4.0)
        self.assertEqual(lenient.label("a", "beam"), True)
        counts = {c.algorithm: c for c in fast.counts()}
        self.assertEqual((counts["beam"].good, counts["beam"].unknown), (1, 1))
        self.assertAlmostEqual(counts["beam"].good_share, 0.5)

    def test_rejects_unknown_target_and_bad_factor(self):
        with self.assertRaises(TargetError):
            build_target_matrix(self.analysis, "fastest")
        with self.assertRaises(TargetError):
            build_target_matrix(self.analysis, "fast_near_best", speed_factor=0.5)


class MatildaExportTests(unittest.TestCase):
    def test_metadata_columns_and_values(self):
        table = FeatureTable(
            sources=("a.txt", "b.txt"),
            feature_names=("size", "demand"),
            values=((10.0, 0.5), (20.0, 0.25)),
        )
        analysis = analyze_outcomes(
            ("a", "b"),
            (
                run("a", "dp", score=0.8),
                run("a", "greedy", score=0.4),
                run("b", "dp", status=TIMEOUT),
                run("b", "greedy", score=0.5),
                run("a", "beam", score=0.8),
            ),
        )
        export = build_matilda_metadata(("a", "b"), ("real", "hardened"), table, analysis)

        self.assertEqual(
            export.header,
            ("Instances", "Source", "feature_size", "feature_demand", "algo_dp", "algo_greedy"),
        )
        self.assertEqual(export.left_out_algorithms, ("beam",))
        rows = list(csv.reader(io.StringIO(export.to_csv())))
        self.assertEqual(rows[1], ["a", "real", "10.0", "0.5", "1.0", "0.5"])
        self.assertEqual(rows[2][4], str(FAILED_PERFORMANCE))
        self.assertEqual(rows[2][5], "1.0")
        with self.assertRaises(ValueError):
            build_matilda_metadata(("a",), ("real", "real"), table, analysis)


if __name__ == "__main__":
    unittest.main()
