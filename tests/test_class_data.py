"""Instance sets, run logs, verified solutions and their merge, on a fake class repo.

The fixture repository reproduces every layout quirk of the shared class
repository: five instance sets with different input, output and naming
conventions, logs that name instances by path, by city or by
``<City>_instance``, a dated log with re-runs, a log in a folder that belongs
to no set, a CSV that is not a run log, an excluded ``_8h`` result folder and
an instance folder that no set describes.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from instancelab.adapters import (
    CONFLICT_ERROR,
    CONFLICT_INFO,
    discover_shared_instances,
    load_class_dataset,
    normalize_algorithm,
    normalize_network,
    shared_repository_fingerprint,
    unrecognized_instance_files,
)
from instancelab.adapters import class_data
from instancelab.cache import AnalysisCache
from instancelab.outcomes import FAILED, INVALID, REPORTED, TIMEOUT, VALID, VERIFIED

from tests.test_shared_results import VALID_SOLUTION

INSTANCE = """3 3 100 2 0 {alpha}
0 1 2 10 100 M 10
1 2 1 20 200 O 20
2 0 1 5 0 C 0
S L
"""
# The fixture solution cleans the mandatory street only: coverage 1/3 and
# efficiency 1, so its score is alpha / 3 + (1 - alpha).
INVALID_SOLUTION = VALID_SOLUTION.replace("0 1 0\n0\n", "0 1 0\n1\n", 1)


def score(alpha: float) -> float:
    return alpha / 3 + (1 - alpha)


ALPHAS = {
    "synthetic": 0.5,
    "real": 0.6,
    "realistic": 0.7,
    "hardened": 0.4,
    "hardened_synthetic": 0.3,
}


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_fake_class_repository(root: Path) -> None:
    data = root / "data"
    write(data / "input/syntetic_generated/instance_A.txt", INSTANCE.format(alpha=0.5))
    write(data / "input/real_instances/Town/instance.txt", INSTANCE.format(alpha=0.6))
    write(data / "input/realistic_instances/Town/instance.txt", INSTANCE.format(alpha=0.7))
    write(data / "input/hardened_instances/Town/instance.txt", INSTANCE.format(alpha=0.4))
    write(
        data / "input/hardened_instances/synthetic/instance_A.txt",
        INSTANCE.format(alpha=0.3),
    )
    write(data / "input/new_generation/instance_Z.txt", INSTANCE.format(alpha=0.5))
    write(data / "input/real_instances/Town/instance.solution.txt", "not an input")

    write(data / "output/greedy/instance_A_solution.txt", VALID_SOLUTION)
    write(data / "output/greedy/Town_instance_solution.txt", VALID_SOLUTION)
    write(data / "output/greedy_8h/Town_instance_solution.txt", VALID_SOLUTION)
    write(
        data / "output/realistic_instances/dp_simple/Town_instance_solution.txt",
        INVALID_SOLUTION,
    )
    write(
        data / "output/hardened_instances/dp_simple/Town_instance_solution.txt",
        VALID_SOLUTION,
    )

    write(
        data / "input/hardened_instances/results_original_instances.csv",
        "instance,algorithm,status,score,seconds,note\n"
        "real_instances/Town/instance.txt,greedy,VALID,0.9,4.0,\n"
        "real_instances/Town/instance.txt,beam-search,TIMEOUT,,900,\n"
        f"syntetic_generated/instance_A.txt,greedy,VALID,{score(0.5):.6f},1.5,\n"
        "realistic_instances/Town/instance.txt,dp-simple,VALID,0.5,2.0,\n"
        "realistic_instances/Elsewhere/instance.txt,greedy,VALID,0.5,2.0,\n",
    )
    write(
        data / "input/hardened_instances/results_hardened.csv",
        "city,algorithm,status,score,coverage,efficiency,seconds,note\n"
        f"Town,dp-simple,VALID,{score(0.4)},{1 / 3},1.0,2.0,\n"
        "Town,bidirectional,FAILED,,,,1.0,NoMeetingError\n"
        "Town,greedy,CRASHED,,,,1.0,\n",
    )
    write(
        data / "output/hardened_instances/results.csv",
        "instance,algorithm,status,score,coverage,efficiency,upper_bound,seconds,note\n"
        f"Town_instance,dp-simple,VALID,{score(0.4):.6f},0.333333,1.0,0.75,3.0,\n",
    )
    write(
        data / "output/realistic_instances/results.csv",
        "date,algorithm,city,status,score,seconds,note\n"
        "2026-11-26T09:00:00,dp-memo,Town,VALID,0.6,1.0,\n"
        "2026-11-27T09:00:00,dp-memo,Town,VALID,0.65,1.0,\n",
    )
    write(
        data / "output/hardened_instances/syntetic_generated/results.csv",
        "instance,algorithm,status,score,seconds,note\n"
        "instance_A,dp-simple,FAILED,,0.0,stale\n",
    )
    write(data / "output/notes.csv", "a,b\n1,2\n")


class NormalizationTests(unittest.TestCase):
    def test_algorithm_spellings(self):
        self.assertEqual(normalize_algorithm("dp-memo-ls"), "dp_memo_ls")
        self.assertEqual(normalize_algorithm(" Beam-Search "), "beam_search")

    def test_network_spellings(self):
        self.assertEqual(normalize_network("Johannesburg_instance"), "Johannesburg")
        self.assertEqual(normalize_network("instance_A"), "instance_A")
        self.assertEqual(normalize_network("instance_A.txt"), "instance_A")


class InstanceSetDiscoveryTests(unittest.TestCase):
    def test_discovers_every_set_with_stable_names(self):
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            build_fake_class_repository(root)
            sources = discover_shared_instances(root)
            reference = discover_shared_instances(root, ("synthetic", "real"))
            unrecognized = unrecognized_instance_files(root)
            fingerprint = shared_repository_fingerprint(root)

        self.assertEqual(
            tuple((source.name, source.group, source.network) for source in sources),
            (
                ("instance_A", "synthetic", "instance_A"),
                ("Town", "real", "Town"),
                ("realistic/Town", "realistic", "Town"),
                ("hardened/Town", "hardened", "Town"),
                ("hardened/instance_A", "hardened_synthetic", "instance_A"),
            ),
        )
        self.assertEqual(tuple(source.name for source in reference), ("instance_A", "Town"))
        self.assertEqual(
            tuple(path.relative_to(root).as_posix() for path in unrecognized),
            ("data/input/new_generation/instance_Z.txt",),
        )
        recorded = {entry[0] for entry in fingerprint}
        self.assertIn("data/input/hardened_instances/results_hardened.csv", recorded)
        self.assertIn(
            "data/output/hardened_instances/dp_simple/Town_instance_solution.txt",
            recorded,
        )


class ClassDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._folder = TemporaryDirectory(dir=Path.cwd())
        cls.root = Path(cls._folder.name)
        build_fake_class_repository(cls.root)
        cls.dataset = load_class_dataset(cls.root)
        cls.outcomes = {
            (outcome.instance, outcome.algorithm): outcome
            for outcome in cls.dataset.runs.outcomes
        }

    @classmethod
    def tearDownClass(cls):
        cls._folder.cleanup()

    def conflicts(self, kind):
        return [conflict for conflict in self.dataset.runs.conflicts if conflict.kind == kind]

    def test_loads_every_set_and_reports_layout_problems(self):
        self.assertEqual(len(self.dataset.sources), 5)
        self.assertEqual(len(self.dataset.table.values), 5)
        self.assertEqual(self.dataset.failures, ())
        self.assertEqual(
            [path.name for path, _ in self.dataset.excluded_folders], ["greedy_8h"]
        )
        self.assertEqual(len(self.dataset.unrecognized_files), 1)

    def test_verified_solution_wins_and_takes_seconds_from_matching_log(self):
        outcome = self.outcomes[("instance_A", "greedy")]
        self.assertEqual(outcome.evidence, VERIFIED)
        self.assertEqual(outcome.status, VALID)
        self.assertAlmostEqual(outcome.score, score(0.5))
        self.assertEqual(outcome.seconds, 1.5)
        self.assertEqual(outcome.time_limit_seconds, 900.0)
        self.assertIn("results_original_instances.csv", outcome.seconds_source)

    def test_log_score_that_disagrees_with_solution_is_a_conflict(self):
        outcome = self.outcomes[("Town", "greedy")]
        self.assertEqual(outcome.evidence, VERIFIED)
        self.assertAlmostEqual(outcome.score, score(0.6))
        self.assertIsNone(outcome.seconds)
        mismatches = self.conflicts("score_mismatch")
        self.assertEqual([(c.instance, c.algorithm) for c in mismatches], [("Town", "greedy")])
        self.assertEqual(mismatches[0].severity, CONFLICT_ERROR)

    def test_invalid_published_solution_overrides_a_valid_report(self):
        outcome = self.outcomes[("realistic/Town", "dp_simple")]
        self.assertEqual((outcome.status, outcome.evidence), (INVALID, VERIFIED))
        self.assertIn("untraversed", outcome.note)
        self.assertEqual(
            [(c.instance, c.algorithm) for c in self.conflicts("published_solution_invalid")],
            [("realistic/Town", "dp_simple")],
        )

    def test_timeouts_and_failures_are_kept_as_reported_outcomes(self):
        timeout = self.outcomes[("Town", "beam_search")]
        self.assertEqual((timeout.status, timeout.evidence), (TIMEOUT, REPORTED))
        self.assertEqual(timeout.time_limit_seconds, 900.0)
        failed = self.outcomes[("hardened/Town", "bidirectional")]
        self.assertEqual(failed.status, FAILED)
        self.assertEqual(failed.note, "NoMeetingError")
        crashed = self.outcomes[("hardened/Town", "greedy")]
        self.assertEqual(crashed.status, FAILED)
        self.assertIn("CRASHED", crashed.note)

    def test_logs_with_different_name_columns_reach_the_same_instance(self):
        outcome = self.outcomes[("hardened/Town", "dp_simple")]
        self.assertEqual(outcome.evidence, VERIFIED)
        self.assertAlmostEqual(outcome.score, score(0.4))
        # The capped evaluation log is preferred for seconds.
        self.assertEqual(outcome.seconds, 2.0)
        self.assertEqual(self.dataset.runs.upper_bounds, {"hardened/Town": 0.75})

    def test_latest_dated_row_wins_within_one_log(self):
        outcome = self.outcomes[("realistic/Town", "dp_memo")]
        self.assertEqual(outcome.evidence, REPORTED)
        self.assertEqual(outcome.score, 0.65)

    def test_unusable_logs_and_rows_are_reported(self):
        logs = {log.path: log for log in self.dataset.runs.logs}
        stale = logs["data/output/hardened_instances/syntetic_generated/results.csv"]
        self.assertFalse(stale.used)
        self.assertIn("not the log folder", stale.reason)
        self.assertIn("not a run log", logs["data/output/notes.csv"].reason)
        self.assertTrue(
            any("Elsewhere" in issue for issue in self.dataset.runs.row_issues)
        )
        self.assertEqual(
            logs["data/input/hardened_instances/results_hardened.csv"].time_limit_seconds,
            900.0,
        )

    def test_failed_report_next_to_valid_solution_is_informational(self):
        self.assertTrue(
            all(c.severity == CONFLICT_INFO for c in self.conflicts("status_differs"))
        )

    def test_shared_repository_is_not_modified(self):
        before = shared_repository_fingerprint(self.root)
        load_class_dataset(self.root)
        self.assertEqual(shared_repository_fingerprint(self.root), before)


class AnalysisCacheTests(unittest.TestCase):
    def test_second_load_reads_no_instance_and_changed_files_are_recomputed(self):
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder) / "repo"
            build_fake_class_repository(root)
            cache_path = Path(folder) / "cache" / "analysis.json"
            first = load_class_dataset(root, cache=AnalysisCache(cache_path))
            self.assertTrue(cache_path.is_file())

            with mock.patch.object(
                class_data, "read_instance", wraps=class_data.read_instance
            ) as reader:
                second = load_class_dataset(root, cache=AnalysisCache(cache_path))
                self.assertEqual(reader.call_count, 0)
            self.assertEqual(first.table.values, second.table.values)
            self.assertEqual(first.runs.outcomes, second.runs.outcomes)

            write(
                root / "data/input/hardened_instances/Town/instance.txt",
                INSTANCE.format(alpha=0.45),
            )
            with mock.patch.object(
                class_data, "read_instance", wraps=class_data.read_instance
            ) as reader:
                third = load_class_dataset(root, cache=AnalysisCache(cache_path))
                self.assertEqual(reader.call_count, 1)
            changed = {
                (o.instance, o.algorithm): o for o in third.runs.outcomes
            }[("hardened/Town", "dp_simple")]
            self.assertAlmostEqual(changed.score, score(0.45))

    def test_unreadable_cache_is_ignored(self):
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            path = Path(folder) / "analysis.json"
            path.write_text("{not json", encoding="utf-8")
            cache = AnalysisCache(path)
            self.assertIsNone(cache.instance("missing"))
            cache.store_instance("digest", {"features": [1.0]})
            cache.save()
            self.assertIn("digest", json.loads(path.read_text(encoding="utf-8"))["instances"])


if __name__ == "__main__":
    unittest.main()
