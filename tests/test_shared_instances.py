import os
from pathlib import Path
import unittest

from instancelab.clipp import read_instance
from instancelab.features import FEATURE_NAMES, extract_features
from instancelab.validation import validate_instance


class SharedRepositoryIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured = os.environ.get("CLIPP_SHARED_REPO")
        if not configured:
            raise unittest.SkipTest("Set CLIPP_SHARED_REPO to the read-only shared repository root")
        cls.root = Path(configured)
        if not (cls.root / "data" / "input").is_dir():
            raise unittest.SkipTest(f"Shared instance directory not found under {cls.root}")

    def test_all_committed_class_instances_parse_and_validate(self):
        synthetic = sorted(
            (self.root / "data/input/syntetic_generated").glob("instance_*.txt")
        )
        real = sorted(
            (self.root / "data/input/real_instances").glob("*/instance.txt")
        )
        self.assertGreater(len(synthetic), 0, "No synthetic CLIPP instances discovered")
        self.assertGreater(len(real), 0, "No real CLIPP instances discovered")

        for path in [*synthetic, *real]:
            with self.subTest(instance=str(path.relative_to(self.root))):
                instance = read_instance(path)
                self.assertEqual(validate_instance(instance), ())
                features = extract_features(instance)
                self.assertEqual(tuple(features.as_dict()), FEATURE_NAMES)
                self.assertEqual(features["num_streets"], float(instance.num_streets))

    def test_known_repository_dimensions(self):
        instance_a = read_instance(
            self.root / "data/input/syntetic_generated/instance_A.txt"
        )
        presheva = read_instance(
            self.root / "data/input/real_instances/Presheva/instance.txt"
        )
        sydney = read_instance(
            self.root / "data/input/real_instances/Sydney/instance.txt"
        )

        self.assertEqual(
            (instance_a.num_junctions, instance_a.num_streets, instance_a.num_vehicles),
            (20, 45, 4),
        )
        self.assertEqual(
            (presheva.num_junctions, presheva.num_streets, presheva.num_vehicles),
            (744, 838, 6),
        )
        self.assertEqual(
            (sydney.num_junctions, sydney.num_streets, sydney.num_vehicles),
            (255428, 316886, 697),
        )

    def test_features_are_extracted_for_small_and_largest_instances(self):
        for path in (
            self.root / "data/input/syntetic_generated/instance_A.txt",
            self.root / "data/input/real_instances/Sydney/instance.txt",
        ):
            with self.subTest(instance=str(path.relative_to(self.root))):
                instance = read_instance(path)
                features = extract_features(instance)
                self.assertEqual(tuple(features.as_dict()), FEATURE_NAMES)
                self.assertEqual(features["num_streets"], float(len(instance.streets)))
                self.assertGreater(features["directed_arc_to_junction_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
