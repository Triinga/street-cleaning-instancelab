import os
from pathlib import Path
import unittest

from instancelab.clipp import read_instance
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
        self.assertEqual(len(synthetic), 5)
        self.assertEqual(len(real), 10)

        for path in [*synthetic, *real]:
            with self.subTest(instance=str(path.relative_to(self.root))):
                instance = read_instance(path)
                self.assertEqual(validate_instance(instance), ())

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


if __name__ == "__main__":
    unittest.main()
