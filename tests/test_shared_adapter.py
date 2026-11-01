from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from instancelab.adapters import (
    SharedRepositoryError,
    discover_shared_instances,
    load_shared_instances,
)

from tests.test_clipp_reader import REPOSITORY_LAYOUT


class SharedRepositoryAdapterTests(unittest.TestCase):
    def test_discovers_new_instances_without_expected_counts(self):
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            root = Path(folder)
            synthetic = root / "data/input/syntetic_generated"
            real = root / "data/input/real_instances/New-City"
            synthetic.mkdir(parents=True)
            real.mkdir(parents=True)
            (synthetic / "instance_A.txt").write_text(
                REPOSITORY_LAYOUT, encoding="utf-8"
            )
            (synthetic / "instance_F.txt").write_text(
                REPOSITORY_LAYOUT, encoding="utf-8"
            )
            (real / "instance.txt").write_text(REPOSITORY_LAYOUT, encoding="utf-8")
            (real / "instance.solution.txt").write_text("ignored", encoding="utf-8")

            sources = discover_shared_instances(root)
            loaded = load_shared_instances(root)

        self.assertEqual(
            tuple((source.name, source.group) for source in sources),
            (
                ("instance_A", "synthetic"),
                ("instance_F", "synthetic"),
                ("New-City", "real"),
            ),
        )
        self.assertEqual(len(loaded), 3)
        self.assertTrue(all(instance.num_streets == 3 for _, instance in loaded))

    def test_rejects_folder_without_shared_layout(self):
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            with self.assertRaisesRegex(SharedRepositoryError, "not found"):
                discover_shared_instances(folder)


if __name__ == "__main__":
    unittest.main()
