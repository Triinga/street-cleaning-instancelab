"""Declarative registry of the instance sets published in the shared repository.

The shared class repository stores several generations of the same problem:
synthetic instances, whole-city OpenStreetMap instances and later variants of
those cities with a different fleet, time limit or mandatory share. Each set
uses its own input folder, output folder and solution-file naming. Keeping the
conventions in one table, instead of spreading path rules through the code,
makes a new set a one-row change and lets unrecognized folders be reported
instead of silently ignored.
"""

from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path


@dataclass(frozen=True, slots=True)
class InstanceSet:
    """Conventions of one published instance set.

    ``input_pattern`` is a glob relative to ``data/input``. The *network* is
    the city or synthetic base name shared by every variant of one road
    network; together with ``stage`` it orders the path an instance takes
    through successive variants. ``name_prefix`` keeps display names unique
    across sets while the two original sets keep their historical names.
    """

    id: str
    label: str
    description: str
    input_pattern: str
    name_source: str
    family: str
    stage: int
    name_prefix: str
    output_root: str
    solution_template: str
    log_locations: tuple[str, ...] = ()

    def network_name(self, path: Path) -> str:
        if self.name_source == "parent":
            return path.parent.name
        if self.name_source == "stem":
            return path.stem
        raise ValueError(f"Unknown name source {self.name_source!r}")

    def display_name(self, network: str) -> str:
        return f"{self.name_prefix}{network}"

    def solution_name(self, network: str) -> str:
        return self.solution_template.format(network=network)

    def output_directory(self, repository: Path) -> Path:
        root = repository / "data" / "output"
        return root / self.output_root if self.output_root else root


INSTANCE_SETS: tuple[InstanceSet, ...] = (
    InstanceSet(
        id="synthetic",
        label="Synthetic",
        description="Generated instances A-E.",
        input_pattern="syntetic_generated/instance_*.txt",
        name_source="stem",
        family="synthetic",
        stage=0,
        name_prefix="",
        output_root="",
        solution_template="{network}_solution.txt",
    ),
    InstanceSet(
        id="real",
        label="Real",
        description="Whole-city OpenStreetMap networks with the first fleet and time budget.",
        input_pattern="real_instances/*/instance.txt",
        name_source="parent",
        family="city",
        stage=0,
        name_prefix="",
        output_root="",
        solution_template="{network}_instance_solution.txt",
    ),
    InstanceSet(
        id="realistic",
        label="Realistic",
        description="The same cities with a workload-scaled fleet and time limit.",
        input_pattern="realistic_instances/*/instance.txt",
        name_source="parent",
        family="city",
        stage=1,
        name_prefix="realistic/",
        output_root="realistic_instances",
        solution_template="{network}_instance_solution.txt",
        log_locations=("data/output/realistic_instances",),
    ),
    InstanceSet(
        id="hardened",
        label="Hardened",
        description=(
            "The same cities with 75% of street length mandatory, an all-L fleet "
            "and alpha 0.4."
        ),
        input_pattern="hardened_instances/*/instance.txt",
        name_source="parent",
        family="city",
        stage=2,
        name_prefix="hardened/",
        output_root="hardened_instances",
        solution_template="{network}_instance_solution.txt",
        log_locations=(
            "data/input/hardened_instances",
            "data/output/hardened_instances",
        ),
    ),
    InstanceSet(
        id="hardened_synthetic",
        label="Hardened synthetic",
        description="Instances A-E after the same hardening.",
        input_pattern="hardened_instances/synthetic/instance_*.txt",
        name_source="stem",
        family="synthetic",
        stage=1,
        name_prefix="hardened/",
        output_root="hardened_instances/synthetic",
        solution_template="{network}_solution.txt",
        log_locations=(
            "data/input/hardened_instances/synthetic",
            "data/output/hardened_instances/synthetic",
        ),
    ),
)

SET_IDS = tuple(instance_set.id for instance_set in INSTANCE_SETS)
REFERENCE_SET_IDS = ("synthetic", "real")
"""The two original sets compared by the complete-score-matrix analysis."""

EXCLUDED_ALGORITHM_FOLDERS: tuple[tuple[str, str], ...] = (
    (
        "*_8h",
        "budget variant solved on real_instances_8h, not on a registered set",
    ),
)
"""Result folders that look like algorithms but belong to no registered set."""

LOG_TIME_LIMITS: dict[str, tuple[float, str]] = {
    "data/input/hardened_instances": (
        900.0,
        "class evaluation of all solvers, 15-minute cap per run "
        "(data/input/hardened_instances/README.md)",
    ),
    "data/input/hardened_instances/synthetic": (
        900.0,
        "class evaluation of all solvers, 15-minute cap per run "
        "(data/input/hardened_instances/README.md)",
    ),
}
"""Documented time caps of run logs, keyed by the log's folder."""


def instance_set(set_id: str) -> InstanceSet:
    for candidate in INSTANCE_SETS:
        if candidate.id == set_id:
            return candidate
    raise KeyError(set_id)


def excluded_algorithm_reason(folder_name: str) -> str | None:
    for pattern, reason in EXCLUDED_ALGORITHM_FOLDERS:
        if fnmatch(folder_name, pattern):
            return reason
    return None


def normalize_algorithm(name: str) -> str:
    """One spelling per algorithm: folders use ``dp_simple``, logs ``dp-simple``."""

    return name.strip().lower().replace("-", "_").replace(" ", "_")


def normalize_network(value: str) -> str:
    """Map log spellings such as ``Johannesburg_instance`` to a network name."""

    name = value.strip()
    if name.endswith(".txt"):
        name = Path(name).stem
    if name.endswith("_instance"):
        name = name[: -len("_instance")]
    return name


def is_instance_like(path: Path) -> bool:
    """True for files that follow either class naming convention for inputs."""

    if path.suffix != ".txt" or path.name.endswith("solution.txt"):
        return False
    return path.name == "instance.txt" or path.name.startswith("instance_")
