"""Read-only adapter for the shared class repository layout."""

from dataclasses import dataclass
from pathlib import Path

from ..clipp import read_instance
from ..model import Instance
from ..validation import validate_instance
from .instance_sets import (
    INSTANCE_SETS,
    SET_IDS,
    excluded_algorithm_reason,
    instance_set,
    is_instance_like,
)


class SharedRepositoryError(ValueError):
    """Raised when a shared-repository instance collection cannot be found."""


@dataclass(frozen=True, slots=True)
class InstanceSource:
    """Display metadata for one discovered CLIPP file.

    ``group`` is the instance-set id. ``network`` names the road network shared
    by every variant of one city or synthetic base instance; it defaults to
    ``name`` for sources created outside the set registry.
    """

    name: str
    group: str
    path: Path
    network: str = ""

    def __post_init__(self) -> None:
        if not self.network:
            object.__setattr__(self, "network", self.name)

    @property
    def set_id(self) -> str:
        return self.group


@dataclass(frozen=True, slots=True)
class InstanceLoadFailure:
    """One discovered file that could not enter the validated reference set."""

    source: InstanceSource
    reason: str


@dataclass(frozen=True, slots=True)
class SharedRepositoryScan:
    """Validated instances and explicit failures from one read-only scan."""

    loaded: tuple[tuple[InstanceSource, Instance], ...]
    failures: tuple[InstanceLoadFailure, ...]


def find_shared_repository_root(start: str | Path) -> Path | None:
    """Find the nearest parent containing the shared ``data/input`` layout."""

    candidate = Path(start).resolve()
    for directory in (candidate, *candidate.parents):
        if (directory / "data" / "input").is_dir():
            return directory
    return None


def discover_shared_instances(
    root: str | Path,
    set_ids: tuple[str, ...] | None = None,
) -> tuple[InstanceSource, ...]:
    """Discover every current and future instance of the registered sets.

    ``set_ids`` restricts discovery to some sets; by default every registered
    set is read. Sets are returned in registry order and files in name order.
    """

    repository = Path(root)
    input_root = repository / "data" / "input"
    if not input_root.is_dir():
        raise SharedRepositoryError(
            f"Shared instance directory not found: {input_root}"
        )

    selected = SET_IDS if set_ids is None else tuple(set_ids)
    for set_id in selected:
        if set_id not in SET_IDS:
            raise SharedRepositoryError(f"Unknown instance set: {set_id!r}")

    discovered: list[InstanceSource] = []
    for set_id in selected:
        definition = instance_set(set_id)
        for path in sorted(input_root.glob(definition.input_pattern)):
            if not path.is_file():
                continue
            network = definition.network_name(path)
            discovered.append(
                InstanceSource(
                    definition.display_name(network),
                    definition.id,
                    path,
                    network,
                )
            )
    if not discovered:
        raise SharedRepositoryError(f"No CLIPP instances discovered under {input_root}")

    names = [source.name for source in discovered]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise SharedRepositoryError(f"Duplicate instance display names: {duplicates}")
    return tuple(discovered)


def unrecognized_instance_files(root: str | Path) -> tuple[Path, ...]:
    """Instance-like input files that no registered set describes.

    A new folder of instances added to the shared repository shows up here
    until its conventions are added to the registry, so it cannot be silently
    left out of the analysis.
    """

    input_root = Path(root) / "data" / "input"
    if not input_root.is_dir():
        return ()
    recognized = {
        path.resolve()
        for definition in INSTANCE_SETS
        for path in input_root.glob(definition.input_pattern)
    }
    return tuple(
        path
        for path in sorted(input_root.rglob("*.txt"))
        if is_instance_like(path) and path.resolve() not in recognized
    )


def algorithm_output_folders(
    root: str | Path,
    set_id: str,
) -> tuple[tuple[str, Path], ...]:
    """Result folders of one set that contain at least one solution file.

    Returns ``(folder name, path)`` pairs. Folders matched by
    :data:`~instancelab.adapters.instance_sets.EXCLUDED_ALGORITHM_FOLDERS` are
    left out; :func:`excluded_output_folders` reports them.
    """

    output = instance_set(set_id).output_directory(Path(root))
    if not output.is_dir():
        return ()
    return tuple(
        (directory.name, directory)
        for directory in sorted(output.iterdir())
        if directory.is_dir()
        and any(directory.glob("*_solution.txt"))
        and excluded_algorithm_reason(directory.name) is None
    )


def excluded_output_folders(root: str | Path) -> tuple[tuple[Path, str], ...]:
    """Result folders deliberately kept out of every comparison, with reasons."""

    excluded = []
    seen = set()
    for definition in INSTANCE_SETS:
        output = definition.output_directory(Path(root))
        if not output.is_dir() or output in seen:
            continue
        seen.add(output)
        for directory in sorted(output.iterdir()):
            reason = excluded_algorithm_reason(directory.name)
            if directory.is_dir() and reason is not None:
                excluded.append((directory, reason))
    return tuple(excluded)


def scan_instance_sources(
    sources: tuple[InstanceSource, ...],
) -> SharedRepositoryScan:
    """Load and validate explicit sources, reporting failures per file."""

    loaded: list[tuple[InstanceSource, Instance]] = []
    failures: list[InstanceLoadFailure] = []
    for source in sources:
        try:
            instance = read_instance(source.path)
            issues = validate_instance(instance)
            if issues:
                reason = "; ".join(
                    f"{issue.code}: {issue.message}" for issue in issues
                )
                failures.append(InstanceLoadFailure(source, reason))
            else:
                loaded.append((source, instance))
        except (OSError, ValueError) as error:
            reason = str(error)
            source_prefix = f"{source.path}:"
            if reason.startswith(source_prefix):
                reason = reason[len(source_prefix):].lstrip()
            failures.append(InstanceLoadFailure(source, reason))
    return SharedRepositoryScan(tuple(loaded), tuple(failures))


def load_shared_instances(
    root: str | Path,
) -> tuple[tuple[InstanceSource, Instance], ...]:
    """Load discovered files without writing to the shared repository."""

    return tuple(
        (source, read_instance(source.path))
        for source in discover_shared_instances(root)
    )


def shared_repository_fingerprint(
    root: str | Path,
) -> tuple[tuple[str, int, int], ...]:
    """Return a cache key that changes with recognized inputs, results or logs."""

    repository = Path(root)
    paths = {source.path for source in discover_shared_instances(repository)}
    paths.update(unrecognized_instance_files(repository))
    for definition in INSTANCE_SETS:
        output = definition.output_directory(repository)
        paths.update(output.glob("*/*_solution.txt"))
    for folder in ("input", "output"):
        base = repository / "data" / folder
        if base.is_dir():
            paths.update(base.rglob("*.csv"))
    fingerprint = []
    for path in sorted(paths):
        status = path.stat()
        fingerprint.append(
            (
                path.relative_to(repository).as_posix(),
                status.st_size,
                status.st_mtime_ns,
            )
        )
    return tuple(fingerprint)


def scan_shared_instances(
    root: str | Path,
    set_ids: tuple[str, ...] | None = None,
) -> SharedRepositoryScan:
    """Load and validate each discovered file without changing the repository."""

    return scan_instance_sources(discover_shared_instances(root, set_ids))
