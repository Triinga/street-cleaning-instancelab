"""Read-only adapter for the shared class repository layout."""

from dataclasses import dataclass
from pathlib import Path

from ..clipp import read_instance
from ..model import Instance


class SharedRepositoryError(ValueError):
    """Raised when a shared-repository instance collection cannot be found."""


@dataclass(frozen=True, slots=True)
class InstanceSource:
    """Display metadata for one discovered CLIPP file."""

    name: str
    group: str
    path: Path


def discover_shared_instances(root: str | Path) -> tuple[InstanceSource, ...]:
    """Discover every current and future instance following class conventions."""

    repository = Path(root)
    input_root = repository / "data" / "input"
    if not input_root.is_dir():
        raise SharedRepositoryError(
            f"Shared instance directory not found: {input_root}"
        )

    synthetic = tuple(
        InstanceSource(path.stem, "synthetic", path)
        for path in sorted(
            (input_root / "syntetic_generated").glob("instance_*.txt")
        )
    )
    real = tuple(
        InstanceSource(path.parent.name, "real", path)
        for path in sorted(
            (input_root / "real_instances").glob("*/instance.txt")
        )
    )
    discovered = (*synthetic, *real)
    if not discovered:
        raise SharedRepositoryError(f"No CLIPP instances discovered under {input_root}")

    names = [source.name for source in discovered]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise SharedRepositoryError(f"Duplicate instance display names: {duplicates}")
    return discovered


def load_shared_instances(
    root: str | Path,
) -> tuple[tuple[InstanceSource, Instance], ...]:
    """Load discovered files without writing to the shared repository."""

    return tuple(
        (source, read_instance(source.path))
        for source in discover_shared_instances(root)
    )
