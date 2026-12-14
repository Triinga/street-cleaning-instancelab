"""Load the complete class dataset: instance sets, features and run outcomes.

This is the single entry point the dashboard uses. It discovers every
registered instance set, validates each instance and extracts its features
(through the content-addressed cache), then reads every published run. An
instance is parsed only when the cache has no entry for its contents, or when
a published solution for it has not been scored before.
"""

from dataclasses import dataclass
from pathlib import Path

from ..analysis import FeatureTable
from ..cache import AnalysisCache, file_digest
from ..clipp import read_instance
from ..features import FEATURE_NAMES, extract_features
from ..model import Instance
from ..validation import validate_instance
from .shared_repository import (
    InstanceLoadFailure,
    InstanceSource,
    discover_shared_instances,
    excluded_output_folders,
    unrecognized_instance_files,
)
from .shared_runs import RunOutcomeScan, scan_run_outcomes


@dataclass(frozen=True, slots=True)
class ClassDataset:
    """Validated instances of every set, their features and every run."""

    sources: tuple[InstanceSource, ...]
    table: FeatureTable
    digests: dict[str, str]
    failures: tuple[InstanceLoadFailure, ...]
    runs: RunOutcomeScan
    unrecognized_files: tuple[Path, ...]
    excluded_folders: tuple[tuple[Path, str], ...]


def _analyse(instance: Instance) -> dict:
    issues = validate_instance(instance)
    if issues:
        return {
            "failure": "; ".join(f"{issue.code}: {issue.message}" for issue in issues)
        }
    return {"features": list(extract_features(instance).values)}


def load_class_dataset(
    root: str | Path,
    set_ids: tuple[str, ...] | None = None,
    cache: AnalysisCache | None = None,
) -> ClassDataset:
    """Read the shared repository without writing to it.

    ``cache`` is saved at the end when it has a path, so a later call on an
    unchanged repository does not parse the large city instances again.
    """

    repository = Path(root)
    store = cache if cache is not None else AnalysisCache()
    discovered = discover_shared_instances(repository, set_ids)
    parsed: dict[str, Instance] = {}

    def load(source: InstanceSource) -> Instance:
        if source.name not in parsed:
            parsed[source.name] = read_instance(source.path)
        return parsed[source.name]

    loaded: list[InstanceSource] = []
    rows: list[tuple[float, ...]] = []
    digests: dict[str, str] = {}
    failures: list[InstanceLoadFailure] = []
    for source in discovered:
        try:
            digest = file_digest(source.path)
        except OSError as error:
            failures.append(InstanceLoadFailure(source, str(error)))
            continue
        entry = store.instance(digest)
        if entry is None:
            try:
                entry = _analyse(load(source))
            except (OSError, ValueError) as error:
                reason = str(error)
                prefix = f"{source.path}:"
                if reason.startswith(prefix):
                    reason = reason[len(prefix):].lstrip()
                entry = {"failure": reason}
            store.store_instance(digest, entry)
        if "failure" in entry:
            failures.append(InstanceLoadFailure(source, entry["failure"]))
            parsed.pop(source.name, None)
            continue
        loaded.append(source)
        rows.append(tuple(float(value) for value in entry["features"]))
        digests[source.name] = digest

    table = FeatureTable(
        sources=tuple(str(source.path) for source in loaded),
        feature_names=FEATURE_NAMES,
        values=tuple(rows),
    )
    runs = scan_run_outcomes(repository, loaded, digests, load, store)
    parsed.clear()
    store.save()
    return ClassDataset(
        sources=tuple(loaded),
        table=table,
        digests=digests,
        failures=tuple(failures),
        runs=runs,
        unrecognized_files=unrecognized_instance_files(repository),
        excluded_folders=excluded_output_folders(repository),
    )
