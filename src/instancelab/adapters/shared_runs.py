"""Read every published run of every algorithm, with its evidence level.

The shared repository holds two kinds of evidence about algorithm runs:

* **solution files** under ``data/output``, which InstanceLab validates and
  scores itself (``verified``); they exist only for some algorithms;
* **run logs** (CSV files) written by the classmates who ran the solvers,
  which cover every algorithm and also record timeouts, failures and seconds
  (``reported``), but which InstanceLab cannot check.

This module discovers both, maps the different spellings used by the logs to
registered instances, merges them into one :class:`~instancelab.outcomes.RunOutcome`
per (instance, algorithm) and reports every disagreement as a conflict
instead of silently choosing one value.

Precedence: a verified solution file decides the status and score. Without
one, the report from a log with a documented time cap is preferred, then the
remaining logs in path order. Within one log the latest dated row wins.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from ..cache import AnalysisCache, file_digest
from ..model import Instance
from ..outcomes import (
    FAILED,
    INVALID,
    REPORTED,
    RUN_STATUSES,
    VALID,
    VERIFIED,
    RunOutcome,
)
from .instance_sets import (
    INSTANCE_SETS,
    LOG_TIME_LIMITS,
    normalize_algorithm,
    normalize_network,
)
from .shared_repository import InstanceSource, algorithm_output_folders
from .shared_results import score_solution_file, solution_path

SCORE_TOLERANCE = 1e-5
"""Logs round scores to six decimals; larger differences are conflicts."""

NAME_COLUMNS = ("instance", "city")

CONFLICT_ERROR = "error"
CONFLICT_INFO = "info"


@dataclass(frozen=True, slots=True)
class ReportedRun:
    """One run as recorded by a log row."""

    instance: str
    algorithm: str
    status: str
    source: str
    score: float | None = None
    coverage: float | None = None
    efficiency: float | None = None
    seconds: float | None = None
    upper_bound: float | None = None
    time_limit_seconds: float | None = None
    date: str = ""
    note: str = ""


@dataclass(frozen=True, slots=True)
class RunLogStatus:
    """What happened to one discovered CSV file."""

    path: str
    used_rows: int
    skipped_rows: int
    reason: str = ""
    time_limit_seconds: float | None = None
    time_limit_note: str = ""

    @property
    def used(self) -> bool:
        return self.used_rows > 0


@dataclass(frozen=True, slots=True)
class RunConflict:
    """A disagreement between pieces of evidence about one run."""

    instance: str
    algorithm: str
    kind: str
    severity: str
    detail: str


@dataclass(frozen=True, slots=True)
class RunOutcomeScan:
    outcomes: tuple[RunOutcome, ...]
    conflicts: tuple[RunConflict, ...]
    logs: tuple[RunLogStatus, ...]
    upper_bounds: dict[str, float]
    row_issues: tuple[str, ...] = ()


def _relative(repository: Path, path: Path) -> str:
    return path.relative_to(repository).as_posix()


def _optional_float(value: str | None) -> float | None:
    if value is None or not value.strip():
        return None
    return float(value)


def _log_set_locations() -> dict[str, str]:
    return {
        location: definition.id
        for definition in INSTANCE_SETS
        for location in definition.log_locations
    }


def discover_run_logs(root: str | Path) -> tuple[Path, ...]:
    """Every CSV under ``data/input`` and ``data/output``, in path order."""

    repository = Path(root)
    found = []
    for folder in ("input", "output"):
        base = repository / "data" / folder
        if base.is_dir():
            found.extend(base.rglob("*.csv"))
    return tuple(sorted(found))


def read_run_logs(
    root: str | Path,
    sources: Iterable[InstanceSource],
) -> tuple[tuple[ReportedRun, ...], tuple[RunLogStatus, ...], tuple[str, ...]]:
    """Map log rows to registered instances; report every skipped row or log."""

    repository = Path(root)
    input_root = repository / "data" / "input"
    source_list = tuple(sources)
    by_path = {
        _relative(input_root, source.path): source
        for source in source_list
        if source.path.is_relative_to(input_root)
    }
    by_set_network = {(source.group, source.network): source for source in source_list}
    locations = _log_set_locations()

    reports: list[ReportedRun] = []
    statuses: list[RunLogStatus] = []
    issues: list[str] = []
    for path in discover_run_logs(repository):
        relative = _relative(repository, path)
        folder = _relative(repository, path.parent)
        time_limit, time_note = LOG_TIME_LIMITS.get(folder, (None, ""))
        try:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
        except (OSError, UnicodeDecodeError, csv.Error) as error:
            statuses.append(RunLogStatus(relative, 0, 0, f"unreadable: {error}"))
            continue
        columns = set(rows[0]) if rows else set()
        name_column = next((name for name in NAME_COLUMNS if name in columns), None)
        if not rows or name_column is None or not {"algorithm", "status"} <= columns:
            statuses.append(
                RunLogStatus(relative, 0, len(rows), "not a run log (no instance, algorithm and status columns)")
            )
            continue

        bare_set = locations.get(folder)
        latest: dict[tuple[str, str], ReportedRun] = {}
        skipped = 0
        unmapped_location = False
        for line, row in enumerate(rows, start=2):
            value = (row.get(name_column) or "").strip()
            if "/" in value:
                source = by_path.get(value)
            elif bare_set is None:
                unmapped_location = True
                skipped += 1
                continue
            else:
                source = by_set_network.get((bare_set, normalize_network(value)))
            if source is None:
                skipped += 1
                issues.append(f"{relative}:{line}: instance {value!r} is not a loaded instance")
                continue
            raw_status = (row.get("status") or "").strip().upper()
            note = (row.get("note") or "").strip()
            status = raw_status
            if raw_status not in RUN_STATUSES:
                status = FAILED
                note = f"reported status {raw_status or 'empty'}" + (f"; {note}" if note else "")
            try:
                score = _optional_float(row.get("score"))
                report = ReportedRun(
                    instance=source.name,
                    algorithm=normalize_algorithm(row.get("algorithm") or ""),
                    status=status,
                    source=f"{relative}:{line}",
                    score=score,
                    coverage=_optional_float(row.get("coverage")),
                    efficiency=_optional_float(row.get("efficiency")),
                    seconds=_optional_float(row.get("seconds")),
                    upper_bound=_optional_float(row.get("upper_bound")),
                    time_limit_seconds=time_limit,
                    date=(row.get("date") or "").strip(),
                    note=note,
                )
            except ValueError as error:
                skipped += 1
                issues.append(f"{relative}:{line}: {error}")
                continue
            if not report.algorithm or (status == VALID and score is None):
                skipped += 1
                issues.append(f"{relative}:{line}: missing algorithm or valid score")
                continue
            key = (report.instance, report.algorithm)
            previous = latest.get(key)
            if previous is None or report.date >= previous.date:
                latest[key] = report
        reason = ""
        if unmapped_location and not latest:
            reason = (
                f"rows name instances without a path and {folder} is not the "
                "log folder of a registered instance set"
            )
        elif unmapped_location:
            reason = "some rows name instances without a path in an unregistered folder"
        reports.extend(latest.values())
        statuses.append(
            RunLogStatus(
                relative,
                len(latest),
                len(rows) - len(latest),
                reason,
                time_limit,
                time_note,
            )
        )
    return tuple(reports), tuple(statuses), tuple(issues)


@dataclass(frozen=True, slots=True)
class VerifiedRun:
    instance: str
    algorithm: str
    source: str
    status: str
    score: float | None = None
    coverage: float | None = None
    efficiency: float | None = None
    reason: str = ""


def verify_solution_files(
    root: str | Path,
    sources: Iterable[InstanceSource],
    instance_digests: dict[str, str],
    load_instance: Callable[[InstanceSource], Instance],
    cache: AnalysisCache,
) -> tuple[VerifiedRun, ...]:
    """Validate and score every published solution file of the given sources."""

    repository = Path(root)
    source_list = tuple(sources)
    folders_by_set = {
        set_id: algorithm_output_folders(repository, set_id)
        for set_id in {source.group for source in source_list}
    }
    verified = []
    for source in source_list:
        for folder, _ in folders_by_set.get(source.group, ()):
            path = solution_path(repository, source, folder)
            if path is None or not path.is_file():
                continue
            algorithm = normalize_algorithm(folder)
            relative = _relative(repository, path)
            solution_digest = file_digest(path)
            instance_digest = instance_digests[source.name]
            entry = cache.solution(instance_digest, solution_digest)
            if entry is None:
                try:
                    result = score_solution_file(
                        load_instance(source),
                        path,
                        instance_name=source.name,
                        algorithm=algorithm,
                    )
                    entry = {
                        "status": VALID,
                        "score": result.score,
                        "coverage": result.coverage,
                        "efficiency": result.efficiency,
                    }
                except (OSError, ValueError) as error:
                    entry = {"status": INVALID, "reason": str(error)}
                cache.store_solution(instance_digest, solution_digest, entry)
            verified.append(
                VerifiedRun(
                    instance=source.name,
                    algorithm=algorithm,
                    source=relative,
                    status=entry["status"],
                    score=entry.get("score"),
                    coverage=entry.get("coverage"),
                    efficiency=entry.get("efficiency"),
                    reason=entry.get("reason", ""),
                )
            )
    return tuple(verified)


def _preference(report: ReportedRun) -> tuple[bool, str]:
    return (report.time_limit_seconds is None, report.source)


def merge_runs(
    verified: Iterable[VerifiedRun],
    reports: Iterable[ReportedRun],
) -> tuple[tuple[RunOutcome, ...], tuple[RunConflict, ...], dict[str, float]]:
    """One outcome per pair, every disagreement as a conflict, and bounds."""

    verified_by_key = {(run.instance, run.algorithm): run for run in verified}
    reports_by_key: dict[tuple[str, str], list[ReportedRun]] = {}
    upper_bounds: dict[str, float] = {}
    for report in reports:
        reports_by_key.setdefault((report.instance, report.algorithm), []).append(report)
        if report.upper_bound is not None:
            current = upper_bounds.get(report.instance)
            upper_bounds[report.instance] = (
                report.upper_bound if current is None else min(current, report.upper_bound)
            )

    outcomes = []
    conflicts = []
    for key in sorted(set(verified_by_key) | set(reports_by_key)):
        instance, algorithm = key
        checked = verified_by_key.get(key)
        logged = sorted(reports_by_key.get(key, ()), key=_preference)
        valid_logged = [report for report in logged if report.status == VALID]

        if checked is not None and checked.status == VALID:
            matching = next(
                (
                    report
                    for report in valid_logged
                    if abs(report.score - checked.score) <= SCORE_TOLERANCE
                ),
                None,
            )
            outcomes.append(
                RunOutcome(
                    instance=instance,
                    algorithm=algorithm,
                    status=VALID,
                    evidence=VERIFIED,
                    source=checked.source,
                    score=checked.score,
                    coverage=checked.coverage,
                    efficiency=checked.efficiency,
                    seconds=matching.seconds if matching else None,
                    seconds_source=matching.source if matching else "",
                    time_limit_seconds=matching.time_limit_seconds if matching else None,
                )
            )
            for report in valid_logged:
                if abs(report.score - checked.score) > SCORE_TOLERANCE:
                    conflicts.append(
                        RunConflict(
                            instance,
                            algorithm,
                            "score_mismatch",
                            CONFLICT_ERROR,
                            f"solution file scores {checked.score:.6f}; "
                            f"{report.source} reports {report.score:.6f}",
                        )
                    )
            for report in logged:
                if report.status != VALID:
                    conflicts.append(
                        RunConflict(
                            instance,
                            algorithm,
                            "status_differs",
                            CONFLICT_INFO,
                            f"a valid solution is published, but {report.source} "
                            f"reports {report.status}"
                            + (f" ({report.note})" if report.note else ""),
                        )
                    )
            continue

        if checked is not None:
            outcomes.append(
                RunOutcome(
                    instance=instance,
                    algorithm=algorithm,
                    status=INVALID,
                    evidence=VERIFIED,
                    source=checked.source,
                    note=checked.reason,
                )
            )
            for report in valid_logged:
                conflicts.append(
                    RunConflict(
                        instance,
                        algorithm,
                        "published_solution_invalid",
                        CONFLICT_ERROR,
                        f"the published solution is invalid for the current instance "
                        f"({checked.reason}); {report.source} reports VALID "
                        f"{report.score:.6f}",
                    )
                )
            continue

        primary = logged[0]
        outcomes.append(
            RunOutcome(
                instance=instance,
                algorithm=algorithm,
                status=primary.status,
                evidence=REPORTED,
                source=primary.source,
                score=primary.score if primary.status == VALID else None,
                coverage=primary.coverage if primary.status == VALID else None,
                efficiency=primary.efficiency if primary.status == VALID else None,
                seconds=primary.seconds,
                seconds_source=primary.source if primary.seconds is not None else "",
                time_limit_seconds=primary.time_limit_seconds,
                note=primary.note,
            )
        )
        for report in logged[1:]:
            if report.status != primary.status:
                conflicts.append(
                    RunConflict(
                        instance,
                        algorithm,
                        "status_differs",
                        CONFLICT_INFO,
                        f"{primary.source} reports {primary.status}; "
                        f"{report.source} reports {report.status}",
                    )
                )
            elif (
                report.status == VALID
                and abs(report.score - primary.score) > SCORE_TOLERANCE
            ):
                conflicts.append(
                    RunConflict(
                        instance,
                        algorithm,
                        "score_mismatch",
                        CONFLICT_ERROR,
                        f"{primary.source} reports {primary.score:.6f}; "
                        f"{report.source} reports {report.score:.6f}",
                    )
                )

    for instance, bound in sorted(upper_bounds.items()):
        for outcome in outcomes:
            if (
                outcome.instance == instance
                and outcome.status == VALID
                and outcome.score > bound + SCORE_TOLERANCE
            ):
                conflicts.append(
                    RunConflict(
                        instance,
                        outcome.algorithm,
                        "above_upper_bound",
                        CONFLICT_ERROR,
                        f"score {outcome.score:.6f} exceeds the published upper "
                        f"bound {bound:.6f}",
                    )
                )
    return tuple(outcomes), tuple(conflicts), upper_bounds


def scan_run_outcomes(
    root: str | Path,
    sources: Iterable[InstanceSource],
    instance_digests: dict[str, str],
    load_instance: Callable[[InstanceSource], Instance],
    cache: AnalysisCache | None = None,
) -> RunOutcomeScan:
    """Discover, verify and merge every published run of the given instances."""

    source_list = tuple(sources)
    store = cache if cache is not None else AnalysisCache()
    reports, logs, issues = read_run_logs(root, source_list)
    verified = verify_solution_files(
        root, source_list, instance_digests, load_instance, store
    )
    outcomes, conflicts, bounds = merge_runs(verified, reports)
    return RunOutcomeScan(outcomes, conflicts, logs, bounds, issues)


__all__ = [
    "CONFLICT_ERROR",
    "CONFLICT_INFO",
    "ReportedRun",
    "RunConflict",
    "RunLogStatus",
    "RunOutcomeScan",
    "VerifiedRun",
    "discover_run_logs",
    "merge_runs",
    "read_run_logs",
    "scan_run_outcomes",
    "verify_solution_files",
]
