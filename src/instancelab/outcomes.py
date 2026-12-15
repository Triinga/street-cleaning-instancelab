"""Run outcomes and comparable performance measures across instance sets.

A run outcome is what happened when one algorithm was run on one instance:
a valid scored solution, an invalid solution, a failure or a timeout. Keeping
failures and timeouts as data, instead of dropping the pair, is what lets
performance be compared on instances where some algorithms do not finish.

Raw scores are not comparable across instance sets: the hardened instances
cap every solver at about 0.48 while the original cities reach 1.0. The
measures here are therefore relative to the instance:

``rel_best``
    score divided by the best valid score any algorithm reached on the
    instance;
``rel_bound``
    score divided by a provable upper bound on the score, where one was
    published;
``good``
    a valid score within a relative tolerance ``epsilon`` of the best.

These are descriptive measures of the published runs. They do not claim
that the best published score is optimal unless ``rel_bound`` shows it.
"""

from dataclasses import dataclass, field
from math import isfinite
from statistics import median
from typing import Iterable, Mapping

VALID = "VALID"
INVALID = "INVALID"
FAILED = "FAILED"
TIMEOUT = "TIMEOUT"
MISSING = "MISSING"
RUN_STATUSES = (VALID, INVALID, FAILED, TIMEOUT)
CELL_STATUSES = RUN_STATUSES + (MISSING,)

VERIFIED = "verified"
REPORTED = "reported"
EVIDENCE_LEVELS = (VERIFIED, REPORTED)

DEFAULT_GOOD_EPSILON = 0.01


class OutcomeError(ValueError):
    """Raised when run outcomes cannot form a consistent comparison."""


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """One algorithm run on one instance, with where its values came from.

    ``evidence`` is ``verified`` when InstanceLab validated and scored the
    published solution file itself, and ``reported`` when the values come
    only from a run log. ``time_limit_seconds`` is the documented cap of the
    run that produced ``status`` and ``seconds``, when one is known.
    """

    instance: str
    algorithm: str
    status: str
    evidence: str
    source: str
    score: float | None = None
    coverage: float | None = None
    efficiency: float | None = None
    seconds: float | None = None
    seconds_source: str = ""
    time_limit_seconds: float | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.status not in RUN_STATUSES:
            raise OutcomeError(f"Unknown run status {self.status!r}")
        if self.evidence not in EVIDENCE_LEVELS:
            raise OutcomeError(f"Unknown evidence level {self.evidence!r}")
        if self.status == VALID:
            if self.score is None:
                raise OutcomeError("A valid run outcome needs a score")
        for name in ("score", "coverage", "efficiency"):
            value = getattr(self, name)
            if value is not None and not (isfinite(value) and 0.0 <= value <= 1.0):
                raise OutcomeError(f"{name} must be finite in [0, 1], got {value!r}")
        for name in ("seconds", "time_limit_seconds"):
            value = getattr(self, name)
            if value is not None and not (isfinite(value) and value >= 0.0):
                raise OutcomeError(f"{name} must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class OutcomeCell:
    """Relative performance of one algorithm on one instance."""

    instance: str
    algorithm: str
    status: str
    evidence: str = ""
    score: float | None = None
    seconds: float | None = None
    rel_best: float | None = None
    rel_bound: float | None = None
    good: bool | None = None


@dataclass(frozen=True, slots=True)
class InstanceOutcomeSummary:
    """How the algorithm portfolio fared on one instance.

    ``near_best_count`` counts the valid runs within ``epsilon`` of the best
    score. When almost every algorithm is near the best, the instance does not
    separate the algorithms by score, whatever its absolute score level.
    """

    instance: str
    attempted: int
    valid: int
    best_score: float | None
    best_algorithms: tuple[str, ...]
    near_best_count: int
    upper_bound: float | None
    best_rel_bound: float | None

    @property
    def near_best_share(self) -> float | None:
        """Fraction of the attempted algorithms that are near the best.

        Close to 1, the instance does not separate the portfolio; close to
        ``1 / attempted``, one algorithm stands out.
        """

        return self.near_best_count / self.attempted if self.attempted else None


@dataclass(frozen=True, slots=True)
class AlgorithmOutcomeSummary:
    algorithm: str
    attempted: int
    status_counts: tuple[tuple[str, int], ...]
    good_count: int
    mean_rel_best: float | None
    median_seconds: float | None

    def count(self, status: str) -> int:
        return dict(self.status_counts).get(status, 0)


@dataclass(frozen=True, slots=True)
class OutcomeAnalysis:
    """Complete instance-by-algorithm outcome matrix with relative measures."""

    instances: tuple[str, ...]
    algorithms: tuple[str, ...]
    epsilon: float
    cells: tuple[tuple[OutcomeCell, ...], ...]
    instance_summaries: tuple[InstanceOutcomeSummary, ...]
    algorithm_summaries: tuple[AlgorithmOutcomeSummary, ...]
    upper_bounds: Mapping[str, float] = field(default_factory=dict)

    def cell(self, instance: str, algorithm: str) -> OutcomeCell:
        row = self.instances.index(instance)
        column = self.algorithms.index(algorithm)
        return self.cells[row][column]

    def cell_rows(self) -> tuple[dict[str, object], ...]:
        """One flat record per (instance, algorithm), for tables and CSV."""

        return tuple(
            {
                "instance": cell.instance,
                "algorithm": cell.algorithm,
                "status": cell.status,
                "evidence": cell.evidence,
                "score": cell.score,
                "rel_best": cell.rel_best,
                "rel_bound": cell.rel_bound,
                "good": cell.good,
                "seconds": cell.seconds,
            }
            for row in self.cells
            for cell in row
        )

    def instance_rows(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "instance": summary.instance,
                "attempted": summary.attempted,
                "valid": summary.valid,
                "best_score": summary.best_score,
                "best_algorithms": ", ".join(summary.best_algorithms),
                "near_best_count": summary.near_best_count,
                "near_best_share": summary.near_best_share,
                "upper_bound": summary.upper_bound,
                "best_rel_bound": summary.best_rel_bound,
            }
            for summary in self.instance_summaries
        )

    def algorithm_rows(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "algorithm": summary.algorithm,
                "attempted": summary.attempted,
                **{status.lower(): summary.count(status) for status in CELL_STATUSES},
                "good": summary.good_count,
                "mean_rel_best": summary.mean_rel_best,
                "median_seconds": summary.median_seconds,
            }
            for summary in self.algorithm_summaries
        )


def analyze_outcomes(
    instances: Iterable[str],
    outcomes: Iterable[RunOutcome],
    *,
    upper_bounds: Mapping[str, float] | None = None,
    algorithms: Iterable[str] | None = None,
    epsilon: float = DEFAULT_GOOD_EPSILON,
) -> OutcomeAnalysis:
    """Build the outcome matrix and relative performance measures.

    Every (instance, algorithm) pair without an outcome becomes ``MISSING``:
    it was not run or not published, which is different from a failed run.
    Outcomes for instances outside ``instances`` are ignored, so the matrix
    can be restricted to the instance sets selected for analysis.
    """

    if not (isfinite(epsilon) and 0.0 <= epsilon < 1.0):
        raise OutcomeError("epsilon must be in [0, 1)")
    instance_names = tuple(instances)
    if len(set(instance_names)) != len(instance_names):
        raise OutcomeError("Instance names must be unique")
    selected = set(instance_names)
    rows = [outcome for outcome in outcomes if outcome.instance in selected]
    keys = [(outcome.instance, outcome.algorithm) for outcome in rows]
    if len(keys) != len(set(keys)):
        raise OutcomeError("Run outcomes contain duplicate instance/algorithm pairs")
    if algorithms is None:
        algorithm_names = tuple(sorted({outcome.algorithm for outcome in rows}))
    else:
        algorithm_names = tuple(algorithms)
    bounds = dict(upper_bounds or {})
    by_key = {(outcome.instance, outcome.algorithm): outcome for outcome in rows}

    cells: list[tuple[OutcomeCell, ...]] = []
    instance_summaries = []
    for instance in instance_names:
        present = [
            by_key[(instance, algorithm)]
            for algorithm in algorithm_names
            if (instance, algorithm) in by_key
        ]
        valid_scores = {
            outcome.algorithm: outcome.score
            for outcome in present
            if outcome.status == VALID and outcome.score is not None
        }
        best = max(valid_scores.values()) if valid_scores else None
        bound = bounds.get(instance)
        threshold = None if best is None else best * (1.0 - epsilon)

        row = []
        for algorithm in algorithm_names:
            outcome = by_key.get((instance, algorithm))
            if outcome is None:
                row.append(OutcomeCell(instance, algorithm, MISSING))
                continue
            score = outcome.score if outcome.status == VALID else None
            rel_best = None
            rel_bound = None
            good = False
            if score is not None:
                rel_best = score / best if best else 1.0
                if bound:
                    rel_bound = score / bound
                good = score >= threshold - 1e-12
            row.append(
                OutcomeCell(
                    instance,
                    algorithm,
                    outcome.status,
                    outcome.evidence,
                    score,
                    outcome.seconds,
                    rel_best,
                    rel_bound,
                    good,
                )
            )
        cells.append(tuple(row))
        best_algorithms = tuple(
            algorithm
            for algorithm, score in valid_scores.items()
            if best is not None and score >= best - 1e-12
        )
        instance_summaries.append(
            InstanceOutcomeSummary(
                instance=instance,
                attempted=len(present),
                valid=len(valid_scores),
                best_score=best,
                best_algorithms=best_algorithms,
                near_best_count=sum(1 for cell in row if cell.good),
                upper_bound=bound,
                best_rel_bound=(best / bound) if best is not None and bound else None,
            )
        )

    algorithm_summaries = []
    for column, algorithm in enumerate(algorithm_names):
        column_cells = [row[column] for row in cells]
        counts = {status: 0 for status in CELL_STATUSES}
        for cell in column_cells:
            counts[cell.status] += 1
        relative = [cell.rel_best for cell in column_cells if cell.rel_best is not None]
        seconds = [
            cell.seconds
            for cell in column_cells
            if cell.status == VALID and cell.seconds is not None
        ]
        algorithm_summaries.append(
            AlgorithmOutcomeSummary(
                algorithm=algorithm,
                attempted=len(column_cells) - counts[MISSING],
                status_counts=tuple(counts.items()),
                good_count=sum(1 for cell in column_cells if cell.good),
                mean_rel_best=(sum(relative) / len(relative)) if relative else None,
                median_seconds=float(median(seconds)) if seconds else None,
            )
        )

    return OutcomeAnalysis(
        instances=instance_names,
        algorithms=algorithm_names,
        epsilon=epsilon,
        cells=tuple(cells),
        instance_summaries=tuple(instance_summaries),
        algorithm_summaries=tuple(algorithm_summaries),
        upper_bounds={key: value for key, value in bounds.items() if key in selected},
    )


FAILED_PERFORMANCE = 0.0
"""Relative performance given to a timeout, failure or invalid solution."""


def relative_performance_matrix(
    analysis: OutcomeAnalysis,
    instances: Iterable[str] | None = None,
) -> tuple[tuple[str, ...], tuple[tuple[float, ...], ...], tuple[str, ...]]:
    """Score relative to the best per instance, for every fully run algorithm.

    Returns ``(algorithms, rows, left_out)``. A valid run contributes its
    ``rel_best``; a timeout, failure or invalid solution contributes
    :data:`FAILED_PERFORMANCE`. Algorithms with an unpublished pair are left
    out, because a projection or toolkit needs a value for every instance.
    """

    names = tuple(analysis.instances if instances is None else instances)
    left_out = tuple(
        algorithm
        for algorithm in analysis.algorithms
        if any(analysis.cell(name, algorithm).status == MISSING for name in names)
    )
    algorithms = tuple(a for a in analysis.algorithms if a not in left_out)
    rows = tuple(
        tuple(
            analysis.cell(name, algorithm).rel_best
            if analysis.cell(name, algorithm).status == VALID
            else FAILED_PERFORMANCE
            for algorithm in algorithms
        )
        for name in names
    )
    return algorithms, rows, left_out
