"""Binary performance targets: what "good" means for one algorithm on one instance.

Instance Space Analysis needs a yes/no label per (instance, algorithm) to draw
footprints and train predictors. On the class data the best solvers tie on
score almost everywhere, so a single score threshold separates little. Three
targets are offered, each answering a different question:

``near_best``
    Is the run valid and within ``epsilon`` of the best published score on
    the instance? (Quality.)
``finished``
    Did the run produce a valid solution at all, instead of a timeout, a
    failure or an invalid solution? (Reliability under the time cap.)
``fast_near_best``
    Is the run near the best *and* not much slower than the fastest near-best
    run on the instance? (Quality at low cost.)

A label is ``None`` when it cannot be decided: the pair was never run
(``MISSING``), or a speed comparison lacks the run time. Unknown labels are
left out of footprints and statistics rather than counted as failures.
"""

from dataclasses import dataclass
from math import isfinite

from .outcomes import MISSING, VALID, OutcomeAnalysis


class TargetError(ValueError):
    """Raised for an unknown target or invalid target parameters."""


@dataclass(frozen=True, slots=True)
class PerformanceTarget:
    id: str
    label: str
    question: str


TARGETS: tuple[PerformanceTarget, ...] = (
    PerformanceTarget(
        "near_best",
        "Near-best score",
        "Valid and within the near-best tolerance of the best score on the instance.",
    ),
    PerformanceTarget(
        "finished",
        "Finished with a valid solution",
        "Produced a valid solution, not a timeout, failure or invalid solution.",
    ),
    PerformanceTarget(
        "fast_near_best",
        "Near-best and fast",
        "Near-best, and at most the speed factor slower than the fastest "
        "near-best run on the instance (or one second slower, whichever is larger).",
    ),
)
TARGET_IDS = tuple(target.id for target in TARGETS)
DEFAULT_SPEED_FACTOR = 2.0
SPEED_SLACK_SECONDS = 1.0


@dataclass(frozen=True, slots=True)
class AlgorithmTargetCounts:
    algorithm: str
    good: int
    not_good: int
    unknown: int

    @property
    def good_share(self) -> float | None:
        decided = self.good + self.not_good
        return self.good / decided if decided else None


@dataclass(frozen=True, slots=True)
class TargetMatrix:
    """Labels per (instance, algorithm) for one target."""

    target: str
    instances: tuple[str, ...]
    algorithms: tuple[str, ...]
    labels: tuple[tuple[bool | None, ...], ...]

    def label(self, instance: str, algorithm: str) -> bool | None:
        return self.labels[self.instances.index(instance)][self.algorithms.index(algorithm)]

    def column(self, algorithm: str) -> tuple[bool | None, ...]:
        index = self.algorithms.index(algorithm)
        return tuple(row[index] for row in self.labels)

    def counts(self) -> tuple[AlgorithmTargetCounts, ...]:
        result = []
        for algorithm in self.algorithms:
            column = self.column(algorithm)
            result.append(
                AlgorithmTargetCounts(
                    algorithm,
                    sum(1 for value in column if value is True),
                    sum(1 for value in column if value is False),
                    sum(1 for value in column if value is None),
                )
            )
        return tuple(result)

    def rows(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {"instance": instance, **dict(zip(self.algorithms, row, strict=True))}
            for instance, row in zip(self.instances, self.labels, strict=True)
        )


def target(target_id: str) -> PerformanceTarget:
    for candidate in TARGETS:
        if candidate.id == target_id:
            return candidate
    raise TargetError(f"Unknown performance target {target_id!r}")


def build_target_matrix(
    analysis: OutcomeAnalysis,
    target_id: str,
    *,
    speed_factor: float = DEFAULT_SPEED_FACTOR,
) -> TargetMatrix:
    """Label every cell of an outcome analysis for one target."""

    target(target_id)
    if not (isfinite(speed_factor) and speed_factor >= 1.0):
        raise TargetError("speed_factor must be at least 1")

    labels = []
    for row in analysis.cells:
        if target_id == "near_best":
            labels.append(tuple(cell.good for cell in row))
            continue
        if target_id == "finished":
            labels.append(
                tuple(None if cell.status == MISSING else cell.status == VALID for cell in row)
            )
            continue
        timed = [cell.seconds for cell in row if cell.good and cell.seconds is not None]
        limit = None
        if timed:
            fastest = min(timed)
            limit = max(fastest * speed_factor, fastest + SPEED_SLACK_SECONDS)
        values: list[bool | None] = []
        for cell in row:
            if cell.good is None:
                values.append(None)
            elif not cell.good:
                values.append(False)
            elif cell.seconds is None or limit is None:
                values.append(None)
            else:
                values.append(cell.seconds <= limit)
        labels.append(tuple(values))

    return TargetMatrix(target_id, analysis.instances, analysis.algorithms, tuple(labels))
