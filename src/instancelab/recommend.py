"""Recommend an algorithm for a new instance, and test how well that works.

For one performance target (see :mod:`instancelab.targets`), the recommender
estimates for every algorithm the chance that it is *good* on the new
instance:

* algorithms with at least :data:`~instancelab.explain.MIN_CLASS_SIZE` good
  and not-good reference instances get the regularized logistic model of
  :mod:`instancelab.explain`, trained on the standardized features;
* the others get their track record, the smoothed share of reference
  instances where they were good, ``(good + 1) / (decided + 2)``.

The algorithm with the highest chance is recommended. The most similar
reference instances (Euclidean distance on the standardized features) are
reported with the algorithms that were good on them, so the user can see
what the recommendation rests on. If even the closest reference instance is
farther away than any reference instance is from its closest instance of
*another* road network, the new instance is flagged as unfamiliar: the
recommendation is then an extrapolation.

:func:`evaluate_by_network` checks the recommender honestly: every road
network is held out in turn (all its variants together), the recommender is
built from the other networks only and must choose an algorithm for each
held-out instance. Its hit rate is compared with always choosing the single
algorithm with the best track record, with choosing an algorithm at random,
and with the best possible choice.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .analysis import (
    PERFORMANCE_FEATURES,
    AnalysisError,
    AnalysisFeature,
    FeatureTable,
    _transform,
)
from .explain import DEFAULT_RIDGE, MIN_CLASS_SIZE, _sigmoid, fit_logistic
from .targets import TargetMatrix

DEFAULT_NEIGHBOURS = 3
MODEL = "model"
TRACK_RECORD = "track record"


@dataclass(frozen=True, slots=True)
class AlgorithmChance:
    algorithm: str
    probability: float
    method: str
    good: int
    decided: int

    @property
    def track_record(self) -> float:
        return (self.good + 1) / (self.decided + 2)


@dataclass(frozen=True, slots=True)
class Neighbour:
    instance: str
    network: str
    distance: float
    good_algorithms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Recommendation:
    target: str
    chances: tuple[AlgorithmChance, ...]
    neighbours: tuple[Neighbour, ...]
    familiar_limit: float = float("inf")

    @property
    def familiar(self) -> bool:
        """Whether a reference instance is about as close as known networks are."""

        return not self.neighbours or self.neighbours[0].distance <= self.familiar_limit

    @property
    def algorithm(self) -> str:
        return self.chances[0].algorithm

    def rows(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "rank": rank,
                "algorithm": chance.algorithm,
                "chance_good": chance.probability,
                "based_on": chance.method,
                "good_on_reference": f"{chance.good}/{chance.decided}",
            }
            for rank, chance in enumerate(self.chances, start=1)
        )

    def neighbour_rows(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "instance": neighbour.instance,
                "network": neighbour.network,
                "distance": neighbour.distance,
                "good_algorithms": ", ".join(neighbour.good_algorithms) or "none",
                f"{self.algorithm}_good": self.algorithm in neighbour.good_algorithms,
            }
            for neighbour in self.neighbours
        )


def transformed_rows(
    table: FeatureTable,
    features: tuple[AnalysisFeature, ...] = PERFORMANCE_FEATURES,
) -> np.ndarray:
    """Selected features after their documented transformation, unscaled."""

    missing = [feature.name for feature in features if feature.name not in table.feature_names]
    if missing:
        raise AnalysisError(f"Feature table is missing columns: {missing}")
    indices = [table.feature_names.index(feature.name) for feature in features]
    return np.array(
        [
            [
                _transform(row[index], feature.transformation, feature.name)
                for index, feature in zip(indices, features, strict=True)
            ]
            for row in table.values
        ],
        dtype=float,
    ).reshape(len(table.values), len(features))


class Recommender:
    """Per-algorithm chance models fitted on reference instances."""

    def __init__(
        self,
        values: np.ndarray,
        matrix: TargetMatrix,
        networks: Sequence[str],
        *,
        ridge: float = DEFAULT_RIDGE,
        neighbours: int = DEFAULT_NEIGHBOURS,
    ) -> None:
        if len(values) != len(matrix.instances) or len(networks) != len(matrix.instances):
            raise ValueError("Feature rows, networks and target matrix must align")
        if not matrix.algorithms:
            raise ValueError("No algorithms to recommend from")
        if len(values) < 2:
            raise ValueError("At least two reference instances are required")
        self.target = matrix.target
        self.instances = matrix.instances
        self.networks = tuple(networks)
        self.labels = matrix.labels
        self.algorithms = matrix.algorithms
        self.neighbour_count = neighbours
        self.mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale[scale == 0.0] = 1.0
        self.scale = scale
        self.reference = (values - self.mean) / scale
        self.familiar_limit = _familiar_limit(self.reference, self.networks)

        self.models: dict[str, np.ndarray | None] = {}
        self.counts: dict[str, tuple[int, int]] = {}
        for algorithm in self.algorithms:
            column = matrix.column(algorithm)
            decided = [index for index, label in enumerate(column) if label is not None]
            labels = np.array([bool(column[index]) for index in decided], dtype=float)
            good = int(labels.sum())
            self.counts[algorithm] = (good, len(decided))
            if min(good, len(decided) - good) >= MIN_CLASS_SIZE:
                self.models[algorithm] = fit_logistic(self.reference[decided], labels, ridge)
            else:
                self.models[algorithm] = None

    def track_record_best(self) -> str:
        """The algorithm one would pick without looking at the instance."""

        return max(
            self.algorithms,
            key=lambda name: (
                (self.counts[name][0] + 1) / (self.counts[name][1] + 2),
                -self.algorithms.index(name),
            ),
        )

    def recommend_values(self, values: np.ndarray) -> Recommendation:
        point = (np.asarray(values, dtype=float) - self.mean) / self.scale
        if point.shape != self.mean.shape:
            raise ValueError("The new instance has the wrong number of features")
        chances = []
        for algorithm in self.algorithms:
            good, decided = self.counts[algorithm]
            weights = self.models[algorithm]
            if weights is None:
                probability, method = (good + 1) / (decided + 2), TRACK_RECORD
            else:
                probability = float(_sigmoid(weights[0] + point @ weights[1:]))
                method = MODEL
            chances.append(AlgorithmChance(algorithm, probability, method, good, decided))
        chances.sort(
            key=lambda chance: (
                -chance.probability,
                -chance.track_record,
                self.algorithms.index(chance.algorithm),
            )
        )

        distances = np.sqrt(((self.reference - point) ** 2).sum(axis=1))
        nearest = np.argsort(distances, kind="stable")[: self.neighbour_count]
        neighbours = tuple(
            Neighbour(
                self.instances[index],
                self.networks[index],
                float(distances[index]),
                tuple(
                    algorithm
                    for algorithm, label in zip(self.algorithms, self.labels[index], strict=True)
                    if label is True
                ),
            )
            for index in nearest
        )
        return Recommendation(self.target, tuple(chances), neighbours, self.familiar_limit)


def _familiar_limit(reference: np.ndarray, networks: Sequence[str]) -> float:
    """Largest distance from a reference instance to its closest other network."""

    limit = 0.0
    for index, point in enumerate(reference):
        others = [i for i, network in enumerate(networks) if network != networks[index]]
        if others:
            distances = np.sqrt(((reference[others] - point) ** 2).sum(axis=1))
            limit = max(limit, float(distances.min()))
    return limit if limit > 0.0 else float("inf")


def fit_recommender(
    table: FeatureTable,
    matrix: TargetMatrix,
    networks: Sequence[str],
    features: tuple[AnalysisFeature, ...] = PERFORMANCE_FEATURES,
    *,
    ridge: float = DEFAULT_RIDGE,
) -> Recommender:
    return Recommender(transformed_rows(table, features), matrix, networks, ridge=ridge)


def recommend(
    recommender: Recommender,
    table: FeatureTable,
    features: tuple[AnalysisFeature, ...] = PERFORMANCE_FEATURES,
) -> Recommendation:
    """Recommend an algorithm for the single instance in ``table``."""

    if len(table.values) != 1:
        raise ValueError("Recommend for exactly one instance at a time")
    return recommender.recommend_values(transformed_rows(table, features)[0])


def _without_network(
    values: np.ndarray,
    matrix: TargetMatrix,
    networks: Sequence[str],
    held_out: str,
    ridge: float,
) -> Recommender:
    train = [i for i, network in enumerate(networks) if network != held_out]
    fold = TargetMatrix(
        matrix.target,
        tuple(matrix.instances[i] for i in train),
        matrix.algorithms,
        tuple(matrix.labels[i] for i in train),
    )
    return Recommender(values[train], fold, [networks[i] for i in train], ridge=ridge)


def recommend_held_out(
    table: FeatureTable,
    matrix: TargetMatrix,
    networks: Sequence[str],
    instance: str,
    features: tuple[AnalysisFeature, ...] = PERFORMANCE_FEATURES,
    *,
    ridge: float = DEFAULT_RIDGE,
) -> Recommendation:
    """Recommend for a reference instance as if its road network were new."""

    values = transformed_rows(table, features)
    if len(values) != len(matrix.instances) or len(networks) != len(matrix.instances):
        raise ValueError("Feature rows, networks and target matrix must align")
    index = matrix.instances.index(instance)
    recommender = _without_network(values, matrix, tuple(networks), networks[index], ridge)
    return recommender.recommend_values(values[index])


@dataclass(frozen=True, slots=True)
class HeldOutChoice:
    instance: str
    network: str
    recommended: str
    recommended_good: bool | None
    single_best: str
    single_best_good: bool | None
    random_good: float
    any_good: bool


@dataclass(frozen=True, slots=True)
class RecommendationEvaluation:
    target: str
    choices: tuple[HeldOutChoice, ...]
    networks: int

    def _rate(self, values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    @property
    def recommended_hit_rate(self) -> float | None:
        return self._rate(
            [float(c.recommended_good) for c in self.choices if c.recommended_good is not None]
        )

    @property
    def single_best_hit_rate(self) -> float | None:
        return self._rate(
            [float(c.single_best_good) for c in self.choices if c.single_best_good is not None]
        )

    @property
    def random_hit_rate(self) -> float | None:
        return self._rate([c.random_good for c in self.choices])

    @property
    def best_possible_rate(self) -> float | None:
        return self._rate([float(c.any_good) for c in self.choices])

    @property
    def unknown(self) -> int:
        return sum(1 for c in self.choices if c.recommended_good is None)

    def summary_rows(self) -> tuple[dict[str, object], ...]:
        return (
            {"strategy": "Recommended by InstanceLab", "hit_rate": self.recommended_hit_rate},
            {"strategy": "Always the best track record", "hit_rate": self.single_best_hit_rate},
            {"strategy": "Random algorithm (expected)", "hit_rate": self.random_hit_rate},
            {"strategy": "Best possible choice", "hit_rate": self.best_possible_rate},
        )

    def rows(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "instance": c.instance,
                "network": c.network,
                "recommended": c.recommended,
                "recommended_good": c.recommended_good,
                "best_track_record": c.single_best,
                "best_track_record_good": c.single_best_good,
                "some_algorithm_good": c.any_good,
            }
            for c in self.choices
        )


def evaluate_by_network(
    table: FeatureTable,
    matrix: TargetMatrix,
    networks: Sequence[str],
    features: tuple[AnalysisFeature, ...] = PERFORMANCE_FEATURES,
    *,
    ridge: float = DEFAULT_RIDGE,
) -> RecommendationEvaluation:
    """Leave-one-network-out test of the recommender against simple rules."""

    values = transformed_rows(table, features)
    if len(values) != len(matrix.instances) or len(networks) != len(matrix.instances):
        raise ValueError("Feature rows, networks and target matrix must align")
    network_ids = tuple(networks)
    unique = sorted(set(network_ids))
    if len(unique) < 2:
        raise ValueError("At least two road networks are required")

    choices: dict[int, HeldOutChoice] = {}
    for held_out in unique:
        test = [i for i, network in enumerate(network_ids) if network == held_out]
        recommender = _without_network(values, matrix, network_ids, held_out, ridge)
        single_best = recommender.track_record_best()
        for i in test:
            row = dict(zip(matrix.algorithms, matrix.labels[i], strict=True))
            decided = [label for label in row.values() if label is not None]
            if not decided:
                continue
            chosen = recommender.recommend_values(values[i]).algorithm
            choices[i] = HeldOutChoice(
                matrix.instances[i],
                network_ids[i],
                chosen,
                row[chosen],
                single_best,
                row[single_best],
                sum(decided) / len(decided),
                any(decided),
            )
    return RecommendationEvaluation(
        matrix.target,
        tuple(choices[i] for i in sorted(choices)),
        len(unique),
    )
