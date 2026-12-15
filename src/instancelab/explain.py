"""Which instance characteristics separate good from not-good performance.

Two complementary views, for one performance target (see
:mod:`instancelab.targets`):

**Feature effects** (descriptive). For every feature and algorithm, the AUC
is the probability that a randomly chosen instance where the algorithm is
good has a higher feature value than one where it is not good (ties count
half). 0.5 means the feature does not separate the two groups; values towards
1 or 0 mean good instances tend to have higher or lower values.

**Prediction by held-out road network** (validation). For every algorithm a
small L2-regularized logistic regression predicts good / not good from the
standardized features. It is evaluated by *leave-one-network-out*: all
variants of one city (real, realistic, hardened) or of one synthetic base are
held out together, the model is trained on the remaining networks and
predicts the held-out ones. Holding out single instances would leak, because
the variants of one network share most of their structure. The result is
compared with a baseline that always predicts the majority class, whose
balanced accuracy is 0.5 by definition.

With 39 instances from 15 networks this is a sanity check of whether the
features carry the signal at all, not a production-quality predictor.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .analysis import PERFORMANCE_FEATURES, AnalysisFeature, FeatureTable, preprocess_for_pca
from .targets import TargetMatrix

MIN_CLASS_SIZE = 3
"""Fewer good (or not-good) instances than this are not modelled."""

DEFAULT_RIDGE = 1.0


@dataclass(frozen=True, slots=True)
class FeatureEffect:
    feature: str
    algorithm: str
    auc: float | None
    good: int
    not_good: int


@dataclass(frozen=True, slots=True)
class NetworkHoldoutResult:
    """Leave-one-network-out evaluation for one algorithm."""

    algorithm: str
    decided: int
    good: int
    networks: int
    status: str
    accuracy: float | None = None
    balanced_accuracy: float | None = None
    baseline_accuracy: float | None = None
    baseline_balanced_accuracy: float | None = None
    weights: tuple[tuple[str, float], ...] = ()

    @property
    def improvement(self) -> float | None:
        if self.balanced_accuracy is None or self.baseline_balanced_accuracy is None:
            return None
        return self.balanced_accuracy - self.baseline_balanced_accuracy

    def row(self) -> dict[str, object]:
        top = sorted(self.weights, key=lambda item: abs(item[1]), reverse=True)[:3]
        return {
            "algorithm": self.algorithm,
            "status": self.status,
            "decided": self.decided,
            "good": self.good,
            "networks": self.networks,
            "balanced_accuracy": self.balanced_accuracy,
            "baseline_balanced_accuracy": self.baseline_balanced_accuracy,
            "improvement": self.improvement,
            "accuracy": self.accuracy,
            "baseline_accuracy": self.baseline_accuracy,
            "strongest_features": ", ".join(
                f"{name} ({'+' if weight > 0 else '−'})" for name, weight in top
            ),
        }


def transformed_features(
    table: FeatureTable,
    features: tuple[AnalysisFeature, ...] = PERFORMANCE_FEATURES,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Selected features after their documented transformation, unscaled."""

    prepared = preprocess_for_pca(table, features)
    return prepared.feature_names, np.asarray(prepared.transformed_values, dtype=float)


def auc(values: Sequence[float], labels: Sequence[bool]) -> float | None:
    """Mann-Whitney AUC of ``values`` for the ``True`` group; ties count half."""

    positive = [value for value, label in zip(values, labels) if label]
    negative = [value for value, label in zip(values, labels) if not label]
    if not positive or not negative:
        return None
    wins = 0.0
    for p in positive:
        for n in negative:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(positive) * len(negative))


def feature_effects(
    table: FeatureTable,
    matrix: TargetMatrix,
    features: tuple[AnalysisFeature, ...] = PERFORMANCE_FEATURES,
) -> tuple[FeatureEffect, ...]:
    names, values = transformed_features(table, features)
    if len(values) != len(matrix.instances):
        raise ValueError("Feature rows must align with the target matrix")
    effects = []
    for algorithm in matrix.algorithms:
        column = matrix.column(algorithm)
        decided = [index for index, label in enumerate(column) if label is not None]
        labels = [bool(column[index]) for index in decided]
        good = sum(labels)
        for feature_index, feature in enumerate(names):
            effects.append(
                FeatureEffect(
                    feature,
                    algorithm,
                    auc(values[decided, feature_index].tolist(), labels),
                    good,
                    len(labels) - good,
                )
            )
    return tuple(effects)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def fit_logistic(x: np.ndarray, y: np.ndarray, ridge: float = DEFAULT_RIDGE) -> np.ndarray:
    """L2-regularized logistic regression by Newton steps; intercept first."""

    design = np.hstack((np.ones((len(x), 1)), x))
    penalty = np.eye(design.shape[1]) * ridge
    penalty[0, 0] = 0.0
    weights = np.zeros(design.shape[1])
    for _ in range(100):
        probability = _sigmoid(design @ weights)
        gradient = design.T @ (probability - y) + penalty @ weights
        hessian = (
            design.T @ (design * (probability * (1 - probability))[:, None])
            + penalty
            + np.eye(design.shape[1]) * 1e-9
        )
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    return weights


def _standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0.0] = 1.0
    return (train - mean) / scale, (test - mean) / scale


def _balanced_accuracy(truth: list[bool], predicted: list[bool]) -> float:
    rates = []
    for value in (True, False):
        members = [p for t, p in zip(truth, predicted) if t is value]
        if members:
            rates.append(sum(1 for p in members if p is value) / len(members))
    return sum(rates) / len(rates)


def predict_by_network(
    table: FeatureTable,
    matrix: TargetMatrix,
    networks: Sequence[str],
    features: tuple[AnalysisFeature, ...] = PERFORMANCE_FEATURES,
    *,
    ridge: float = DEFAULT_RIDGE,
) -> tuple[NetworkHoldoutResult, ...]:
    """Leave-one-network-out evaluation of a logistic model per algorithm."""

    names, values = transformed_features(table, features)
    if len(values) != len(matrix.instances) or len(networks) != len(matrix.instances):
        raise ValueError("Feature rows, networks and target matrix must align")
    network_ids = tuple(networks)

    results = []
    for algorithm in matrix.algorithms:
        column = matrix.column(algorithm)
        decided = [index for index, label in enumerate(column) if label is not None]
        labels = np.array([bool(column[index]) for index in decided], dtype=float)
        good = int(labels.sum())
        groups = [network_ids[index] for index in decided]
        unique_groups = sorted(set(groups))
        base = {
            "algorithm": algorithm,
            "decided": len(decided),
            "good": good,
            "networks": len(unique_groups),
        }
        if min(good, len(decided) - good) < MIN_CLASS_SIZE or len(unique_groups) < 3:
            results.append(
                NetworkHoldoutResult(status="too few contrasting instances", **base)
            )
            continue

        x = values[decided]
        predictions: dict[int, bool] = {}
        for held_out in unique_groups:
            test = [i for i, group in enumerate(groups) if group == held_out]
            train = [i for i, group in enumerate(groups) if group != held_out]
            train_labels = labels[train]
            if train_labels.min() == train_labels.max():
                for i in test:
                    predictions[i] = bool(train_labels[0])
                continue
            x_train, x_test = _standardize(x[train], x[test])
            weights = fit_logistic(x_train, train_labels, ridge)
            probability = _sigmoid(weights[0] + x_test @ weights[1:])
            for i, value in zip(test, probability):
                predictions[i] = bool(value >= 0.5)

        truth = [bool(value) for value in labels]
        ordered = [predictions[i] for i in range(len(truth))]
        # A constant prediction of the overall majority. (A per-fold majority
        # is systematically wrong on held-out networks when classes are
        # balanced, which would make the model look better than it is.)
        majority = good * 2 >= len(truth)
        majority_predictions = [majority] * len(truth)
        x_all, _ = _standardize(x, x[:1])
        full_weights = fit_logistic(x_all, labels, ridge)
        results.append(
            NetworkHoldoutResult(
                status="evaluated",
                accuracy=sum(t == p for t, p in zip(truth, ordered)) / len(truth),
                balanced_accuracy=_balanced_accuracy(truth, ordered),
                baseline_accuracy=sum(
                    t == p for t, p in zip(truth, majority_predictions)
                ) / len(truth),
                baseline_balanced_accuracy=_balanced_accuracy(truth, majority_predictions),
                weights=tuple(
                    (name, float(weight))
                    for name, weight in zip(names, full_weights[1:], strict=True)
                ),
                **base,
            )
        )
    return tuple(results)
