"""A performance-aware 2D projection: a simplified, analytic PILOT.

PILOT, the projection of Instance Space Analysis (Muñoz et al., Machine
Learning 107, 2018), looks for a linear map ``Z = X A^T`` from the standardized
features ``X`` to two dimensions such that ``Z`` linearly reconstructs both the
features and the algorithm performance ``Y`` as well as possible:

    minimize || [X Y] - Z W ||^2   over A (2 x m) and W (2 x (m + a)).

Because ``Z`` must be a linear function of ``X``, this is reduced-rank
regression of ``F = [X Y]`` on ``X``, whose closed-form solution is:

1. the least-squares fit ``F_hat = X B`` with ``B = (X^T X)^-1 X^T F``;
2. the two leading right singular vectors ``V`` of ``F_hat``;
3. ``A^T = B V`` and ``Z = X B V``.

The original PILOT solves a numerical optimization from random starts; this
analytic version gives the optimum of the same unweighted objective in one
step and is deterministic. Unlike PCA, which keeps the directions of largest
feature variance, the axes here also follow how algorithm performance
changes across instances, so footprints tend to be easier to separate.

Performance columns are z-scored. A column that is constant (an algorithm
with the same relative performance everywhere) carries no information and is
left out.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .analysis import AnalysisError, FeatureTable, PreprocessedData, apply_fitted_preprocessing

RIDGE = 1e-8


@dataclass(frozen=True, slots=True)
class ReconstructionQuality:
    """Share of feature and performance variance a 2D space reconstructs."""

    projection: str
    feature_r2: float
    performance_r2: float


@dataclass(frozen=True, slots=True)
class PilotResult:
    preprocessing: PreprocessedData
    algorithms: tuple[str, ...]
    left_out_algorithms: tuple[str, ...]
    projection: tuple[tuple[float, ...], tuple[float, ...]]
    coordinates: tuple[tuple[float, float], ...]
    quality: ReconstructionQuality
    pca_quality: ReconstructionQuality | None = None

    def loading_rows(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "feature": feature,
                "z1_weight": self.projection[0][index],
                "z2_weight": self.projection[1][index],
            }
            for index, feature in enumerate(self.preprocessing.feature_names)
        )

    def project(self, table: FeatureTable) -> tuple[tuple[float, float], ...]:
        """Place new instances with the fitted preprocessing and projection."""

        values = np.asarray(apply_fitted_preprocessing(table, self.preprocessing))
        points = values @ np.asarray(self.projection).T
        return tuple((float(x), float(y)) for x, y in points)


def _r2(target: np.ndarray, fitted: np.ndarray) -> float:
    total = float(np.sum((target - target.mean(axis=0)) ** 2))
    return 1.0 - float(np.sum((target - fitted) ** 2)) / total if total else 0.0


def reconstruction_quality(
    name: str,
    coordinates: np.ndarray,
    features: np.ndarray,
    performance: np.ndarray,
) -> ReconstructionQuality:
    """How well a linear map from 2D ``coordinates`` recovers each block."""

    design = np.hstack((np.ones((len(coordinates), 1)), coordinates))
    weights, *_ = np.linalg.lstsq(design, np.hstack((features, performance)), rcond=None)
    fitted = design @ weights
    m = features.shape[1]
    return ReconstructionQuality(
        name,
        _r2(features, fitted[:, :m]),
        _r2(performance, fitted[:, m:]) if performance.shape[1] else 0.0,
    )


def fit_pilot(
    preprocessed: PreprocessedData,
    performance: Sequence[Sequence[float]],
    algorithms: Sequence[str],
    *,
    pca_coordinates: Sequence[Sequence[float]] | None = None,
) -> PilotResult:
    """Fit the analytic PILOT projection and compare it with PCA if given."""

    x = np.asarray(preprocessed.standardized_values, dtype=float)
    y_raw = np.asarray(performance, dtype=float)
    names = tuple(algorithms)
    if y_raw.ndim != 2 or y_raw.shape != (len(x), len(names)):
        raise AnalysisError("Performance must have one row per instance and one column per algorithm")
    if len(x) < 3:
        raise AnalysisError("At least three instances are required")

    scale = y_raw.std(axis=0)
    magnitude = np.maximum(1.0, np.abs(y_raw).max(axis=0))
    keep = [index for index, value in enumerate(scale) if value > 1e-12 * magnitude[index]]
    kept = tuple(names[index] for index in keep)
    left_out = tuple(name for index, name in enumerate(names) if index not in keep)
    if not kept:
        raise AnalysisError("No algorithm has varying performance to project")
    y = (y_raw[:, keep] - y_raw[:, keep].mean(axis=0)) / scale[keep]

    f = np.hstack((x, y))
    gram = x.T @ x + RIDGE * np.eye(x.shape[1])
    b = np.linalg.solve(gram, x.T @ f)
    fitted = x @ b
    _, _, vt = np.linalg.svd(fitted, full_matrices=False)
    v = vt[:2].T
    a_t = b @ v
    for axis in range(2):
        dominant = int(np.argmax(np.abs(a_t[:, axis])))
        if a_t[dominant, axis] < 0:
            a_t[:, axis] *= -1.0
    z = x @ a_t

    pca_quality = None
    if pca_coordinates is not None:
        pca_quality = reconstruction_quality("PCA", np.asarray(pca_coordinates, dtype=float), x, y)
    return PilotResult(
        preprocessing=preprocessed,
        algorithms=kept,
        left_out_algorithms=left_out,
        projection=(tuple(float(v) for v in a_t[:, 0]), tuple(float(v) for v in a_t[:, 1])),
        coordinates=tuple((float(p), float(q)) for p, q in z),
        quality=reconstruction_quality("PILOT", z, x, y),
        pca_quality=pca_quality,
    )
