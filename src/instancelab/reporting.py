"""Dependency-free reproducibility exports for an InstanceLab analysis."""

from collections.abc import Sequence

from .analysis import AnalysisError, FeatureTable
from .diagnostics import ValidationReport
from .pca import PCAResult


ANALYSIS_REPORT_SCHEMA_VERSION = "1.1"


def build_reproducibility_report(
    instance_names: Sequence[str],
    instance_groups: Sequence[str],
    table: FeatureTable,
    pca: PCAResult,
    validation: ValidationReport,
    excluded_instances: Sequence[tuple[str, str, str]] = (),
) -> dict[str, object]:
    """Build a JSON-ready report without filesystem paths or generated data."""

    row_count = len(table.values)
    if len(instance_names) != row_count or len(instance_groups) != row_count:
        raise AnalysisError(
            "Export names, groups and feature-table rows must have equal lengths"
        )
    if len(set(instance_names)) != len(instance_names):
        raise AnalysisError("Export instance names must be unique")
    if len(pca.coordinates) != row_count:
        raise AnalysisError("PCA coordinate count must match the feature table")

    source_to_name = dict(zip(table.sources, instance_names, strict=True))
    preprocessing = pca.preprocessing
    return {
        "schema_version": ANALYSIS_REPORT_SCHEMA_VERSION,
        "scope": {
            "analysis_type": "exploratory_unsupervised_feature_space_pca",
            "full_supervised_isa": False,
            "reference_instance_count": row_count,
            "excluded_instance_count": len(excluded_instances),
            "catalog_feature_count": len(table.feature_names),
            "pca_feature_count": len(preprocessing.feature_names),
        },
        "preprocessing": [
            {
                "feature": feature,
                "transformation": transformation,
                "mean": mean,
                "scale": scale,
            }
            for feature, transformation, mean, scale in zip(
                preprocessing.feature_names,
                preprocessing.transformations,
                preprocessing.means,
                preprocessing.scales,
                strict=True,
            )
        ],
        "pca": {
            "explained_variance_ratio": {
                "pc1": pca.explained_variance_ratio[0],
                "pc2": pca.explained_variance_ratio[1],
                "total_2d": pca.total_explained_variance_ratio,
            },
            "loadings": list(pca.loading_rows()),
            "coordinates": [
                {
                    "name": name,
                    "group": group,
                    "pc1": coordinate[0],
                    "pc2": coordinate[1],
                }
                for name, group, coordinate in zip(
                    instance_names,
                    instance_groups,
                    pca.coordinates,
                    strict=True,
                )
            ],
        },
        "validation": {
            "correlation_threshold": validation.correlation_threshold,
            "maximum_absolute_correlation": (
                validation.maximum_absolute_correlation
            ),
            "high_correlations": [
                {
                    "feature_1": pair.left,
                    "feature_2": pair.right,
                    "pearson_r": pair.correlation,
                }
                for pair in validation.high_correlations
            ],
            "extremeness": [
                {
                    "name": source_to_name[row.source],
                    "rms_z_score": row.rms_z_score,
                    "max_abs_z_score": row.max_abs_z_score,
                    "dominant_feature": row.dominant_feature,
                    "dominant_z_score": row.dominant_z_score,
                }
                for row in validation.extremeness
            ],
            "leave_one_out": [
                {
                    "omitted_name": source_to_name[fold.omitted_source],
                    "subspace_similarity": fold.subspace_similarity,
                    "variance_retained": fold.variance_retained,
                }
                for fold in validation.stability_folds
            ],
            "summary": {
                "mean_subspace_similarity": (
                    validation.mean_subspace_similarity
                ),
                "minimum_subspace_similarity": (
                    validation.minimum_subspace_similarity
                ),
                "variance_retained_range": list(
                    validation.variance_retained_range
                ),
            },
        },
        "excluded_instances": [
            {"name": name, "group": group, "reason": reason}
            for name, group, reason in excluded_instances
        ],
        "limitations": [
            "The reference set is small and the projection is exploratory.",
            "PCA uses instance characteristics but no algorithm performance data.",
            "The report does not define algorithm footprints or predict performance.",
        ],
    }
