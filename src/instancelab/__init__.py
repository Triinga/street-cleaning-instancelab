"""Core data loading, validation and feature extraction for InstanceLab."""

from .analysis import (
    DEFAULT_PCA_FEATURES,
    AnalysisError,
    AnalysisFeature,
    FeatureTable,
    PreprocessedData,
    apply_fitted_preprocessing,
    build_feature_table,
    preprocess_for_pca,
)
from .clipp import InstanceParseError, parse_instance, read_instance
from .features import (
    FEATURE_DEFINITIONS,
    FEATURE_NAMES,
    FeatureDefinition,
    FeatureExtractionError,
    InstanceFeatures,
    compare_instances,
    extract_features,
)
from .model import Instance, Street
from .pca import PCAResult, fit_pca_2d, project_feature_table
from .validation import ValidationIssue, validate_instance

__all__ = [
    "DEFAULT_PCA_FEATURES",
    "FEATURE_DEFINITIONS",
    "FEATURE_NAMES",
    "AnalysisError",
    "AnalysisFeature",
    "FeatureDefinition",
    "FeatureExtractionError",
    "FeatureTable",
    "Instance",
    "InstanceFeatures",
    "InstanceParseError",
    "PreprocessedData",
    "PCAResult",
    "Street",
    "ValidationIssue",
    "apply_fitted_preprocessing",
    "build_feature_table",
    "compare_instances",
    "extract_features",
    "fit_pca_2d",
    "parse_instance",
    "preprocess_for_pca",
    "project_feature_table",
    "read_instance",
    "validate_instance",
]
