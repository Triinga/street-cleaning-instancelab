"""Core data loading, validation and feature extraction for InstanceLab."""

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
from .validation import ValidationIssue, validate_instance

__all__ = [
    "FEATURE_DEFINITIONS",
    "FEATURE_NAMES",
    "FeatureDefinition",
    "FeatureExtractionError",
    "Instance",
    "InstanceFeatures",
    "InstanceParseError",
    "Street",
    "ValidationIssue",
    "compare_instances",
    "extract_features",
    "parse_instance",
    "read_instance",
    "validate_instance",
]
