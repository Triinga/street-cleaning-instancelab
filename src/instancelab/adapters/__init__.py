"""Integration boundaries for external repositories and future data sources."""

from .shared_repository import (
    InstanceSource,
    SharedRepositoryError,
    discover_shared_instances,
    load_shared_instances,
)

__all__ = [
    "InstanceSource",
    "SharedRepositoryError",
    "discover_shared_instances",
    "load_shared_instances",
]
