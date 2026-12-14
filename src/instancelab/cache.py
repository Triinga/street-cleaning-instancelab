"""Content-addressed cache for validation, features and solution scores.

The largest city appears in three instance sets, and reading, validating and
extracting features from it takes several seconds each time. Entries are keyed
by the SHA-256 of the file contents (and of the solution, for scores), so a
changed file is always re-analysed and an unchanged file in a fresh checkout
is not. The cache lives with InstanceLab and is never written to the shared
repository. Deleting it only costs time.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .features import FEATURE_NAMES

CACHE_FORMAT = 1
"""Bump when validation, feature or scoring semantics change."""


def _schema_tag() -> str:
    payload = json.dumps([CACHE_FORMAT, list(FEATURE_NAMES)]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class AnalysisCache:
    """A small JSON store with an instance and a solution namespace.

    ``path=None`` gives an in-memory cache that is never saved, which is what
    tests and one-off scripts usually want.
    """

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.schema = _schema_tag()
        self._data: dict[str, dict[str, object]] = {"instances": {}, "solutions": {}}
        self._dirty = False
        if self.path is not None and self.path.is_file():
            try:
                stored = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                stored = None
            if isinstance(stored, dict) and stored.get("schema") == self.schema:
                for namespace in self._data:
                    entries = stored.get(namespace)
                    if isinstance(entries, dict):
                        self._data[namespace] = entries

    def instance(self, digest: str) -> dict | None:
        entry = self._data["instances"].get(digest)
        return entry if isinstance(entry, dict) else None

    def store_instance(self, digest: str, entry: dict) -> None:
        self._data["instances"][digest] = entry
        self._dirty = True

    def solution(self, instance_digest: str, solution_digest: str) -> dict | None:
        entry = self._data["solutions"].get(f"{instance_digest}:{solution_digest}")
        return entry if isinstance(entry, dict) else None

    def store_solution(
        self,
        instance_digest: str,
        solution_digest: str,
        entry: dict,
    ) -> None:
        self._data["solutions"][f"{instance_digest}:{solution_digest}"] = entry
        self._dirty = True

    def save(self) -> None:
        """Write atomically; a failed write leaves the previous cache intact."""

        if self.path is None or not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"schema": self.schema, **self._data})
        handle, temporary = tempfile.mkstemp(
            prefix=".cache-", suffix=".json", dir=self.path.parent
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(payload)
            os.replace(temporary, self.path)
        except OSError:
            Path(temporary).unlink(missing_ok=True)
            raise
        self._dirty = False
