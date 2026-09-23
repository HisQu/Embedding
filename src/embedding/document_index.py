"""Lightweight, revision-pinned document vector queries without database access.

Vectors are prepared offline. This module imports no model, FAISS, or Mongo code;
the same accepted-candidate filter serves annotation and modelling callers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import ClassVar, Mapping, Sequence


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _revision(payload: dict[str, object]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


@dataclass(frozen=True)
class Hit:
    document_id: str
    score: float


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[Hit, ...]
    reason: str | None = None


class DocumentIndex:
    """An immutable query index loaded once per process and source revision."""

    _loaded: ClassVar[OrderedDict[tuple[Path, str], "DocumentIndex"]] = OrderedDict()
    _lock: ClassVar[Lock] = Lock()
    _max_cached: ClassVar[int] = 3

    def __init__(self, payload: dict[str, object], revision: str) -> None:
        if _revision(payload) != revision:
            raise ValueError("document index revision does not match exact contents")
        if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1:
            raise ValueError("unsupported document index schema")
        dimension = payload.get("dimension")
        if type(dimension) is not int or dimension < 1:
            raise ValueError("document index dimension must be positive")
        for name in ("model_id", "model_version", "preprocessing_version"):
            if not isinstance(payload.get(name), str) or not payload[name]:
                raise ValueError(f"document index {name} must be present")
        hashes = payload.get("text_hashes")
        vectors = payload.get("vectors")
        if not isinstance(hashes, dict) or not isinstance(vectors, dict):
            raise ValueError("document index needs text hashes and vectors")
        if hashes.keys() != vectors.keys():
            raise ValueError("every vector requires one exact text hash")
        normalized: dict[str, tuple[float, ...]] = {}
        for document_id, values in vectors.items():
            if (not isinstance(document_id, str) or not document_id
                    or not isinstance(hashes[document_id], str)
                    or len(hashes[document_id]) != 64
                    or any(ch not in "0123456789abcdef" for ch in hashes[document_id])):
                raise ValueError("invalid document index ID or text SHA-256")
            if not isinstance(values, list) or len(values) != dimension:
                raise ValueError(f"wrong vector dimension for {document_id}")
            if any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in values):
                raise ValueError(f"non-finite vector for {document_id}")
            norm = math.hypot(*(float(value) for value in values))
            if norm == 0 or not math.isfinite(norm):
                raise ValueError(f"invalid vector norm for {document_id}")
            normalized[document_id] = tuple(float(value) / norm for value in values)
        self.revision = revision
        self.model_id = payload["model_id"]
        self.model_version = payload["model_version"]
        self.preprocessing_version = payload["preprocessing_version"]
        self.dimension = dimension
        self.text_hashes: Mapping[str, str] = MappingProxyType(dict(hashes))
        self.vectors: Mapping[str, tuple[float, ...]] = MappingProxyType(normalized)

    @classmethod
    def load(cls, path: str | Path, index_revision: str) -> "DocumentIndex":
        """Retain the three most recently used path/revision pairs per process."""
        if len(index_revision) != 64 or any(ch not in "0123456789abcdef" for ch in index_revision):
            raise ValueError("index_revision must be a lowercase SHA-256")
        key = (Path(path).resolve(), index_revision)
        with cls._lock:
            cached = cls._loaded.get(key)
            if cached is not None:
                cls._loaded.move_to_end(key)
                return cached
            payload = json.loads(key[0].read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.pop("index_revision", None) != index_revision:
                raise ValueError("document index revision metadata mismatch")
            index = cls(payload, index_revision)
            cls._loaded[key] = index
            if len(cls._loaded) > cls._max_cached:
                cls._loaded.popitem(last=False)
            return index

    def similar(
        self, query_id: str, query_text_sha256: str,
        eligible: Mapping[str, str], limit: int,
    ) -> SearchResult:
        if not 0 <= limit <= 100:
            raise ValueError("example limit must be between 0 and 100")
        if len(eligible) > 10000:
            raise ValueError("eligible vector set exceeds 10000 documents")
        if limit == 0 or not eligible:
            return SearchResult((), "no_eligible_candidates")
        query = self.vectors.get(query_id)
        if query is None or self.text_hashes.get(query_id) != query_text_sha256:
            return SearchResult((), "missing_query_vector")
        hits = [
            Hit(document_id, sum(a * b for a, b in zip(query, vector)))
            for document_id, text_sha in eligible.items()
            if document_id != query_id
            and self.text_hashes.get(document_id) == text_sha
            and (vector := self.vectors.get(document_id)) is not None
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.document_id))
        if not hits:
            return SearchResult((), "no_candidate_vectors")
        return SearchResult(tuple(hits[:limit]))


def write_index(
    path: str | Path, *, model_id: str, model_version: str,
    preprocessing_version: str, dimension: int,
    text_hashes: Mapping[str, str], vectors: Mapping[str, Sequence[float]],
) -> str:
    """Atomically export already computed vectors and return their revision."""
    payload: dict[str, object] = {
        "schema_version": 1, "model_id": model_id,
        "model_version": model_version,
        "preprocessing_version": preprocessing_version,
        "dimension": dimension, "text_hashes": dict(text_hashes),
        "vectors": {key: list(values) for key, values in vectors.items()},
    }
    revision = _revision(payload)
    DocumentIndex(payload, revision)  # Validate before changing the exported file.
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=target.parent, prefix=f".{target.name}.", delete=False
        ) as output:
            temporary = output.name
            output.write(_canonical({"index_revision": revision, **payload}))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return revision
