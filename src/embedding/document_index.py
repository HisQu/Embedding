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
from typing import ClassVar, Collection, Mapping, Sequence

from .index_provenance import VectorReference, require_index_identifier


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


@dataclass(frozen=True)
class SearchBounds:
    """Per-search bounds: at most `max_results` hits from at most `max_candidates` documents.

    Scoring is a pure-Python dot product per candidate, so a search over 10,000
    documents of 768 dimensions takes about half a second; larger sets need FAISS or an
    approximate index.
    """

    max_results: int = 100
    max_candidates: int = 10_000

    def __post_init__(self) -> None:
        for value in (self.max_results, self.max_candidates):
            if type(value) is not int or value < 1:
                raise ValueError("search bounds must be positive integers")


DEFAULT_SEARCH_BOUNDS = SearchBounds()


class DocumentIndex:
    """An immutable query index loaded once per process and source revision."""

    _loaded: ClassVar[OrderedDict[tuple[Path, str], "DocumentIndex"]] = OrderedDict()
    _lock: ClassVar[Lock] = Lock()
    _max_cached: ClassVar[int] = 3

    def __init__(self, payload: dict[str, object], revision: str) -> None:
        if _revision(payload) != revision:
            raise ValueError("document index revision does not match exact contents")
        if type(payload.get("schema_version")) is not int or payload["schema_version"] != 2:
            raise ValueError("unsupported document index schema; rebuild with explicit source mappings")
        dimension = payload.get("dimension")
        if type(dimension) is not int or dimension < 1:
            raise ValueError("document index dimension must be positive")
        for name in ("model_id", "model_version", "preprocessing_version"):
            require_index_identifier(payload.get(name))
        hashes = payload.get("text_hashes")
        vectors = payload.get("vectors")
        if not isinstance(hashes, dict) or not isinstance(vectors, dict):
            raise ValueError("document index needs text hashes and vectors")
        if hashes.keys() != vectors.keys():
            raise ValueError("every vector requires one exact text hash")
        references, document_vectors = _source_mappings(payload.get("references"), hashes)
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
        self.references: Mapping[str, VectorReference] = MappingProxyType(references)
        self.document_vectors: Mapping[str, str] = MappingProxyType(document_vectors)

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
            index = cls(read_index_payload(key[0], index_revision), index_revision)
            cls._loaded[key] = index
            if len(cls._loaded) > cls._max_cached:
                cls._loaded.popitem(last=False)
            return index

    @property
    def document_text_hashes(self) -> Mapping[str, str]:
        """Every indexed document key with the text SHA-256 its vector was made from."""
        return MappingProxyType({key: self.references[vector_id].document.text_sha256
                                 for key, vector_id in self.document_vectors.items()})

    def similar(
        self, query_id: str, query_text_sha256: str,
        eligible: Mapping[str, str], limit: int, *,
        bounds: SearchBounds = DEFAULT_SEARCH_BOUNDS,
    ) -> SearchResult:
        """Rank eligible documents against an indexed query document, skipping the query."""
        _check_search(eligible, limit, bounds)
        query_vector_id = self.document_vectors.get(query_id)
        if limit and eligible and (
                query_vector_id is None
                or self.references[query_vector_id].document.text_sha256 != query_text_sha256):
            return SearchResult((), "missing_query_vector")
        query = self.vectors[query_vector_id] if query_vector_id is not None else ()
        return self._rank(query, eligible, limit, {query_id})

    def similar_to_vector(
        self, vector: Sequence[float], eligible: Mapping[str, str] | None, limit: int, *,
        exclude: Collection[str] = (), bounds: SearchBounds = DEFAULT_SEARCH_BOUNDS,
    ) -> SearchResult:
        """Rank eligible documents against a vector made by this index's model.

        `eligible` maps document keys to the text SHA-256 the caller expects; `None`
        means every indexed document as indexed. Keys in `exclude` are skipped.
        """
        candidates = self.document_text_hashes if eligible is None else eligible
        _check_search(candidates, limit, bounds)
        return self._rank(_unit_vector(vector, self.dimension), candidates, limit, exclude)

    def _rank(
        self, query: Sequence[float], eligible: Mapping[str, str], limit: int,
        exclude: Collection[str],
    ) -> SearchResult:
        if limit == 0 or not eligible:
            return SearchResult((), "no_eligible_candidates")
        hits = [
            Hit(document_id, sum(a * b for a, b in zip(query, vector)))
            for document_id, text_sha in eligible.items()
            if document_id not in exclude
            and (vector_id := self.document_vectors.get(document_id)) is not None
            and self.references[vector_id].document.text_sha256 == text_sha
            and (vector := self.vectors.get(vector_id)) is not None
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.document_id))
        if not hits:
            return SearchResult((), "no_candidate_vectors")
        return SearchResult(tuple(hits[:limit]))


def _check_search(eligible: Mapping[str, str], limit: int, bounds: SearchBounds) -> None:
    if type(limit) is not int or not 0 <= limit <= bounds.max_results:
        raise ValueError(f"result limit must be between 0 and {bounds.max_results}")
    if len(eligible) > bounds.max_candidates:
        raise ValueError(f"eligible vector set exceeds {bounds.max_candidates} documents")


def _unit_vector(values: Sequence[float], dimension: int) -> tuple[float, ...]:
    if len(values) != dimension:
        raise ValueError(f"query vector needs dimension {dimension}")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("query vector must be finite numbers")
    norm = math.hypot(*(float(value) for value in values))
    if norm == 0 or not math.isfinite(norm):
        raise ValueError("query vector must have a positive finite norm")
    return tuple(float(value) / norm for value in values)


def read_index_payload(path: str | Path, index_revision: str) -> dict[str, object]:
    """The exported payload without its revision field; vectors as stored, not normalised."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.pop("index_revision", None) != index_revision:
        raise ValueError("document index revision metadata mismatch")
    return payload


def _source_mappings(
    value: object, hashes: dict[str, object],
) -> tuple[dict[str, VectorReference], dict[str, str]]:
    if not isinstance(value, dict) or value.keys() != hashes.keys():
        raise ValueError("every vector requires one explicit source mapping")
    references: dict[str, VectorReference] = {}
    document_vectors: dict[str, str] = {}
    for vector_id, raw in value.items():
        if not isinstance(vector_id, str) or not vector_id:
            raise ValueError("invalid document index vector ID")
        reference = VectorReference.parse(raw)
        if reference.embedded_segment.text_sha256 != hashes[vector_id]:
            raise ValueError("vector text hash differs from mapped source segment")
        document_key = reference.document.document_key
        if document_key in document_vectors:
            raise ValueError("whole-document index permits one vector per document revision")
        references[vector_id] = reference
        document_vectors[document_key] = vector_id
    return references, document_vectors


def write_index(
    path: str | Path, *, model_id: str, model_version: str,
    preprocessing_version: str, dimension: int,
    text_hashes: Mapping[str, str], vectors: Mapping[str, Sequence[float]],
    references: Mapping[str, VectorReference],
) -> str:
    """Atomically export already computed vectors and return their revision."""
    payload: dict[str, object] = {
        "schema_version": 2, "model_id": model_id,
        "model_version": model_version,
        "preprocessing_version": preprocessing_version,
        "dimension": dimension, "text_hashes": dict(text_hashes),
        "vectors": {key: list(values) for key, values in vectors.items()},
        "references": {key: reference.to_dict() for key, reference in references.items()},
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
