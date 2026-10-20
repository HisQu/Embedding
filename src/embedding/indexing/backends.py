"""Where an index keeps its vectors and how it searches them.

Every backend writes the same manifest (`embedding.indexing.manifest`) and the same
per-vector source mapping, so a caller records an index the same way whichever backend
holds it. Two backends exist:

- `json` (default): the schema-2 document index of `embedding.document_index`, standard
  library only, for small sets such as few-shot examples or ontology terms;
- `faiss`: a FAISS index with the vectors and mapping beside it, for whole corpora
  (`embedding.indexing.faiss_backend`, needs the `faiss` extra).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Mapping, Protocol, Sequence

from ..document_index import (
    DEFAULT_SEARCH_BOUNDS,
    DocumentIndex,
    SearchBounds,
    SearchResult,
    read_index_payload,
    write_index,
)
from ..index_provenance import VectorReference
from .manifest import JSON_BACKEND, IndexIdentity


class SearchableIndex(Protocol):
    """What queries need of a loaded index, whichever backend holds it."""

    revision: str
    model_id: object
    model_version: object
    preprocessing_version: object
    dimension: int

    @property
    def references(self) -> Mapping[str, VectorReference]: ...

    @property
    def document_vectors(self) -> Mapping[str, str]: ...

    @property
    def document_text_hashes(self) -> Mapping[str, str]: ...

    def similar(
        self, query_id: str, query_text_sha256: str, eligible: Mapping[str, str], limit: int, *,
        bounds: SearchBounds = DEFAULT_SEARCH_BOUNDS,
    ) -> SearchResult: ...

    def similar_to_vector(
        self, vector: Sequence[float], eligible: Mapping[str, str] | None, limit: int, *,
        exclude: Collection[str] = (), bounds: SearchBounds = DEFAULT_SEARCH_BOUNDS,
    ) -> SearchResult: ...


@dataclass(frozen=True)
class StoredVectors:
    """An index's vectors and source mappings, both by vector ID."""

    references: Mapping[str, VectorReference]
    vectors: Mapping[str, Sequence[float]]


class IndexBackend(Protocol):
    def describe(self) -> Mapping[str, object]:
        """What the manifest records as `backend`; equal descriptions, equal backends."""
        ...

    def write(self, path: str | Path, identity: IndexIdentity,
              references: Mapping[str, VectorReference],
              vectors: Mapping[str, Sequence[float]]) -> str:
        """Atomically write the index and return its revision."""
        ...

    def read(self, path: str | Path, revision: str) -> StoredVectors: ...

    def load(self, path: str | Path, revision: str) -> SearchableIndex: ...


class JsonBackend:
    """The schema-2 JSON document index, unchanged."""

    def describe(self) -> Mapping[str, object]:
        return JSON_BACKEND

    def write(self, path: str | Path, identity: IndexIdentity,
              references: Mapping[str, VectorReference],
              vectors: Mapping[str, Sequence[float]]) -> str:
        return write_index(
            path, model_id=identity.model_id, model_version=identity.model_version,
            preprocessing_version=identity.preprocessing_version, dimension=identity.dimension,
            text_hashes={vid: reference.embedded_segment.text_sha256
                         for vid, reference in references.items()},
            vectors=vectors, references=references)

    def read(self, path: str | Path, revision: str) -> StoredVectors:
        payload = read_index_payload(path, revision)
        index = DocumentIndex(payload, revision)
        vectors = payload["vectors"]
        if not isinstance(vectors, dict):  # unreachable: DocumentIndex validated it
            raise ValueError("document index needs vectors")
        return StoredVectors(index.references, vectors)

    def load(self, path: str | Path, revision: str) -> SearchableIndex:
        return DocumentIndex.load(path, revision)


def backend_from_description(description: Mapping[str, object]) -> IndexBackend:
    """The backend a manifest names."""
    kind = description.get("kind")
    if kind == "json":
        return JsonBackend()
    if kind == "faiss":
        from .faiss_backend import FaissBackend

        return FaissBackend.from_description(description)
    raise ValueError(f"unknown index backend {kind!r}")
