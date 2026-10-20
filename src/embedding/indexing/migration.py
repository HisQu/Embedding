"""One-time migration from v1 vector stores into a whole-document index with a manifest.

Two v1 sources are readable:

- schema-1 document index files (`embedding.document_index` before 0.3.0): vectors keyed
  by document ID with the text SHA-256 they were made from;
- FAISS stores of the lemma and sentence flows (`IndexIDMap` over `IndexFlatIP`), keyed
  by integer IDs and holding no text. Reading them needs the `faiss` extra.

A stored vector is reused only for a document whose text is exactly the text it was made
from: schema-1 files prove it by text hash; for FAISS stores the caller names the ID per
document. Before reusing anything, `migrate_index` re-embeds a sample with the current
model and requires each sample vector to match its stored vector. If any does not, no
stored vector of that source is used and every document is embedded on the CPU.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..index_builder import BatchEmbedder, IndexDocument, encode_in_batches
from .backends import IndexBackend
from .incremental import IndexWrite, VectorSource, build_document_index
from .manifest import IndexIdentity

DEFAULT_VERIFY_SAMPLE = 16
DEFAULT_MINIMUM_COSINE = 0.999


class SchemaOneIndexVectors:
    """Vectors of a schema-1 document index made with exactly `identity`.

    `legacy_ids` maps a document key to its schema-1 document ID (default: the key).
    """

    def __init__(self, path: str | Path, *, identity: IndexIdentity,
                 legacy_ids: Mapping[str, str] | None = None) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("not a schema-1 document index")
        revision = payload.pop("index_revision", None)
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False).encode("utf-8")
        if revision != hashlib.sha256(canonical).hexdigest():
            raise ValueError("schema-1 index revision does not match its contents")
        found = (payload.get("model_id"), payload.get("model_version"),
                 payload.get("dimension"), payload.get("preprocessing_version"))
        wanted = (identity.model_id, identity.model_version, identity.dimension,
                  identity.preprocessing_version)
        if found != wanted:
            raise ValueError(f"schema-1 index was made with {found}, not {wanted}; "
                             "migrate by re-embedding instead")
        self._text_hashes: Mapping[str, str] = payload["text_hashes"]
        self._vectors: Mapping[str, Sequence[float]] = payload["vectors"]
        self._legacy_ids = dict(legacy_ids or {})

    def vector_for(self, document: IndexDocument) -> Sequence[float] | None:
        key = document.document.document_key
        legacy_id = self._legacy_ids.get(key, key)
        if self._text_hashes.get(legacy_id) != document.document.text_sha256:
            return None
        return self._vectors.get(legacy_id)


class FaissStoreVectors:
    """Vectors of a v1 FAISS store; `legacy_ids` maps document keys to FAISS IDs.

    The caller asserts that each mapped ID was embedded from exactly the document's text
    (for lemma stores: header, a space and one sub-entry; resolved or not as the store
    name says). `migrate_index` checks a sample of these claims.
    """

    def __init__(self, path: str | Path, *, legacy_ids: Mapping[str, int]) -> None:
        faiss = _faiss()
        index = faiss.read_index(str(Path(path)))
        ids = faiss.vector_to_array(index.id_map)
        stored = faiss.downcast_index(index.index).reconstruct_n(0, index.ntotal)
        rows = {int(faiss_id): row for row, faiss_id in enumerate(ids)}
        self._vectors = {key: [float(value) for value in stored[rows[faiss_id]]]
                         for key, faiss_id in legacy_ids.items() if faiss_id in rows}
        self.dimension = int(index.d)

    def vector_for(self, document: IndexDocument) -> Sequence[float] | None:
        return self._vectors.get(document.document.document_key)


@dataclass(frozen=True)
class MigrationReport:
    write: IndexWrite
    stored_vectors_found: int
    verified: int
    minimum_cosine: float | None
    stored_vectors_used: bool
    seconds: float


def migrate_index(
    path: str | Path, documents: Sequence[IndexDocument], *, source: VectorSource,
    embedder: BatchEmbedder, identity: IndexIdentity, batch_size: int = 32,
    verify_sample: int = DEFAULT_VERIFY_SAMPLE,
    minimum_cosine: float = DEFAULT_MINIMUM_COSINE, backend: IndexBackend | None = None,
) -> MigrationReport:
    """Build a new index at `path` from a v1 source, re-embedding what cannot be reused.

    `backend` stores the new index (default: the JSON index; `FaissBackend` for corpora).
    """
    started = time.perf_counter()
    stored = {document.document.document_key: vector for document in documents
              if (vector := source.vector_for(document)) is not None}
    sample = sorted(stored, key=lambda key: hashlib.sha256(key.encode("utf-8")).hexdigest())
    sample = sample[:verify_sample]
    texts = {document.document.document_key: document.text for document in documents}
    fresh = dict(zip(sample, encode_in_batches(embedder, [texts[key] for key in sample],
                                               batch_size)))
    cosines = [_cosine(stored[key], fresh[key]) for key in sample]
    usable = all(cosine >= minimum_cosine for cosine in cosines)
    known = {**fresh, **{key: vector for key, vector in stored.items() if key not in fresh}} \
        if usable else fresh
    write = build_document_index(path, documents, embedder=embedder, identity=identity,
                                 batch_size=batch_size, reuse=_KnownVectors(known),
                                 backend=backend)
    return MigrationReport(write, len(stored), len(sample), min(cosines, default=None), usable,
                           time.perf_counter() - started)


class _KnownVectors:
    def __init__(self, vectors: Mapping[str, Sequence[float]]) -> None:
        self._vectors = vectors

    def vector_for(self, document: IndexDocument) -> Sequence[float] | None:
        return self._vectors.get(document.document.document_key)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return -1.0
    norm = math.hypot(*left) * math.hypot(*right)
    return sum(a * b for a, b in zip(left, right)) / norm if norm else -1.0


def _faiss() -> Any:
    try:
        return import_module("faiss")
    except ModuleNotFoundError as error:
        if error.name != "faiss":
            raise
        raise RuntimeError("reading v1 FAISS stores requires embedding[faiss]") from None
