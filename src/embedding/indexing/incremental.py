"""Build or update a whole-document index by stable document key and text digest.

A document is identified by its `document_key` and its content by the SHA-256 of its
text. An update embeds only documents that are new or whose text changed, keeps the
stored vectors of the others byte for byte, and writes the index and its manifest.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Mapping, Protocol, Sequence

from ..document_index import DocumentIndex, read_index_payload, write_index
from ..index_builder import BatchEmbedder, IndexDocument, encode_in_batches, vector_id
from ..index_provenance import VectorReference
from .manifest import (
    IndexIdentity,
    IndexManifest,
    PackageIdentity,
    manifest_path,
    read_manifest,
    write_manifest,
)


class VectorSource(Protocol):
    """Supplies an existing vector for exactly this document's text, or None."""

    def vector_for(self, document: IndexDocument) -> Sequence[float] | None: ...


@dataclass(frozen=True)
class IndexWrite:
    """What one build or update did, by document key in input order."""

    manifest: IndexManifest
    encoded: tuple[str, ...]
    reused: tuple[str, ...]
    kept: tuple[str, ...]
    removed: tuple[str, ...]


class IndexIdentityMismatch(ValueError):
    """The existing index was made with another model, preprocessing or table."""


def build_document_index(
    path: str | Path, documents: Sequence[IndexDocument], *, embedder: BatchEmbedder,
    identity: IndexIdentity, batch_size: int = 32, reuse: VectorSource | None = None,
) -> IndexWrite:
    """Write a new index of exactly `documents`, replacing any index at `path`.

    `reuse` may supply vectors made by the same model and preprocessing (see
    `embedding.indexing.migration`); every other document is embedded.
    """
    references = _references(documents)
    reused: dict[str, Sequence[float]] = {}
    if reuse is not None:
        for document in documents:
            vector = reuse.vector_for(document)
            if vector is not None:
                reused[document.document.document_key] = vector
    return _write(path, documents, references, reused, {}, (), embedder=embedder,
                  identity=identity, batch_size=batch_size)


def update_document_index(
    path: str | Path, documents: Sequence[IndexDocument], *, embedder: BatchEmbedder,
    identity: IndexIdentity, remove: Collection[str] = (), batch_size: int = 32,
) -> IndexWrite:
    """Add or replace `documents`, drop `remove`, keep every other indexed document.

    Without an index at `path` this is a build. An index needs its manifest, and the
    manifest's identity must equal `identity`; otherwise rebuild with
    `build_document_index`.
    """
    if not Path(path).exists():
        return build_document_index(path, documents, embedder=embedder, identity=identity,
                                    batch_size=batch_size)
    references = _references(documents)
    keys = {document.document.document_key for document in documents}
    if overlap := sorted(keys & set(remove)):
        raise ValueError(f"documents cannot be both updated and removed: {overlap}")
    existing, stored = _load_existing(path, identity)
    unchanged: dict[str, Sequence[float]] = {}
    for document in documents:
        key = document.document.document_key
        if existing.document_text_hashes.get(key) == document.document.text_sha256:
            unchanged[key] = stored[existing.document_vectors[key]]
    kept = {key: (existing.references[vid], stored[vid])
            for key, vid in existing.document_vectors.items()
            if key not in keys and key not in remove}
    removed = tuple(key for key in remove if key in existing.document_vectors)
    return _write(path, documents, references, unchanged, kept, removed, embedder=embedder,
                  identity=identity, batch_size=batch_size)


def _references(documents: Sequence[IndexDocument]) -> list[VectorReference]:
    """Validate every source before anything is embedded."""
    references = [document.reference() for document in documents]
    keys = [reference.document.document_key for reference in references]
    if len(keys) != len(set(keys)):
        raise ValueError("a document key may occur only once in an index write")
    return references


def _load_existing(
    path: str | Path, identity: IndexIdentity,
) -> tuple[DocumentIndex, Mapping[str, Sequence[float]]]:
    if not manifest_path(path).exists():
        raise IndexIdentityMismatch(
            "the index has no manifest; rebuild it with build_document_index")
    manifest = read_manifest(path)
    if manifest.identity != identity:
        raise IndexIdentityMismatch(
            f"the index was built with {manifest.identity.to_dict()}, not "
            f"{identity.to_dict()}; rebuild it with build_document_index")
    payload = read_index_payload(path, manifest.index_revision)
    index = DocumentIndex(payload, manifest.index_revision)
    if (index.model_id, index.model_version, index.dimension, index.preprocessing_version) != (
            identity.model_id, identity.model_version, identity.dimension,
            identity.preprocessing_version):
        raise IndexIdentityMismatch("the index file disagrees with its manifest")
    vectors = payload["vectors"]
    if not isinstance(vectors, dict):  # unreachable: DocumentIndex validated it
        raise ValueError("document index needs vectors")
    return index, vectors


def _write(
    path: str | Path, documents: Sequence[IndexDocument], references: list[VectorReference],
    known: Mapping[str, Sequence[float]],
    kept: Mapping[str, tuple[VectorReference, Sequence[float]]],
    removed: tuple[str, ...], *, embedder: BatchEmbedder, identity: IndexIdentity,
    batch_size: int,
) -> IndexWrite:
    missing = [document for document in documents if document.document.document_key not in known]
    encoded = dict(zip((document.document.document_key for document in missing),
                       encode_in_batches(embedder, [document.text for document in missing],
                                         batch_size)))
    all_references = {vector_id(key): reference for key, (reference, _) in kept.items()}
    all_vectors = {vector_id(key): vector for key, (_, vector) in kept.items()}
    for reference in references:
        key = reference.document.document_key
        all_references[vector_id(key)] = reference
        all_vectors[vector_id(key)] = known[key] if key in known else encoded[key]
    revision = write_index(
        path, model_id=identity.model_id, model_version=identity.model_version,
        preprocessing_version=identity.preprocessing_version, dimension=identity.dimension,
        text_hashes={vid: reference.embedded_segment.text_sha256
                     for vid, reference in all_references.items()},
        vectors=all_vectors, references=all_references,
    )
    manifest = IndexManifest(
        index_file=Path(path).name, index_revision=revision, identity=identity,
        package=PackageIdentity.installed(),
        documents={reference.document.document_key: reference.document.text_sha256
                   for reference in all_references.values()},
    )
    write_manifest(path, manifest)
    return IndexWrite(manifest, tuple(encoded), tuple(known), tuple(kept), removed)
