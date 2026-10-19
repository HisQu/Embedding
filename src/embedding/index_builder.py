"""Batched whole-document vector production through an injected existing encoder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from .document_index import write_index
from .index_provenance import (
    DocumentReference, SegmentReference, VectorReference, require_index_identifier,
    text_hash, whole_document_reference,
)


def validate_build_configuration(
    *, model_id: str, model_version: str, preprocessing_version: str,
    dimension: int, batch_size: int,
) -> None:
    for value in (model_id, model_version, preprocessing_version):
        require_index_identifier(value)
    if type(dimension) is not int or dimension < 1:
        raise ValueError("embedding dimension must be positive")
    validate_batch_size(batch_size)


def validate_batch_size(batch_size: int) -> None:
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("embedding batch size must be a positive integer")


class BatchEmbedder(Protocol):
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


@dataclass(frozen=True)
class IndexDocument:
    document: DocumentReference
    text: str
    source_segments: tuple[SegmentReference, ...]

    def reference(self) -> VectorReference:
        return whole_document_reference(self.document, self.text, self.source_segments)


def vector_id(document_key: str) -> str:
    """The vector ID of a document key in a whole-document index."""
    return text_hash(document_key + "\nwhole-document-v1")


def encode_in_batches(
    embedder: BatchEmbedder, texts: Sequence[str], batch_size: int,
) -> list[Sequence[float]]:
    validate_batch_size(batch_size)
    vectors: list[Sequence[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        encoded = embedder.encode(batch)
        if len(encoded) != len(batch):
            raise ValueError("embedding encoder returned an incomplete batch")
        vectors.extend(encoded)
    return vectors


def build_index(
    path: str | Path, documents: Sequence[IndexDocument], *, embedder: BatchEmbedder,
    model_id: str, model_version: str, dimension: int,
    preprocessing_version: str = "exact-whole-document-v1", batch_size: int = 32,
) -> str:
    """Validate all sources, encode bounded batches and atomically write one index.

    No Mongo access, model loading or credentials are involved. Model identity
    and preprocessing identity are supplied by the caller, not inferred from text.
    """
    validate_build_configuration(
        model_id=model_id, model_version=model_version,
        preprocessing_version=preprocessing_version, dimension=dimension, batch_size=batch_size,
    )
    references = [document.reference() for document in documents]
    keys = [vector_id(reference.document.document_key) for reference in references]
    if len(keys) != len(set(keys)):
        raise ValueError("a document revision may occur only once in an index build")
    vectors = dict(zip(keys, encode_in_batches(
        embedder, [document.text for document in documents], batch_size)))
    return write_index(
        path, model_id=model_id, model_version=model_version,
        preprocessing_version=preprocessing_version, dimension=dimension,
        text_hashes={key: reference.embedded_segment.text_sha256
                     for key, reference in zip(keys, references)},
        vectors=vectors, references=dict(zip(keys, references)),
    )
