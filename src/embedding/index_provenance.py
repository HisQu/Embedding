"""Exact source and segment identities for whole-document vector indexes."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Mapping, cast


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require_index_identifier(value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("index identifiers must be nonempty unpadded strings")
    value.encode("utf-8")
    return value


def _hash(value: object) -> str:
    result = require_index_identifier(value)
    if len(result) != 64 or any(character not in "0123456789abcdef" for character in result):
        raise ValueError("index source hashes must be lowercase SHA-256")
    return result


def _fields(value: object, expected: set[str]) -> Mapping[str, object]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("index provenance has missing or unexpected fields")
    return cast(Mapping[str, object], value)


@dataclass(frozen=True)
class DocumentReference:
    document_key: str
    project_id: str
    corpus_id: str
    document_id: str
    revision: str
    text_sha256: str

    def __post_init__(self) -> None:
        for value in (self.document_key, self.project_id, self.corpus_id,
                      self.document_id, self.revision):
            require_index_identifier(value)
        _hash(self.text_sha256)

    @classmethod
    def parse(cls, value: object) -> DocumentReference:
        fields = _fields(value, set(cls.__dataclass_fields__))
        return cls(**{key: require_index_identifier(item) for key, item in fields.items()})


@dataclass(frozen=True)
class SegmentReference:
    segment_id: str
    start: int
    end: int
    text_sha256: str

    def __post_init__(self) -> None:
        require_index_identifier(self.segment_id)
        _hash(self.text_sha256)
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError("index segments need nonempty code-point spans")

    @classmethod
    def parse(cls, value: object) -> SegmentReference:
        fields = _fields(value, set(cls.__dataclass_fields__))
        start, end = fields["start"], fields["end"]
        if type(start) is not int or type(end) is not int:
            raise ValueError("index segment offsets must be integers")
        return cls(require_index_identifier(fields["segment_id"]), start, end,
                   _hash(fields["text_sha256"]))


@dataclass(frozen=True)
class VectorReference:
    document: DocumentReference
    embedded_segment: SegmentReference
    source_segments: tuple[SegmentReference, ...]

    def __post_init__(self) -> None:
        embedded = self.embedded_segment
        if (embedded.segment_id != "document" or embedded.start != 0
                or embedded.text_sha256 != self.document.text_sha256):
            raise ValueError("whole-document index requires an exact full-text vector span")
        ids = [segment.segment_id for segment in self.source_segments]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("index source segments must be present and unique")
        if any(segment.end > embedded.end for segment in self.source_segments):
            raise ValueError("index source segment lies outside the document")

    def to_dict(self) -> dict[str, object]:
        return cast(dict[str, object], asdict(self))

    @classmethod
    def parse(cls, value: object) -> VectorReference:
        fields = _fields(value, set(cls.__dataclass_fields__))
        segments = fields["source_segments"]
        if not isinstance(segments, (list, tuple)):
            raise ValueError("index source segments must be a sequence")
        return cls(DocumentReference.parse(fields["document"]),
                   SegmentReference.parse(fields["embedded_segment"]),
                   tuple(SegmentReference.parse(segment) for segment in segments))


def whole_document_reference(
    document: DocumentReference, text: str, source_segments: tuple[SegmentReference, ...],
) -> VectorReference:
    """Verify full source bytes and every segment before producing vector provenance."""
    if text_hash(text) != document.text_sha256:
        raise ValueError("index document text differs from its exact source revision")
    reference = VectorReference(document, SegmentReference("document", 0, len(text),
                                document.text_sha256), source_segments)
    for segment in source_segments:
        if text_hash(text[segment.start:segment.end]) != segment.text_sha256:
            raise ValueError("index source segment hash differs from its exact text span")
    return reference
