"""The CLI's file inputs: documents, eligible sets, key lists and vectors.

Documents are JSON Lines, one object per line:

    {"document_key": "...", "project_id": "...", "corpus_id": "...",
     "document_id": "...", "revision": "...", "text": "...",
     "segments": [{"segment_id": "...", "start": 0, "end": 12}]}

`segments` are optional (default: one segment `document` over the whole text) and use
code-point offsets into `text`. With abbreviation expansion the indexed text is the
expanded text, and segments are mapped onto it through the expansion's source map.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

from ..abbreviations import AbbreviationTable, expand_abbreviations
from ..index_builder import IndexDocument
from ..index_provenance import DocumentReference, SegmentReference, text_hash

DOCUMENT_FIELDS = ("document_key", "project_id", "corpus_id", "document_id", "revision", "text")


@dataclass(frozen=True)
class Preprocessing:
    """What happens to a text before it is embedded; the same for documents and queries."""

    table: AbbreviationTable | None

    def text(self, text: str) -> str:
        return expand_abbreviations(text, self.table).expanded_text if self.table else text

    def document(self, fields: Mapping[str, object], line: int) -> IndexDocument:
        values = {name: _string(fields, name, line) for name in DOCUMENT_FIELDS}
        original = values.pop("text")
        spans = _segments(fields, len(original), line)
        text = original
        if self.table is not None:
            expansion = expand_abbreviations(original, self.table)
            text = expansion.expanded_text
            spans = [(segment_id, *expansion.expanded_span(start, end))
                     for segment_id, start, end in spans]
        segments = tuple(SegmentReference(segment_id, start, end, text_hash(text[start:end]))
                         for segment_id, start, end in spans)
        return IndexDocument(DocumentReference(text_sha256=text_hash(text), **values), text,
                             segments)


def read_documents(path: str | Path, preprocessing: Preprocessing) -> list[IndexDocument]:
    return [preprocessing.document(fields, line) for line, fields in _json_lines(path)]


def read_eligible(path: str | Path, preprocessing: Preprocessing) -> dict[str, str]:
    """Lines `{"document_key", "text_sha256"}` (of the indexed text) or `{"document_key", "text"}`."""
    eligible: dict[str, str] = {}
    for line, fields in _json_lines(path):
        key = _string(fields, "document_key", line)
        if "text_sha256" in fields:
            eligible[key] = _string(fields, "text_sha256", line)
        else:
            eligible[key] = text_hash(preprocessing.text(_string(fields, "text", line)))
    return eligible


def read_keys(path: str | Path) -> list[str]:
    """One document key per line; blank lines are ignored."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def read_legacy_ids(path: str | Path) -> dict[str, int]:
    """Lines `{"document_key", "faiss_id"}`: which v1 FAISS ID was embedded from exactly
    the document's text."""
    ids: dict[str, int] = {}
    for line, fields in _json_lines(path):
        faiss_id = fields.get("faiss_id")
        if type(faiss_id) is not int:
            raise ValueError(f"line {line}: 'faiss_id' must be an integer")
        ids[_string(fields, "document_key", line)] = faiss_id
    return ids


def read_vector(path: str | Path) -> list[float]:
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, list) or not all(type(value) in (int, float) for value in values):
        raise ValueError("a vector file holds one JSON array of numbers")
    return [float(value) for value in values]


def _json_lines(path: str | Path) -> Iterator[tuple[int, Mapping[str, object]]]:
    with Path(path).open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            fields = json.loads(line)
            if not isinstance(fields, dict):
                raise ValueError(f"{path}:{number}: each line must be a JSON object")
            yield number, fields


def _string(fields: Mapping[str, object], name: str, line: int) -> str:
    value = fields.get(name)
    if not isinstance(value, str):
        raise ValueError(f"line {line}: {name!r} must be a string")
    return value


def _segments(fields: Mapping[str, object], length: int,
              line: int) -> list[tuple[str, int, int]]:
    """(segment_id, start, end) per segment; default one segment over the whole text."""
    raw = fields.get("segments", [{"segment_id": "document", "start": 0, "end": length}])
    if not isinstance(raw, list):
        raise ValueError(f"line {line}: segments must be a list")
    segments: list[tuple[str, int, int]] = []
    for segment in raw:
        if not isinstance(segment, dict) or set(segment) != {"segment_id", "start", "end"}:
            raise ValueError(f"line {line}: segments need segment_id, start and end")
        segment_id, start, end = segment["segment_id"], segment["start"], segment["end"]
        if not isinstance(segment_id, str) or type(start) is not int or type(end) is not int:
            raise ValueError(f"line {line}: segment_id is a string, start and end integers")
        segments.append((segment_id, start, end))
    return segments
