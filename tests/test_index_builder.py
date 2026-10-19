"""Offline production contracts; these encoders do not measure model quality."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from embedding.document_index import DocumentIndex, _revision
from embedding.index_builder import IndexDocument, build_index
from embedding.index_provenance import DocumentReference, SegmentReference, text_hash
from embedding.local_encoder import LocalSentenceTransformer


class Encoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return [[1.0, float(index)] for index, _ in enumerate(texts)]


def document(key, text):
    return IndexDocument(
        DocumentReference(key, "project", "letters", "record/" + key, "source-v1", text_hash(text)),
        text, (SegmentReference("body", 0, len(text), text_hash(text)),),
    )


def build(path, documents, encoder=None, **kwargs):
    return build_index(path, documents, embedder=encoder or Encoder(), model_id="test-encoder",
                       model_version=kwargs.pop("model_version", "checkpoint-1"), dimension=2, **kwargs)


def test_batched_production_and_explicit_vector_to_document_mapping(tmp_path):
    encoder = Encoder()
    sources = [document("opaque-q", "A😀é"), document("opaque-a", "A candidate"),
               document("opaque-b", "Other candidate")]
    path = tmp_path / "index.json"
    revision = build(path, sources, encoder, batch_size=2)
    index = DocumentIndex.load(path, revision)
    assert encoder.calls == [[source.text for source in sources[:2]], [sources[2].text]]
    assert set(index.vectors).isdisjoint(index.document_vectors)
    mapped = index.references[index.document_vectors["opaque-q"]]
    assert mapped.document.document_id == "record/opaque-q"
    assert mapped.document.revision == "source-v1"
    assert mapped.embedded_segment.end == len("A😀é")
    assert mapped.source_segments == sources[0].source_segments
    assert index.similar("opaque-q", text_hash(sources[0].text),
                         {"opaque-a": text_hash(sources[1].text)}, 1).hits[0].document_id == "opaque-a"
    assert index.similar("opaque-q", "0" * 64, {"opaque-a": text_hash(sources[1].text)}, 1).reason == "missing_query_vector"


def test_invalid_source_is_rejected_before_encoding_or_replacing_file(tmp_path):
    path = tmp_path / "index.json"
    source = document("key", "exact text")
    revision = build(path, [source])
    original = path.read_bytes()
    encoder = Encoder()
    for invalid in (
        replace(source, text="different text"),
        replace(source, source_segments=(replace(source.source_segments[0], text_sha256="0" * 64),)),
    ):
        with pytest.raises(ValueError, match="text|hash"):
            build(path, [invalid], encoder)
    with pytest.raises(ValueError, match="once"):
        build(path, [source, source], encoder)
    assert encoder.calls == []
    assert path.read_bytes() == original
    assert DocumentIndex.load(path, revision).revision == revision


def test_encoder_failure_and_manifest_identity(tmp_path):
    path = tmp_path / "index.json"
    sources = [document("key", "text")]
    first = build(path, sources)
    original = path.read_bytes()

    class Incomplete:
        def encode(self, texts):
            return []

    with pytest.raises(ValueError, match="incomplete"):
        build(path, sources, Incomplete())
    assert path.read_bytes() == original
    assert build(path, sources, model_version="checkpoint-2") != first
    assert build(path, sources, preprocessing_version="explicit-policy-v2") != first


def test_invalid_encoded_vector_preserves_previous_export(tmp_path):
    path = tmp_path / "index.json"
    sources = [document("key", "text")]
    build(path, sources)
    original = path.read_bytes()

    class WrongDimension:
        def encode(self, texts):
            return [[1.0] for _ in texts]

    with pytest.raises(ValueError, match="dimension"):
        build(path, sources, WrongDimension())
    assert path.read_bytes() == original


def test_mapping_hash_and_old_format_rejected_even_with_recomputed_revision(tmp_path):
    path = tmp_path / "index.json"
    build(path, [document("key", "text")])
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("index_revision")
    vector_key = next(iter(payload["references"]))
    payload["references"][vector_key]["embedded_segment"]["text_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="full-text"):
        DocumentIndex(payload, _revision(payload))
    payload["schema_version"] = 1
    with pytest.raises(ValueError, match="rebuild"):
        DocumentIndex(payload, _revision(payload))


@pytest.mark.parametrize("field", ("model_id", "model_version", "preprocessing_version"))
def test_padded_model_metadata_is_rejected_when_loading(tmp_path, field):
    path = tmp_path / "index.json"
    build(path, [document("key", "text")])
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("index_revision")
    payload[field] = " padded "
    with pytest.raises(ValueError, match="unpadded"):
        DocumentIndex(payload, _revision(payload))


def test_local_model_adapter_forbids_download_and_remote_code(tmp_path, monkeypatch):
    from types import SimpleNamespace

    observed = {}

    class Model:
        def __init__(self, path, **kwargs):
            observed.update(path=path, **kwargs)

        def encode(self, texts, **kwargs):
            observed.update(encode=kwargs)
            return SimpleNamespace(tolist=lambda: [[1.0, 0.0] for _ in texts])

    monkeypatch.setattr("embedding.local_encoder.import_module",
                        lambda name: SimpleNamespace(SentenceTransformer=Model))
    encoder = LocalSentenceTransformer(tmp_path)
    assert encoder.encode(["text"]) == [[1.0, 0.0]]
    assert observed["local_files_only"] is True
    assert observed["trust_remote_code"] is False
    assert observed["encode"]["show_progress_bar"] is False
