"""Incremental builds by document key and text digest, with a manifest per index."""

from __future__ import annotations

import json
from importlib import metadata

import pytest

from embedding.abbreviations import load_packaged_table
from embedding.document_index import DocumentIndex
from embedding.index_builder import IndexDocument
from embedding.index_provenance import DocumentReference, SegmentReference, text_hash
from embedding.indexing.incremental import (
    IndexIdentityMismatch,
    build_document_index,
    update_document_index,
)
from embedding.indexing.manifest import (
    IndexIdentity,
    manifest_path,
    preprocessing_version_for,
    read_manifest,
)

TABLE = load_packaged_table().identity
IDENTITY = IndexIdentity("fictional-model", "rev-1", 2,
                         preprocessing_version_for("whole-document-v1", TABLE), TABLE)


class CountingEncoder:
    def __init__(self):
        self.texts = []

    def encode(self, texts):
        self.texts.extend(texts)
        return [[float(len(text)), 1.0 + len(self.texts) / 10] for text in texts]


def document(key, text, revision="v1"):
    return IndexDocument(
        DocumentReference(key, "project", "corpus", key, revision, text_hash(text)), text,
        (SegmentReference("document", 0, len(text), text_hash(text)),))


def test_build_writes_index_and_manifest(tmp_path):
    path = tmp_path / "examples.json"
    written = build_document_index(path, [document("a", "alpha"), document("b", "beta")],
                                   embedder=CountingEncoder(), identity=IDENTITY)
    manifest = read_manifest(path)
    assert manifest == written.manifest
    assert manifest_path(path).name == "examples.manifest.json"
    assert DocumentIndex.load(path, manifest.index_revision).model_version == "rev-1"
    recorded = json.loads(manifest_path(path).read_text(encoding="utf-8"))
    assert recorded["abbreviation_table"]["sha256"] == TABLE.sha256
    assert TABLE.sha256 in recorded["preprocessing_version"]
    assert recorded["package"]["version"] == metadata.version("embedding")
    assert recorded["documents"] == {"a": text_hash("alpha"), "b": text_hash("beta")}
    assert written.encoded == ("a", "b") and written.reused == ()


def test_update_embeds_only_new_and_changed_documents(tmp_path):
    path = tmp_path / "index.json"
    build_document_index(path, [document("a", "alpha"), document("b", "beta"),
                                document("c", "gamma")], embedder=CountingEncoder(),
                         identity=IDENTITY)
    before = DocumentIndex.load(path, read_manifest(path).index_revision)
    encoder = CountingEncoder()
    written = update_document_index(
        path, [document("a", "alpha", revision="v2"), document("b", "beta, revised"),
               document("d", "delta")],
        embedder=encoder, identity=IDENTITY, remove=["c", "unknown"])
    assert encoder.texts == ["beta, revised", "delta"]
    assert (written.encoded, written.reused, written.kept, written.removed) == (
        ("b", "d"), ("a",), (), ("c",))
    after = DocumentIndex.load(path, written.manifest.index_revision)
    vector_a = after.vectors[after.document_vectors["a"]]
    assert vector_a == before.vectors[before.document_vectors["a"]]
    assert after.references[after.document_vectors["a"]].document.revision == "v2"
    assert dict(written.manifest.documents) == {
        "a": text_hash("alpha"), "b": text_hash("beta, revised"), "d": text_hash("delta")}


def test_unchanged_update_embeds_nothing_and_keeps_the_revision(tmp_path):
    path = tmp_path / "index.json"
    first = build_document_index(path, [document("a", "alpha"), document("b", "beta")],
                                 embedder=CountingEncoder(), identity=IDENTITY)
    original = path.read_bytes()
    encoder = CountingEncoder()
    second = update_document_index(path, [document("b", "beta")], embedder=encoder,
                                   identity=IDENTITY)
    assert encoder.texts == []
    assert second.kept == ("a",) and second.reused == ("b",)
    assert second.manifest.index_revision == first.manifest.index_revision
    assert path.read_bytes() == original


def test_update_without_index_builds(tmp_path):
    written = update_document_index(tmp_path / "new.json", [document("a", "alpha")],
                                    embedder=CountingEncoder(), identity=IDENTITY)
    assert written.encoded == ("a",)


def test_update_refuses_another_identity_or_a_missing_manifest(tmp_path):
    path = tmp_path / "index.json"
    build_document_index(path, [document("a", "alpha")], embedder=CountingEncoder(),
                         identity=IDENTITY)
    other_model = IndexIdentity("fictional-model", "rev-2", 2, IDENTITY.preprocessing_version,
                                TABLE)
    no_table = IndexIdentity("fictional-model", "rev-1", 2, "whole-document-v1")
    for identity in (other_model, no_table):
        with pytest.raises(IndexIdentityMismatch, match="rebuild"):
            update_document_index(path, [document("b", "beta")], embedder=CountingEncoder(),
                                  identity=identity)
    manifest_path(path).unlink()
    with pytest.raises(IndexIdentityMismatch, match="no manifest"):
        update_document_index(path, [document("b", "beta")], embedder=CountingEncoder(),
                              identity=IDENTITY)


def test_invalid_input_changes_nothing(tmp_path):
    path = tmp_path / "index.json"
    build_document_index(path, [document("a", "alpha")], embedder=CountingEncoder(),
                         identity=IDENTITY)
    original = path.read_bytes(), manifest_path(path).read_bytes()
    encoder = CountingEncoder()
    with pytest.raises(ValueError, match="both updated and removed"):
        update_document_index(path, [document("a", "alpha!")], embedder=encoder,
                              identity=IDENTITY, remove=["a"])
    with pytest.raises(ValueError, match="only once"):
        update_document_index(path, [document("b", "x"), document("b", "y")],
                              embedder=encoder, identity=IDENTITY)
    assert encoder.texts == []
    assert (path.read_bytes(), manifest_path(path).read_bytes()) == original
