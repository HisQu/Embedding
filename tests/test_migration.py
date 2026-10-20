"""One-time migration from v1 stores: reuse verified vectors, re-embed the rest."""

from __future__ import annotations

import hashlib
import json

import pytest

from embedding.index_builder import IndexDocument
from embedding.index_provenance import DocumentReference, SegmentReference, text_hash
from embedding.indexing.manifest import IndexIdentity, read_manifest
from embedding.indexing.migration import (
    FaissStoreVectors,
    SchemaOneIndexVectors,
    migrate_index,
)

IDENTITY = IndexIdentity("fictional-model", "rev-1", 4, "exact-whole-document-v1")
TEXTS = {f"doc-{number}": f"Fictivus de Nowhere, letter {number}." for number in range(40)}


def vector(text):
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [digest[index] / 255 + 0.01 for index in range(4)]


class Encoder:
    def __init__(self):
        self.texts = []

    def encode(self, texts):
        self.texts.extend(texts)
        return [vector(text) for text in texts]


def document(key, text):
    return IndexDocument(
        DocumentReference(key, "project", "corpus", key, "v1", text_hash(text)), text,
        (SegmentReference("document", 0, len(text), text_hash(text)),))


def write_schema_one(path, texts, **overrides):
    payload = {"schema_version": 1, "model_id": "fictional-model", "model_version": "rev-1",
               "preprocessing_version": "exact-whole-document-v1", "dimension": 4,
               "text_hashes": {key: text_hash(text) for key, text in texts.items()},
               "vectors": {key: vector(text) for key, text in texts.items()}, **overrides}
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    revision = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    path.write_text(json.dumps({"index_revision": revision, **payload}), encoding="utf-8")


def test_schema_one_vectors_with_matching_text_are_reused(tmp_path):
    old = tmp_path / "old.json"
    write_schema_one(old, TEXTS)
    documents = [document(key, text) for key, text in TEXTS.items()]
    documents[0] = document("doc-0", "a revised text")
    encoder = Encoder()
    report = migrate_index(tmp_path / "new.json", documents,
                           source=SchemaOneIndexVectors(old, identity=IDENTITY),
                           embedder=encoder, identity=IDENTITY, verify_sample=5)
    assert report.stored_vectors_used and report.verified == 5
    assert report.stored_vectors_found == 39
    assert len(encoder.texts) == 5 + 1  # the sample and the revised document
    assert report.write.encoded == ("doc-0",)
    assert read_manifest(tmp_path / "new.json").documents["doc-0"] == text_hash("a revised text")


def test_schema_one_of_another_model_is_refused(tmp_path):
    old = tmp_path / "old.json"
    write_schema_one(old, TEXTS, model_version="rev-0")
    with pytest.raises(ValueError, match="re-embedding"):
        SchemaOneIndexVectors(old, identity=IDENTITY)


def faiss_store(path, vectors_by_id):
    faiss = pytest.importorskip("faiss")
    numpy = pytest.importorskip("numpy")
    index = faiss.IndexIDMap(faiss.IndexFlatIP(4))
    ids = list(vectors_by_id)
    index.add_with_ids(numpy.array([vectors_by_id[i] for i in ids], dtype="float32"),
                       numpy.array(ids, dtype="int64"))
    faiss.write_index(index, str(path))


def test_faiss_store_vectors_are_reused_after_verification(tmp_path):
    store = tmp_path / "all-mpnet-base-v2_resolved"
    faiss_store(store, {10300001001 + n: vector(TEXTS[f"doc-{n}"]) for n in range(40)})
    ids = {f"doc-{n}": 10300001001 + n for n in range(40)}
    encoder = Encoder()
    report = migrate_index(tmp_path / "new.json",
                           [document(key, text) for key, text in TEXTS.items()],
                           source=FaissStoreVectors(store, legacy_ids=ids), embedder=encoder,
                           identity=IDENTITY)
    assert report.stored_vectors_used and report.minimum_cosine > 0.9999
    assert len(encoder.texts) == 16
    assert report.write.encoded == ()


def test_wrong_faiss_mapping_falls_back_to_re_embedding(tmp_path):
    store = tmp_path / "store"
    faiss_store(store, {n: vector(TEXTS[f"doc-{(n + 1) % 40}"]) for n in range(40)})
    encoder = Encoder()
    report = migrate_index(tmp_path / "new.json",
                           [document(key, text) for key, text in TEXTS.items()],
                           source=FaissStoreVectors(store, legacy_ids={
                               f"doc-{n}": n for n in range(40)}),
                           embedder=encoder, identity=IDENTITY)
    assert not report.stored_vectors_used
    assert sorted(encoder.texts) == sorted(TEXTS.values())  # each text embedded once


def test_a_v1_faiss_store_migrates_into_the_faiss_backend(tmp_path):
    from embedding.indexing.faiss_backend import FaissBackend, FaissDocumentIndex

    store = tmp_path / "paraphrase-multilingual-mpnet_resolved"
    faiss_store(store, {10300001001 + n: vector(TEXTS[f"doc-{n}"]) for n in range(40)})
    encoder = Encoder()
    report = migrate_index(tmp_path / "corpus.faiss",
                           [document(key, text) for key, text in TEXTS.items()],
                           source=FaissStoreVectors(store, legacy_ids={
                               f"doc-{n}": 10300001001 + n for n in range(40)}),
                           embedder=encoder, identity=IDENTITY, backend=FaissBackend())
    assert report.stored_vectors_used and report.write.encoded == ()
    manifest = read_manifest(tmp_path / "corpus.faiss")
    assert manifest.backend["kind"] == "faiss"
    index = FaissDocumentIndex.load(tmp_path / "corpus.faiss", manifest.index_revision)
    hits = index.similar_to_vector(vector(TEXTS["doc-7"]), None, 1).hits
    assert hits[0].document_id == "doc-7"


def test_the_cli_migrates_a_v1_store(tmp_path, monkeypatch):
    from embedding.cli import commands, main

    store = tmp_path / "store"
    faiss_store(store, {10300001001 + n: vector(TEXTS[f"doc-{n}"]) for n in range(40)})
    commit = "0123456789abcdef0123456789abcdef01234567"
    (tmp_path / "cache" / "models--fictional--model" / "snapshots" / commit).mkdir(
        parents=True)
    monkeypatch.setattr(commands, "load_encoder",
                        lambda model, batch_size, device: (Encoder(), 4))
    (tmp_path / "documents.jsonl").write_text("\n".join(
        json.dumps({"document_key": key, "project_id": "project", "corpus_id": "corpus",
                    "document_id": key, "revision": "v1", "text": text})
        for key, text in TEXTS.items()), encoding="utf-8")
    (tmp_path / "ids.jsonl").write_text("\n".join(
        json.dumps({"document_key": f"doc-{n}", "faiss_id": 10300001001 + n})
        for n in range(40)), encoding="utf-8")
    assert main([str(argument) for argument in [
        "index", "migrate", "--index", tmp_path / "corpus.faiss", "--backend", "faiss",
        "--documents", tmp_path / "documents.jsonl", "--v1-faiss-store", store,
        "--legacy-ids", tmp_path / "ids.jsonl", "--model-cache", tmp_path / "cache",
        "--model-id", "fictional/model", "--model-revision", commit,
        "--output", tmp_path / "migration.json"]]) == 0
    result = json.loads((tmp_path / "migration.json").read_text(encoding="utf-8"))
    assert result["stored_vectors_used"] and result["encoded"] == 0
    assert result["index"]["backend"]["kind"] == "faiss"
    assert result["index"]["document_count"] == 40
