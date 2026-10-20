"""The FAISS backend: same manifest and ranking as the JSON index, incremental by digest."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("faiss")

from embedding.cli import commands, main
from embedding.index_builder import IndexDocument
from embedding.index_provenance import DocumentReference, SegmentReference, text_hash
from embedding.indexing.backends import JsonBackend, backend_from_description
from embedding.indexing.faiss_backend import (
    FaissBackend,
    FaissDocumentIndex,
    mapping_path,
    vectors_path,
)
from embedding.indexing.incremental import (
    IndexIdentityMismatch,
    build_document_index,
    update_document_index,
)
from embedding.indexing.manifest import IndexIdentity, read_manifest

IDENTITY = IndexIdentity("fictional-model", "rev-1", 3, "whole-document-v1")
TEXTS = {
    "a": "Fictivus can. eccl. Nusquam.",
    "b": "Nemo de Nusquam, clericus",
    "c": "Petrus Fictivus, canonicus",
    "d": "Paulus de Nullibi, presbyter",
}


class Encoder:
    """Fixed vectors per text, so rankings are known; counts what it encoded."""

    vectors = {
        TEXTS["a"]: [1.0, 0.0, 0.0],
        TEXTS["b"]: [0.8, 0.6, 0.0],
        TEXTS["c"]: [0.8, 0.0, 0.6],  # ties with b against a
        TEXTS["d"]: [0.0, 0.0, 1.0],
        "changed": [0.0, 1.0, 0.0],
    }

    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode(self, texts):
        self.texts.extend(texts)
        return [self.vectors[text] for text in texts]


def document(key, text):
    return IndexDocument(
        DocumentReference(key, "project", "corpus", key, "v1", text_hash(text)), text,
        (SegmentReference("document", 0, len(text), text_hash(text)),))


def documents(texts=TEXTS):
    return [document(key, text) for key, text in texts.items()]


def build(path, backend, texts=TEXTS):
    return build_document_index(path, documents(texts), embedder=Encoder(), identity=IDENTITY,
                                backend=backend)


def test_build_writes_the_shared_manifest_and_a_revision_over_the_vectors(tmp_path):
    path = tmp_path / "corpus.faiss"
    written = build(path, FaissBackend())
    manifest = read_manifest(path)
    assert manifest == written.manifest
    assert dict(manifest.backend) == {"kind": "faiss", "factory": "Flat",
                                      "metric": "inner_product"}
    assert dict(manifest.documents) == {key: text_hash(text) for key, text in TEXTS.items()}
    mapping = json.loads(mapping_path(path).read_text(encoding="utf-8"))
    assert mapping["index_revision"] == manifest.index_revision
    assert path.exists() and vectors_path(path).exists()


def test_rankings_equal_the_json_index(tmp_path):
    faiss_path = tmp_path / "x.faiss"
    build(faiss_path, FaissBackend())
    manifest = read_manifest(faiss_path)
    faiss_index = backend_from_description(manifest.backend).load(faiss_path,
                                                                  manifest.index_revision)
    json_path = tmp_path / "x.json"
    build(json_path, JsonBackend())
    json_index = JsonBackend().load(json_path, read_manifest(json_path).index_revision)
    eligible = {key: text_hash(text) for key, text in TEXTS.items()}
    for query in TEXTS:
        expected = json_index.similar(query, eligible[query], eligible, 3)
        found = faiss_index.similar(query, eligible[query], eligible, 3)
        assert [hit.document_id for hit in found.hits] == \
            [hit.document_id for hit in expected.hits]
        assert [hit.score for hit in found.hits] == pytest.approx(
            [hit.score for hit in expected.hits], abs=1e-6)


def test_ties_are_ordered_by_key_and_the_query_is_skipped(tmp_path):
    path = tmp_path / "x.faiss"
    build(path, FaissBackend())
    index = FaissDocumentIndex.load(path, read_manifest(path).index_revision)
    result = index.similar("a", text_hash(TEXTS["a"]), dict(index.document_text_hashes), 2)
    assert [hit.document_id for hit in result.hits] == ["b", "c"]
    assert result.hits[0].score == pytest.approx(0.8)


def test_eligibility_is_by_exact_text_hash_and_exclusions_apply(tmp_path):
    path = tmp_path / "x.faiss"
    build(path, FaissBackend())
    index = FaissDocumentIndex.load(path, read_manifest(path).index_revision)
    stale = {"b": text_hash("an older text of b"), "c": text_hash(TEXTS["c"]),
             "d": text_hash(TEXTS["d"])}
    result = index.similar_to_vector([1, 0, 0], stale, 10, exclude={"d"})
    assert [hit.document_id for hit in result.hits] == ["c"]
    everything = index.similar_to_vector([1, 0, 0], None, 10)
    assert [hit.document_id for hit in everything.hits] == ["a", "b", "c", "d"]
    assert index.similar_to_vector([1, 0, 0], {}, 10).reason == "no_eligible_candidates"


def test_update_embeds_only_new_and_changed_documents_and_keeps_vectors(tmp_path):
    path = tmp_path / "x.faiss"
    first = build(path, FaissBackend())
    before = vectors_path(path).read_bytes()
    encoder = Encoder()
    again = update_document_index(path, documents(), embedder=encoder, identity=IDENTITY,
                                  backend=FaissBackend())
    assert encoder.texts == [] and again.manifest.index_revision == first.manifest.index_revision
    assert vectors_path(path).read_bytes() == before
    changed = update_document_index(path, [document("b", "changed")], embedder=encoder,
                                    identity=IDENTITY, backend=FaissBackend(), remove=["d"])
    assert encoder.texts == ["changed"]
    assert changed.removed == ("d",) and set(changed.kept) == {"a", "c"}
    index = FaissDocumentIndex.load(path, changed.manifest.index_revision)
    assert set(index.document_vectors) == {"a", "b", "c"}


def test_update_refuses_another_backend(tmp_path):
    path = tmp_path / "x.faiss"
    build(path, FaissBackend())
    with pytest.raises(IndexIdentityMismatch, match="backend"):
        update_document_index(path, documents(), embedder=Encoder(), identity=IDENTITY,
                              backend=FaissBackend("HNSW32"))


def test_changed_vectors_are_detected(tmp_path):
    path = tmp_path / "x.faiss"
    revision = build(path, FaissBackend()).manifest.index_revision
    data = bytearray(vectors_path(path).read_bytes())
    data[-1] ^= 0x01
    vectors_path(path).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="vectors differ"):
        FaissDocumentIndex.load(path, revision)


@pytest.mark.parametrize("backend", [FaissBackend(metric="l2"), FaissBackend("HNSW8")])
def test_other_metrics_and_factories_give_the_cosine(tmp_path, backend):
    path = tmp_path / "x.faiss"
    build(path, backend)
    index = backend.load(path, read_manifest(path).index_revision)
    result = index.similar_to_vector([1, 0, 0], None, 2)
    assert [hit.document_id for hit in result.hits] == ["a", "b"]
    assert [hit.score for hit in result.hits] == pytest.approx([1.0, 0.8], abs=1e-6)


def test_cli_builds_and_queries_a_faiss_index(tmp_path, monkeypatch):
    commit = "0123456789abcdef0123456789abcdef01234567"
    snapshot = tmp_path / "cache" / "models--fictional--encoder" / "snapshots" / commit
    snapshot.mkdir(parents=True)
    devices: list[str] = []

    def load_encoder(model, batch_size, device):
        devices.append(device)
        return Encoder(), 3

    monkeypatch.setattr(commands, "load_encoder", load_encoder)
    lines = [json.dumps({"document_key": key, "project_id": "project", "corpus_id": "corpus",
                         "document_id": key, "revision": "v1", "text": text})
             for key, text in TEXTS.items()]
    (tmp_path / "documents.jsonl").write_text("\n".join(lines), encoding="utf-8")
    index = tmp_path / "out" / "corpus.faiss"
    common = ["--model-cache", tmp_path / "cache", "--model-id", "fictional/encoder",
              "--model-revision", commit]
    assert main([str(argument) for argument in [
        "index", "build", "--index", index, "--documents", tmp_path / "documents.jsonl",
        "--backend", "faiss", "--device", "auto", "--output", tmp_path / "build.json",
        *common]]) == 0
    built = json.loads((tmp_path / "build.json").read_text(encoding="utf-8"))
    assert built["index"]["backend"]["kind"] == "faiss" and devices == ["auto"]
    assert main([str(argument) for argument in [
        "index", "query", "--index", index, "--document", "a", "--limit", "2",
        "--output", tmp_path / "hits.json"]]) == 0
    hits = json.loads((tmp_path / "hits.json").read_text(encoding="utf-8"))
    assert [hit["document_key"] for hit in hits["hits"]] == ["b", "c"]
    assert hits["index"]["index_revision"] == built["index"]["index_revision"]
