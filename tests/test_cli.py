"""The sandbox CLI: files in, JSON out, model from a cache folder, no sockets."""

from __future__ import annotations

import hashlib
import json
import socket

import pytest

from embedding.cli import commands, main
from embedding.index_provenance import text_hash
from embedding.local_encoder import resolve_cached_model

COMMIT = "0123456789abcdef0123456789abcdef01234567"
DOCUMENTS = [
    {"document_key": "letter-1", "text": "Fictivus can. eccl. Nusquam. provisio"},
    {"document_key": "letter-2", "text": "Nemo de Nusquam, clericus"},
    {"document_key": "letter-3", "text": "Petrus Fictivus can. eccl. Nusquam."},
]


class Encoder:
    texts: list[str] = []

    def encode(self, texts):
        Encoder.texts.extend(texts)
        return [[digest / 255 + 0.01 for digest in hashlib.sha256(t.encode()).digest()[:3]]
                for t in texts]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    def refuse(*arguments, **keywords):
        raise AssertionError("the CLI opened a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(commands, "load_encoder", lambda model, batch_size, device: (Encoder(), 3))
    Encoder.texts = []
    repository = tmp_path / "cache" / "models--fictional--encoder"
    (repository / "snapshots" / COMMIT).mkdir(parents=True)
    (repository / "refs").mkdir()
    (repository / "refs" / "main").write_text(COMMIT, encoding="utf-8")
    write_documents(tmp_path / "run" / "documents.jsonl", DOCUMENTS)
    return tmp_path


def write_documents(path, documents):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"project_id": "project", "corpus_id": "letters",
                         "document_id": d["document_key"], "revision": "v1", **d})
             for d in documents]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(*arguments):
    assert main([str(argument) for argument in arguments]) == 0


def model_arguments(workspace):
    return ("--model-cache", workspace / "cache", "--model-id", "fictional/encoder")


def test_build_update_and_query_through_files(workspace):
    out = workspace / "run" / "out"
    index = out / "examples.json"
    run("index", "build", "--index", index, "--documents", workspace / "run" / "documents.jsonl",
        "--expand-abbreviations", *model_arguments(workspace), "--output", out / "build.json")
    built = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert built["index"]["model_version"] == COMMIT
    assert built["index"]["abbreviation_table"]["name"] == "rg-abbreviations"
    assert built["encoded"] == ["letter-1", "letter-2", "letter-3"]
    assert Encoder.texts[0] == "Fictivus can. ecclesia Nusquam. provisio"  # expanded text
    manifest = json.loads((out / "examples.manifest.json").read_text(encoding="utf-8"))
    assert manifest["index_revision"] == built["index"]["index_revision"]

    changed = [*DOCUMENTS[:2], {"document_key": "letter-4", "text": "Nemo Fictivus"}]
    write_documents(workspace / "run" / "changed.jsonl", changed)
    (workspace / "run" / "remove.txt").write_text("letter-3\n", encoding="utf-8")
    Encoder.texts = []
    run("index", "update", "--index", index, "--documents", workspace / "run" / "changed.jsonl",
        "--remove-file", workspace / "run" / "remove.txt", "--expand-abbreviations",
        *model_arguments(workspace), "--output", out / "update.json")
    updated = json.loads((out / "update.json").read_text(encoding="utf-8"))
    assert Encoder.texts == ["Nemo Fictivus"]
    assert (updated["encoded"], updated["reused"], updated["removed"]) == (
        ["letter-4"], ["letter-1", "letter-2"], ["letter-3"])

    run("index", "query", "--index", index, "--text", "Fictivus can. eccl. Nusquam. provisio",
        "--model-cache", workspace / "cache", "--limit", "3", "--output", out / "text.json")
    by_text = json.loads((out / "text.json").read_text(encoding="utf-8"))
    assert by_text["query"]["embedded_text"] == "Fictivus can. ecclesia Nusquam. provisio"
    assert by_text["hits"][0]["document_key"] == "letter-1"
    assert by_text["hits"][0]["score"] == pytest.approx(1.0)
    assert by_text["index"]["index_revision"] == updated["index"]["index_revision"]

    run("index", "query", "--index", index, "--document", "letter-1", "--output",
        out / "document.json")
    by_document = json.loads((out / "document.json").read_text(encoding="utf-8"))
    assert [hit["document_key"] for hit in by_document["hits"]] == ["letter-4", "letter-2"] or \
        sorted(hit["document_key"] for hit in by_document["hits"]) == ["letter-2", "letter-4"]

    (workspace / "run" / "vector.json").write_text("[1, 0, 0]", encoding="utf-8")
    (workspace / "run" / "eligible.jsonl").write_text(
        json.dumps({"document_key": "letter-2", "text": "Nemo de Nusquam, clericus"}) + "\n"
        + json.dumps({"document_key": "letter-4", "text_sha256": "0" * 64}) + "\n",
        encoding="utf-8")
    run("index", "query", "--index", index, "--vector-file", workspace / "run" / "vector.json",
        "--eligible", workspace / "run" / "eligible.jsonl", "--output", out / "vector.json")
    by_vector = json.loads((out / "vector.json").read_text(encoding="utf-8"))
    assert [hit["document_key"] for hit in by_vector["hits"]] == ["letter-2"]
    assert by_vector["hits"][0]["text_sha256"] == text_hash("Nemo de Nusquam, clericus")


def test_errors_are_json_on_stderr(workspace, capsys):
    code = main(["index", "query", "--index", str(workspace / "missing.json"),
                 "--document", "x"])
    assert code == 1
    assert "error" in json.loads(capsys.readouterr().err)


def test_cached_model_resolution_is_offline_and_explicit(workspace):
    model = resolve_cached_model(workspace / "cache", "fictional/encoder")
    assert (model.revision, model.path.name) == (COMMIT, COMMIT)
    assert resolve_cached_model(workspace / "cache", "fictional/encoder", COMMIT) == model
    with pytest.raises(ValueError, match="embedding model fetch"):
        resolve_cached_model(workspace / "cache", "fictional/other")
