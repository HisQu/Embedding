"""`fetch_model` takes only what the local encoder reads, not every export a checkpoint has."""

from __future__ import annotations

import fnmatch
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from embedding.local_encoder import fetch_model

COMMIT = "4328cf26390c98c5e3c738b4460a05b95f4911f5"
# The files of sentence-transformers/paraphrase-multilingual-mpnet-base-v2 at that commit,
# 11 GB in all: the encoder needs the configs, the tokenizer and one copy of the weights.
DEFAULT_MODEL_FILES = [
    ".gitattributes", "1_Pooling/config.json", "README.md", "config.json",
    "config_sentence_transformers.json", "model.safetensors", "modules.json",
    "onnx/model.onnx", "onnx/model_O1.onnx", "onnx/model_O2.onnx", "onnx/model_O3.onnx",
    "onnx/model_O4.onnx", "onnx/model_qint8_arm64.onnx", "onnx/model_qint8_avx512.onnx",
    "onnx/model_qint8_avx512_vnni.onnx", "onnx/model_quint8_avx2.onnx",
    "openvino/openvino_model.bin", "openvino/openvino_model.xml",
    "openvino/openvino_model_qint8_quantized.bin", "openvino/openvino_model_qint8_quantized.xml",
    "pytorch_model.bin", "sentence_bert_config.json", "sentencepiece.bpe.model",
    "special_tokens_map.json", "tf_model.h5", "tokenizer.json", "tokenizer_config.json",
]
DEFAULT_MODULES = [
    {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
    {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
]


class Hub:
    """A stand-in for huggingface_hub over one repository, filtering as `snapshot_download` does."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    def HfApi(self):  # noqa: N802 - the hub's name
        siblings = [SimpleNamespace(rfilename=name) for name in self.files]
        return SimpleNamespace(model_info=lambda model_id, revision: SimpleNamespace(
            sha=COMMIT, siblings=siblings))

    def hf_hub_download(self, model_id, filename, *, revision, cache_dir):
        return str(self._write(model_id, cache_dir, [filename]) / filename)

    def snapshot_download(self, model_id, *, revision, cache_dir, allow_patterns=None):
        names = [name for name in self.files if allow_patterns is None
                 or any(fnmatch.fnmatch(name, pattern) for pattern in allow_patterns)]
        snapshot = self._write(model_id, cache_dir, names)
        if revision != COMMIT:
            refs = snapshot.parent.parent / "refs"
            refs.mkdir(exist_ok=True)
            (refs / revision).write_text(COMMIT, encoding="utf-8")
        return str(snapshot)

    def _write(self, model_id, cache_dir, names):
        snapshot = Path(cache_dir) / ("models--" + model_id.replace("/", "--")) / "snapshots" / COMMIT
        for name in names:
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            (snapshot / name).write_bytes(self.files[name])
        return snapshot


def fetched(snapshot: Path) -> list[str]:
    return sorted(path.relative_to(snapshot).as_posix() for path in snapshot.rglob("*")
                  if path.is_file())


def test_the_default_model_is_fetched_without_its_other_exports(tmp_path, monkeypatch):
    files = {name: b"weights" for name in DEFAULT_MODEL_FILES}
    files["modules.json"] = json.dumps(DEFAULT_MODULES).encode()
    monkeypatch.setitem(sys.modules, "huggingface_hub", Hub(files))

    model = fetch_model(tmp_path, revision="main")

    assert (model.revision, model.path.name) == (COMMIT, COMMIT)
    assert fetched(model.path) == [
        ".gitattributes", "1_Pooling/config.json", "README.md", "config.json",
        "config_sentence_transformers.json", "model.safetensors", "modules.json",
        "sentence_bert_config.json", "sentencepiece.bpe.model", "special_tokens_map.json",
        "tokenizer.json", "tokenizer_config.json",
    ]


def test_without_safetensors_the_pytorch_weights_of_each_module_are_taken(tmp_path, monkeypatch):
    # An older checkpoint: PyTorch and TensorFlow weights only, and a Dense module of its own.
    names = ["config.json", "pytorch_model.bin", "tf_model.h5", "vocab.txt",
             "1_Pooling/config.json", "2_Dense/config.json", "2_Dense/pytorch_model.bin",
             "onnx/model.onnx"]
    files = {name: b"weights" for name in names}
    files["modules.json"] = json.dumps([{"path": ""}, {"path": "1_Pooling"},
                                        {"path": "2_Dense"}]).encode()
    monkeypatch.setitem(sys.modules, "huggingface_hub", Hub(files))

    model = fetch_model(tmp_path, "fictional/older-encoder", COMMIT)

    assert fetched(model.path) == [
        "1_Pooling/config.json", "2_Dense/config.json", "2_Dense/pytorch_model.bin",
        "config.json", "modules.json", "pytorch_model.bin", "vocab.txt",
    ]


def test_a_repository_without_weights_the_encoder_reads_is_refused(tmp_path, monkeypatch):
    files = {"config.json": b"{}", "tf_model.h5": b"weights"}
    monkeypatch.setitem(sys.modules, "huggingface_hub", Hub(files))
    with pytest.raises(RuntimeError, match="no weights the local encoder reads"):
        fetch_model(tmp_path, "fictional/tensorflow-only", COMMIT)
