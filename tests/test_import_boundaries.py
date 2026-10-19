"""Importing the package, its expansion and its index modules loads no heavy dependency."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import pytest

LIGHT_MODULES = (
    "embedding",
    "embedding.abbreviations",
    "embedding.resolve_abbreviations",
    "embedding.text_selection",
    "embedding.document_index",
    "embedding.index_builder",
    "embedding.index_provenance",
    "embedding.local_encoder",
    "embedding.indexing.query",
    "embedding.indexing.incremental",
    "embedding.indexing.manifest",
    "embedding.indexing.migration",
    "embedding.cli",
    "embedding.cli.commands",
)
HEAVY_MODULES = (
    "MongoDBAPI", "pandas", "faiss", "torch", "transformers",
    "sentence_transformers", "sklearn", "numpy",
)


def test_light_modules_import_no_heavy_dependency():
    script = (
        "import importlib, json, sys\n"
        f"for name in {LIGHT_MODULES!r}: importlib.import_module(name)\n"
        f"print(json.dumps(sorted(m for m in {HEAVY_MODULES!r} if m in sys.modules)))\n"
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True,
                               text=True, check=True)
    assert json.loads(completed.stdout) == []


def test_mongo_loader_names_the_missing_extra(monkeypatch):
    from embedding import resolve_abbreviations

    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}", name="MongoDBAPI")

    monkeypatch.setattr(resolve_abbreviations, "import_module", missing)
    with pytest.raises(RuntimeError, match=r"embedding\[mongo\]"):
        asyncio.run(resolve_abbreviations.resolve_regest_abbreviations_mongodb("00000000"))
