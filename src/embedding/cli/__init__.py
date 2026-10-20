"""`embedding index build|update|query` and `embedding model fetch`.

The index commands read and write files only. They load the model from a cache folder
fetched at install time, with Hugging Face's offline switches set, so they open no
network socket. Results are JSON, written to `--output` or standard output.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from ..document_index import DEFAULT_SEARCH_BOUNDS
from ..local_encoder import DEFAULT_MODEL_ID

OFFLINE_ENVIRONMENT = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_HUB_DISABLE_TELEMETRY": "1"}


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    command: Callable[[argparse.Namespace], dict[str, Any]] = arguments.command
    if arguments.group == "index":
        os.environ.update(OFFLINE_ENVIRONMENT)
    try:
        result = command(arguments)
    except (ValueError, RuntimeError, OSError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1
    output = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if arguments.output is not None:
        Path(arguments.output).parent.mkdir(parents=True, exist_ok=True)
        Path(arguments.output).write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    return 0


def _parser() -> argparse.ArgumentParser:
    from . import commands

    parser = argparse.ArgumentParser(prog="embedding", description=__doc__.split("\n\n")[0])
    groups = parser.add_subparsers(dest="group", required=True)
    index = groups.add_parser("index", help="build, update or query a document index")
    index_commands = index.add_subparsers(dest="action", required=True)

    for name, function, help_text in (
        ("build", commands.index_build, "write a new index of the given documents"),
        ("update", commands.index_update, "embed new and changed documents only"),
        ("migrate", commands.index_migrate,
         "write a new index from a v1 store, reusing verified vectors"),
    ):
        command = index_commands.add_parser(name, help=help_text)
        command.set_defaults(command=function)
        _common(command)
        _model(command)
        command.add_argument("--documents", type=Path, required=True,
                             help="JSON Lines file of documents")
        command.add_argument("--expand-abbreviations", action="store_true",
                             help="expand abbreviations with the packaged table first")
        command.add_argument("--preprocessing-version", default="exact-whole-document-v1",
                             help="the caller's name for its preprocessing")
        command.add_argument("--batch-size", type=int, default=32)
        command.add_argument("--backend", choices=("json", "faiss"), default="json",
                             help="json: the standard-library index, for small sets; "
                                  "faiss: corpus-sized sets (needs embedding[faiss])")
        command.add_argument("--faiss-factory", default="Flat",
                             help="FAISS index factory string; Flat searches exactly")
        command.add_argument("--faiss-metric", choices=("inner_product", "l2"),
                             default="inner_product")
        _device(command)
        if name == "update":
            command.add_argument("--remove-file", type=Path,
                                 help="document keys to drop, one per line")
        if name == "migrate":
            _migration(command)

    query = index_commands.add_parser("query", help="rank indexed documents")
    query.set_defaults(command=commands.index_query)
    _common(query)
    subject = query.add_mutually_exclusive_group(required=True)
    subject.add_argument("--text", help="free text, embedded with the index's model")
    subject.add_argument("--text-file", type=Path, help="file holding the free text")
    subject.add_argument("--vector-file", type=Path, help="JSON array of numbers")
    subject.add_argument("--document", help="the key of an indexed document")
    query.add_argument("--document-sha256", help="expected text SHA-256 of --document")
    query.add_argument("--model-cache", type=Path, help="cache folder (text queries)")
    _device(query)
    query.add_argument("--eligible", type=Path,
                       help="JSON Lines of document_key with text_sha256 or text; "
                            "default: every indexed document")
    query.add_argument("--exclude", action="append", default=[], help="a key to skip")
    query.add_argument("--limit", type=int, default=10)
    query.add_argument("--max-results", type=int, default=DEFAULT_SEARCH_BOUNDS.max_results)
    query.add_argument("--max-candidates", type=int,
                       default=DEFAULT_SEARCH_BOUNDS.max_candidates)

    model = groups.add_parser("model", help="provision the model at install time")
    model_commands = model.add_subparsers(dest="action", required=True)
    fetch = model_commands.add_parser("fetch", help="download a model into a cache folder "
                                                    "(uses the network)")
    fetch.set_defaults(command=commands.model_fetch, output=None)
    _model(fetch)
    return parser


def _migration(command: argparse.ArgumentParser) -> None:
    from ..indexing.migration import DEFAULT_MINIMUM_COSINE, DEFAULT_VERIFY_SAMPLE

    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--v1-faiss-store", type=Path,
                        help="a v1 FAISS store (IndexIDMap), such as "
                             "paraphrase-multilingual-mpnet_resolved")
    source.add_argument("--schema-one-index", type=Path, help="a schema-1 index file")
    command.add_argument("--legacy-ids", type=Path,
                         help="JSON Lines of document_key and faiss_id (v1 FAISS stores)")
    command.add_argument("--verify-sample", type=int, default=DEFAULT_VERIFY_SAMPLE)
    command.add_argument("--minimum-cosine", type=float, default=DEFAULT_MINIMUM_COSINE)


def _device(command: argparse.ArgumentParser) -> None:
    command.add_argument("--query-instruction",
                         help="query-only prefix, frozen in build provenance and inferred on text queries")
    command.add_argument("--chunk-tokens", type=int,
                         help="cover all tokens using normalized chunk means; queries infer this from the manifest")
    command.add_argument("--device", default="cpu",
                         help="where the model runs: cpu, cuda, cuda:<n> or auto (a GPU "
                              "if one is there); vectors may differ in the last digits")


def _common(command: argparse.ArgumentParser) -> None:
    command.add_argument("--index", type=Path, required=True,
                         help="the index file (.json, or .faiss with --backend faiss)")
    command.add_argument("--output", type=Path, help="write the JSON result here")


def _model(command: argparse.ArgumentParser) -> None:
    command.add_argument("--model-cache", type=Path, required=True,
                         help="Hugging Face cache folder the model was fetched into")
    command.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    command.add_argument("--model-revision", default="main",
                         help="commit or ref; record the commit the result reports")
