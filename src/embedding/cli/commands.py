"""The CLI commands. Each returns the JSON-serialisable result the CLI writes."""

from __future__ import annotations

import argparse
from typing import Any

from ..abbreviations import load_packaged_table
from ..document_index import SearchBounds, SearchResult
from ..index_builder import BatchEmbedder, IndexDocument
from ..indexing.backends import (
    IndexBackend,
    JsonBackend,
    SearchableIndex,
    backend_from_description,
)
from ..indexing.incremental import (
    IndexWrite,
    build_document_index,
    update_document_index,
)
from ..indexing.manifest import (
    IndexIdentity,
    IndexManifest,
    manifest_path,
    preprocessing_version_for,
    read_manifest,
)
from ..indexing.migration import FaissStoreVectors, SchemaOneIndexVectors, migrate_index
from ..indexing.query import similar_to_text
from ..local_encoder import (
    CachedModel,
    LocalSentenceTransformer,
    fetch_model,
    resolve_cached_model,
)
from .inputs import (
    Preprocessing,
    read_documents,
    read_eligible,
    read_keys,
    read_legacy_ids,
    read_vector,
)


def load_encoder(model: CachedModel, batch_size: int,
                 device: str = "cpu") -> tuple[BatchEmbedder, int]:
    """The local encoder and its dimension; tests replace this."""
    encoder = LocalSentenceTransformer(model.path, batch_size=batch_size, device=device)
    return encoder, encoder.dimension


def index_build(arguments: argparse.Namespace) -> dict[str, Any]:
    return _write(arguments, update=False)


def index_update(arguments: argparse.Namespace) -> dict[str, Any]:
    return _write(arguments, update=True)


def index_query(arguments: argparse.Namespace) -> dict[str, Any]:
    manifest = read_manifest(arguments.index)
    index = backend_from_description(manifest.backend).load(arguments.index,
                                                             manifest.index_revision)
    preprocessing = _preprocessing_of(manifest)
    bounds = SearchBounds(arguments.max_results, arguments.max_candidates)
    eligible = read_eligible(arguments.eligible, preprocessing) if arguments.eligible else None
    exclude = set(arguments.exclude)
    query: dict[str, Any]
    if arguments.document is not None:
        key = arguments.document
        sha = arguments.document_sha256 or index.document_text_hashes.get(key, "0" * 64)
        candidates = eligible if eligible is not None else index.document_text_hashes
        result = index.similar(key, sha, {k: v for k, v in candidates.items() if k not in exclude},
                               arguments.limit, bounds=bounds)
        query = {"kind": "document", "document_key": key, "text_sha256": sha}
    elif arguments.vector_file is not None:
        result = index.similar_to_vector(read_vector(arguments.vector_file), eligible,
                                         arguments.limit, exclude=exclude, bounds=bounds)
        query = {"kind": "vector"}
    else:
        if arguments.model_cache is None:
            raise ValueError("a text query needs --model-cache to embed the text")
        model = resolve_cached_model(arguments.model_cache, manifest.identity.model_id,
                                     manifest.identity.model_version)
        encoder, _ = load_encoder(model, batch_size=1, device=arguments.device)
        text = arguments.text if arguments.text is not None else \
            arguments.text_file.read_text(encoding="utf-8")
        embedded = preprocessing.text(text)
        result = similar_to_text(index, embedded, embedder=encoder, model_id=model.model_id,
                                 model_version=model.revision, eligible=eligible,
                                 limit=arguments.limit, exclude=exclude, bounds=bounds)
        query = {"kind": "text", "embedded_text": embedded}
    return {"index": _index_summary(manifest), "query": query, **_hits(index, result)}


def index_migrate(arguments: argparse.Namespace) -> dict[str, Any]:
    """Build a new index from a v1 store, reusing its vectors only after verification."""
    documents, encoder, identity = _inputs(arguments)
    source = (
        SchemaOneIndexVectors(arguments.schema_one_index, identity=identity)
        if arguments.schema_one_index is not None
        else FaissStoreVectors(arguments.v1_faiss_store,
                               legacy_ids=read_legacy_ids(arguments.legacy_ids))
    )
    report = migrate_index(arguments.index, documents, source=source, embedder=encoder,
                           identity=identity, batch_size=arguments.batch_size,
                           verify_sample=arguments.verify_sample,
                           minimum_cosine=arguments.minimum_cosine,
                           backend=_backend(arguments))
    return {"index": _index_summary(report.write.manifest),
            "manifest_file": str(manifest_path(arguments.index)),
            "stored_vectors_found": report.stored_vectors_found,
            "verified": report.verified, "minimum_cosine": report.minimum_cosine,
            "stored_vectors_used": report.stored_vectors_used,
            "encoded": len(report.write.encoded), "reused": len(report.write.reused),
            "seconds": round(report.seconds, 3)}


def model_fetch(arguments: argparse.Namespace) -> dict[str, Any]:
    model = fetch_model(arguments.model_cache, arguments.model_id, arguments.model_revision)
    return {"model_id": model.model_id, "model_revision": model.revision,
            "path": str(model.path)}


def _inputs(
    arguments: argparse.Namespace,
) -> tuple[list[IndexDocument], BatchEmbedder, IndexIdentity]:
    """The documents, encoder and index identity a build names."""
    model = resolve_cached_model(arguments.model_cache, arguments.model_id,
                                 arguments.model_revision)
    table = load_packaged_table() if arguments.expand_abbreviations else None
    documents = read_documents(arguments.documents, Preprocessing(table))
    encoder, dimension = load_encoder(model, arguments.batch_size, device=arguments.device)
    identity = IndexIdentity(
        model.model_id, model.revision, dimension,
        preprocessing_version_for(arguments.preprocessing_version,
                                  table.identity if table else None),
        table.identity if table else None)
    return documents, encoder, identity


def _write(arguments: argparse.Namespace, *, update: bool) -> dict[str, Any]:
    documents, encoder, identity = _inputs(arguments)
    written: IndexWrite
    if update:
        remove = read_keys(arguments.remove_file) if arguments.remove_file else []
        written = update_document_index(arguments.index, documents, embedder=encoder,
                                        identity=identity, remove=remove,
                                        batch_size=arguments.batch_size,
                                        backend=_backend(arguments))
    else:
        written = build_document_index(arguments.index, documents, embedder=encoder,
                                       identity=identity, batch_size=arguments.batch_size,
                                       backend=_backend(arguments))
    return {"index": _index_summary(written.manifest),
            "manifest_file": str(manifest_path(arguments.index)),
            "encoded": list(written.encoded), "reused": list(written.reused),
            "kept": len(written.kept), "removed": list(written.removed)}


def _backend(arguments: argparse.Namespace) -> IndexBackend:
    if arguments.backend == "json":
        return JsonBackend()
    return backend_from_description({"kind": "faiss", "factory": arguments.faiss_factory,
                                     "metric": arguments.faiss_metric})


def _preprocessing_of(manifest: IndexManifest) -> Preprocessing:
    recorded = manifest.identity.abbreviation_table
    if recorded is None:
        return Preprocessing(None)
    table = load_packaged_table()
    if table.identity != recorded:
        raise ValueError(f"the index was built with abbreviation table {recorded.to_dict()}, "
                         f"this package ships {table.identity.to_dict()}")
    return Preprocessing(table)


def _index_summary(manifest: IndexManifest) -> dict[str, Any]:
    return {"index_file": manifest.index_file, "index_revision": manifest.index_revision,
            **manifest.identity.to_dict(), "backend": dict(manifest.backend),
            "package": manifest.package.to_dict(),
            "document_count": len(manifest.documents)}


def _hits(index: SearchableIndex, result: SearchResult) -> dict[str, Any]:
    hits = []
    for hit in result.hits:
        document = index.references[index.document_vectors[hit.document_id]].document
        hits.append({"document_key": hit.document_id, "score": hit.score,
                     "document_id": document.document_id, "revision": document.revision,
                     "text_sha256": document.text_sha256})
    return {"hits": hits, "reason": result.reason}
