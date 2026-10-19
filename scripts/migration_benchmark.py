"""Time the one-time migration for N fictional documents with a local model on the CPU.

Usage (needs embedding[encode] and faiss-cpu; the model must already be cached):

    python scripts/migration_benchmark.py MODEL_DIRECTORY [--documents 1000]

It writes a v1-style FAISS store (vectors from SentenceTransformer.encode, as
lemma_embedding did), then migrates it twice into a new index in a temporary folder:
once reusing the verified stored vectors, once re-embedding every document.
"""

from __future__ import annotations

import argparse
import random
import tempfile
import time
from pathlib import Path

import faiss
import numpy

from embedding.index_builder import IndexDocument
from embedding.index_provenance import DocumentReference, SegmentReference, text_hash
from embedding.indexing.manifest import IndexIdentity
from embedding.indexing.migration import FaissStoreVectors, migrate_index
from embedding.local_encoder import LocalSentenceTransformer

WORDS = ("Fictivus Nemo Petrus Johannes clericus canonicus ecclesie provisio beneficium "
         "parrochialis vacat per obitum de litteris apostolicis sub data dioc fictiv "
         "monasterium ordinis sancti prepositura capellania supplicat confirmatio").split()


def fictional_documents(count: int) -> list[IndexDocument]:
    generator = random.Random(7)
    documents = []
    for number in range(count):
        text = " ".join(generator.choice(WORDS) for _ in range(generator.randint(60, 200)))
        text = f"{text} {1400 + number % 80}."
        documents.append(IndexDocument(
            DocumentReference(f"doc-{number}", "fictional", "letters", f"doc-{number}", "v1",
                              text_hash(text)),
            text, (SegmentReference("document", 0, len(text), text_hash(text)),)))
    return documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_directory", type=Path)
    parser.add_argument("--documents", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    arguments = parser.parse_args()
    encoder = LocalSentenceTransformer(arguments.model_directory,
                                       batch_size=arguments.batch_size)
    documents = fictional_documents(arguments.documents)
    identity = IndexIdentity("sentence-transformers/all-mpnet-base-v2",
                             arguments.model_directory.name, 768, "exact-whole-document-v1")
    with tempfile.TemporaryDirectory() as folder:
        store = Path(folder) / "all-mpnet-base-v2_unresolved"
        started = time.perf_counter()
        vectors = numpy.array(encoder.encode([document.text for document in documents]),
                              dtype="float32")
        index = faiss.IndexIDMap(faiss.IndexFlatIP(vectors.shape[1]))
        index.add_with_ids(vectors, numpy.arange(len(documents), dtype="int64"))
        faiss.write_index(index, str(store))
        print(f"v1-style FAISS store of {len(documents)}: {time.perf_counter() - started:.1f}s")
        source = FaissStoreVectors(store, legacy_ids={
            document.document.document_key: number for number, document in enumerate(documents)})
        reuse = migrate_index(Path(folder) / "reused.json", documents, source=source,
                              embedder=encoder, identity=identity,
                              batch_size=arguments.batch_size)
        print(f"migration reusing stored vectors: {reuse.seconds:.1f}s "
              f"(verified {reuse.verified}, minimum cosine {reuse.minimum_cosine:.6f})")
        rebuild = migrate_index(Path(folder) / "rebuilt.json", documents, source=source,
                                embedder=encoder, identity=identity,
                                batch_size=arguments.batch_size, minimum_cosine=2.0)
        print(f"migration re-embedding on the CPU: {rebuild.seconds:.1f}s "
              f"(encoded {len(rebuild.write.encoded)})")


if __name__ == "__main__":
    main()
