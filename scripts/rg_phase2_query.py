# Evaluation tooling only; excluded from the installed embedding package.
"""Query the delivered dense/lexical index; public RG queries only."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from rg_phase2_encoder import ChunkEncoder, instruction
from scipy.sparse import load_npz

from embedding.indexing.faiss_backend import FaissDocumentIndex
from embedding.indexing.manifest import read_manifest
from embedding.local_encoder import resolve_cached_model


def query(root, text, limit):
    import torch

    torch.set_num_threads(8)
    dest = root / "deliverable"
    provenance = json.loads((dest / "provenance.json").read_text(encoding="utf-8"))
    manifest = read_manifest(dest / "rg.faiss")
    model = resolve_cached_model(
        root / "hf/hub", manifest.identity.model_id, manifest.identity.model_version
    )
    cap = int(manifest.identity.preprocessing_version.split("+token-chunk-mean-v1:")[1])
    encoder = ChunkEncoder(model.path, cap, 1, device="cpu")
    key = provenance["evaluation_model_key"]
    vector = encoder.encode([text], instruction(key))[0]
    index = FaissDocumentIndex.load(dest / "rg.faiss", manifest.index_revision)
    dense = index.similar_to_vector(vector.tolist(), None, 100).hits
    vectorizer = joblib.load(dest / "raw-vectorizer.joblib")
    matrix = load_npz(dest / "raw-matrix.npz")
    ids = json.loads((dest / "lexical-document-order.json").read_text(encoding="utf-8"))
    scores = (vectorizer.transform([text]) @ matrix.T).toarray()[0]
    lexical = np.argsort(-scores, kind="stable")[:100]
    fused = {}
    for order in [[h.document_id for h in dense], [ids[j] for j in lexical]]:
        for rank, key in enumerate(order, 1):
            fused[key] = fused.get(key, 0.0) + 1 / (60 + rank)
    ranking = sorted(fused, key=lambda key: (-fused[key], key))[:limit]
    print(
        json.dumps(
            {
                "query": text,
                "index_revision": manifest.index_revision,
                "dense_top5": [h.document_id for h in dense[:5]],
                "lexical_top5": [ids[j] for j in lexical[:5]],
                "hybrid": [{"id": key, "rrf_score": fused[key]} for key in ranking],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--limit", type=int, default=5)
    args = p.parse_args()
    query(args.root.resolve(), args.text, args.limit)
