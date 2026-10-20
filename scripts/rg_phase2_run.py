# Evaluation tooling only; excluded from the installed embedding package.
"""Serial full-corpus raw/expanded encodings and independently saved controls."""

import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from rg_phase2_data import dump
from rg_phase2_encoder import MODELS, ChunkEncoder, instruction, provision, setup

GERMAN = [
    "Bitte um eine kirchliche PfrÃ¼nde in der DiÃ¶zese Mainz",
    "Dispens wegen unehelicher Geburt",
    "Ein Kloster des Benediktinerordens",
    "Streit um eine Pfarrkirche",
    "Erlaubnis zur EheschlieÃŸung trotz Verwandtschaft",
]


def search(vectors, queries, exclude):
    idx = faiss.IndexFlatIP(vectors.shape[1])
    idx.add(vectors)
    ss, ii = idx.search(queries, 101)
    pairs = [
        [(s, j) for s, j in zip(srow, irow) if j != e][:100]
        for srow, irow, e in zip(ss, ii, exclude)
    ]
    return np.array([[s for s, j in r] for r in pairs]), np.array(
        [[j for s, j in r] for r in pairs]
    )


def run(root, key):
    setup(root)
    faiss.omp_set_num_threads(8)
    folder = root / "phase2"
    out = folder / "runs" / key
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((folder / "data/rows.json").read_text(encoding="utf-8"))
    selected = json.loads(
        (folder / "data/query-indices.json").read_text(encoding="utf-8")
    )
    expert = json.loads((folder / "data/expert.json").read_text(encoding="utf-8"))
    path, revision, license_id = provision(root, key)
    encoder = ChunkEncoder(path, *MODELS[key][1:])
    torch.cuda.reset_peak_memory_stats()
    metadata = {
        "model": MODELS[key][0],
        "revision": revision,
        "license": license_id,
        "pooling": "nonoverlapping token chunks; unit chunk vectors; equal-weight mean; unit document vector",
        "query_instruction": instruction(key),
        "cap": encoder.cap,
        "truncation": {},
    }
    for variant in ["raw", "expanded"]:
        vf = out / f"{variant}-vectors.npy"
        if vf.exists():
            vectors = np.load(vf)
        else:
            vectors = encoder.encode([r[variant] for r in rows])
            metadata["truncation"][variant] = encoder.stats
            np.save(vf, vectors)
        q = (
            encoder.encode([rows[i][variant] for i in selected], instruction(key))
            if instruction(key)
            else vectors[selected]
        )
        np.save(out / f"{variant}-queries.npy", q)
        scores, indices = search(vectors, q, selected)
        np.savez(out / f"{variant}-ranks.npz", scores=scores, indices=indices)
        gs, gi = search(vectors, encoder.encode(GERMAN, instruction(key)), [-1] * 5)
        np.savez(out / f"{variant}-german.npz", scores=gs, indices=gi)
        print(f"{key}/{variant}: full index and queries complete", flush=True)
    labels = expert["candidate_labels"]
    label_vectors = encoder.encode([label.replace("_", " ") for label in labels])
    expert_result = {}
    for variant in ["raw", "expanded"]:
        q = encoder.encode(
            [p[variant] for p in expert["pairs"]], instruction(key, expert=True)
        )
        scores = q @ label_vectors.T
        indices = np.argsort(-scores, axis=1)
        per = []
        for pair, order in zip(expert["pairs"], indices):
            ranked = [labels[j] for j in order]
            ranks = [ranked.index(label) + 1 for label in pair["positives"]]
            per.append(
                {
                    "id": pair["entry_id"],
                    "recall10": sum(r <= 10 for r in ranks) / len(ranks),
                    "rr": 1 / min(ranks),
                    "positive_ranks": dict(zip(pair["positives"], ranks)),
                    "top10": ranked[:10],
                }
            )
        expert_result[variant] = {
            "recall10": float(np.mean([p["recall10"] for p in per])),
            "mrr": float(np.mean([p["rr"] for p in per])),
            "per_entry": per,
        }
        np.savez(out / f"{variant}-expert.npz", scores=scores, indices=indices)
    dump(out / "expert.json", expert_result)
    metadata["gpu_encode_seconds"] = encoder.seconds
    metadata["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    dump(out / "run.json", metadata)
    # CPU fp32 and identical pooling/instructions; includes tokenization, excludes load/search.
    encoder.model.to("cpu").float()
    encoder.batch = 1
    torch.cuda.empty_cache()
    texts = [
        rows[selected[i]]["raw"]
        for i in np.linspace(0, len(selected) - 1, 20, dtype=int)
    ]
    encoder.encode(texts[:1], instruction(key))
    latencies = []
    for text in texts:
        start = time.perf_counter()
        encoder.encode([text], instruction(key))
        latencies.append(time.perf_counter() - start)
    metadata["cpu"] = {
        "threads": 8,
        "dtype": "fp32",
        "warm_seconds": latencies,
        "median": float(np.median(latencies)),
        "p95": float(np.quantile(latencies, 0.95)),
    }
    dump(out / "run.json", metadata)
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--model", required=True, choices=MODELS)
    args = p.parse_args()
    run(args.root.resolve(), args.model)
