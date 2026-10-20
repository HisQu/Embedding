# Evaluation tooling only; excluded from the installed embedding package.
"""Bounded RG retrieval pilot. No learned judge; all proxies remain explicitly weak."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

MODELS = {
    "production": (
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "",
        128,
        32,
    ),
    "bge-m3": ("BAAI/bge-m3", "", 1024, 8),
    "e5-instruct": (
        "intfloat/multilingual-e5-large-instruct",
        "Instruct: Retrieve similar medieval Latin register entries for annotation examples.\nQuery: ",
        512,
        16,
    ),
    "qwen-0.6b": (
        "Qwen/Qwen3-Embedding-0.6B",
        "Instruct: Retrieve similar medieval Latin register entries for annotation examples.\nQuery: ",
        1024,
        8,
    ),
}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def interval(values):
    import numpy as np

    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0, "mean": None, "ci95": None}
    rng = np.random.default_rng(20261020)
    means = np.array(
        [rng.choice(values, len(values), replace=True).mean() for _ in range(1000)]
    )
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def ranking(vectors, queries=None, self_exclude=True):
    import faiss
    import numpy as np

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.asarray(vectors, dtype="float32"))
    scores, indices = index.search(
        np.asarray(vectors if queries is None else queries, dtype="float32"), 11
    )
    if self_exclude:
        clean = [
            [(float(s), int(j)) for s, j in zip(ss, ii) if j != i][:10]
            for i, (ss, ii) in enumerate(zip(scores, indices))
        ]
        return np.array([[s for s, j in r] for r in clean]), np.array(
            [[j for s, j in r] for r in clean]
        )
    return scores[:, :10], indices[:, :10]


def diagnostics(rows, vectors, query_vectors=None):
    import numpy as np

    scores, neighbours = ranking(vectors, query_vectors)
    result = {}
    for label in ["name_anchor", "diocese_anchor", "church_anchor"]:
        anchors = [
            set(
                r["labels"][label]
                if isinstance(r["labels"][label], list)
                else [r["labels"][label]]
            )
            - {""}
            for r in rows
        ]
        inverted = {}
        for i, values in enumerate(anchors):
            for value in values:
                inverted.setdefault(value, set()).add(i)
        hits, recalls, rr, cross_hits = [], [], [], []
        for i, values in enumerate(anchors):
            positives = (
                set().union(*(inverted[v] for v in values)) - {i} if values else set()
            )
            if not positives:
                continue
            found = set(neighbours[i, :5]) & positives
            hits.append(bool(found))
            recalls.append(len(found) / len(positives))
            rr.append(
                next(
                    (
                        1 / (rank + 1)
                        for rank, j in enumerate(neighbours[i, :10])
                        if j in positives
                    ),
                    0,
                )
            )
            cross = {j for j in positives if rows[j]["volume"] != rows[i]["volume"]}
            if cross:
                cross_hits.append(bool(set(neighbours[i, :5]) & cross))
        result[label] = {
            "hit5": interval(hits),
            "recall5": interval(recalls),
            "mrr10": interval(rr),
            "crossvolume_hit5": interval(cross_hits),
        }
    rng = np.random.default_rng(20261020)
    random_js = (np.arange(len(rows)) + rng.integers(1, len(rows), len(rows))) % len(
        rows
    )
    queries = vectors if query_vectors is None else query_vectors
    random_scores = np.einsum("ij,ij->i", queries, vectors[random_js])
    counts = np.bincount(neighbours[:, :5].ravel(), minlength=len(rows))
    result["diagnostics"] = {
        "top1_quantiles": np.quantile(scores[:, 0], [0, 0.1, 0.5, 0.9, 1]).tolist(),
        "random_quantiles": np.quantile(random_scores, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        "top1_minus_random": interval(scores[:, 0] - random_scores),
        "top1_minus_top2": interval(scores[:, 0] - scores[:, 1]),
        "max_top5_occurrences": int(counts.max()),
        "top1_percent_hub_share": float(
            np.sort(counts)[-max(1, len(rows) // 100) :].sum() / counts.sum()
        ),
        "hub_examples": [
            {"id": rows[i]["id"], "count": int(counts[i]), "header": rows[i]["header"]}
            for i in np.argsort(counts)[-5:][::-1]
        ],
        "neighbour_same_volume_fraction": float(
            np.mean(
                [
                    [rows[i]["volume"] == rows[j]["volume"] for j in js[:5]]
                    for i, js in enumerate(neighbours)
                ]
            )
        ),
    }
    return result, scores, neighbours


def encode_run(args):
    os.environ["HF_HOME"] = str(args.output / "hf")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(8)
    torch.manual_seed(20261020)
    assert torch.cuda.is_available(), (
        "GPU required; do not silently run the corpus on CPU"
    )
    torch.cuda.set_per_process_memory_fraction(0.78)
    rows = json.loads((args.output / "data/sample.json").read_text(encoding="utf-8"))
    name, prefix, cap, batch = MODELS[args.model]
    api = HfApi(token=False)
    info = api.model_info(name)
    revision = args.revision or info.sha
    repo_files = [f.rfilename for f in info.siblings]
    patterns = ["*.json", "*.txt", "*.model", "*.tiktoken", "README.md", "*LICENSE*"]
    patterns += (
        ["*.safetensors"]
        if any(f.endswith(".safetensors") for f in repo_files)
        else ["pytorch_model.bin"]
    )
    start = time.perf_counter()
    path = snapshot_download(
        name,
        revision=revision,
        token=False,
        allow_patterns=patterns,
        ignore_patterns=["onnx/*", "openvino/*", "*.onnx"],
    )
    download_s = time.perf_counter() - start
    model = SentenceTransformer(
        path,
        device="cuda",
        trust_remote_code=False,
        model_kwargs={"dtype": torch.float16},
    )
    native_max = model.max_seq_length
    model.max_seq_length = min(native_max, cap)
    if args.model.startswith("qwen"):
        model.tokenizer.padding_side = "left"
    lengths = {}
    for field in ["raw", "expanded", "expanded_header"]:
        lens = [
            len(t)
            for t in model.tokenizer([r[field] for r in rows], truncation=False)[
                "input_ids"
            ]
        ]
        lengths[field] = {
            "quantiles": np.quantile(lens, [0.5, 0.9, 0.95, 0.99, 1]).tolist(),
            "over_native": sum(l > native_max for l in lens),
            "over_cap": sum(l > model.max_seq_length for l in lens),
        }
    run_dir = args.output / "runs" / args.model
    run_dir.mkdir(parents=True, exist_ok=True)
    gpu_start = time.perf_counter()

    def encode(texts, prompt=""):
        vectors = model.encode(
            texts,
            batch_size=batch,
            normalize_embeddings=True,
            prompt=prompt,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        vectors = vectors.astype("float32")
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    torch.cuda.reset_peak_memory_stats()
    vectors = encode([r["expanded"] for r in rows])
    queries = encode([r["expanded"] for r in rows], prefix) if prefix else vectors
    np.save(run_dir / "vectors.npy", vectors)
    np.save(run_dir / "queries.npy", queries)
    metrics, scores, neighbours = diagnostics(rows, vectors, queries)
    np.savez(run_dir / "neighbours.npz", scores=scores, indices=neighbours)
    # Paired robustness on a fixed 200-query spread, always against the same index.
    selected = np.arange(0, len(rows), 25)
    robustness = {}
    for field in ["raw", "expanded_header", "last_subentry"]:
        probe_texts = [
            (
                rows[i]["expanded_subs"][-1]
                if rows[i]["expanded_subs"]
                else rows[i]["expanded_header"]
            )
            if field == "last_subentry"
            else rows[i][field]
            for i in selected
        ]
        q = encode(probe_texts, prefix)
        _, hits = ranking(vectors, q, self_exclude=False)
        overlaps, parent = [], []
        for i, js in zip(selected, hits):
            clean = [j for j in js if j != i][:5]
            overlaps.append(len(set(clean) & set(neighbours[i, :5])) / 5)
            parent.append(int(i in js[:5]))
        robustness[field] = {
            "top5_overlap": interval(overlaps),
            "self_reidentification5": interval(parent),
        }
    metrics["robustness"] = robustness
    german = [
        "Bitte um eine kirchliche Pfründe in der Diözese Mainz",
        "Dispens wegen unehelicher Geburt",
        "Ein Kloster des Benediktinerordens",
        "Streit um eine Pfarrkirche",
        "Erlaubnis zur Eheschließung trotz Verwandtschaft",
    ]
    gs, gi = ranking(vectors, encode(german, prefix), self_exclude=False)
    metrics["german_probes"] = [
        {
            "query": q,
            "hits": [
                {
                    "id": rows[j]["id"],
                    "score": float(s),
                    "text": rows[j]["expanded"][:600],
                }
                for s, j in zip(ss[:5], ii[:5])
            ],
        }
        for q, ss, ii in zip(german, gs, gi)
    ]
    if args.model == "production":
        # Exact historical representation, including its unnormalised average.
        texts, slices = [], []
        sub_lengths = []
        for r in rows:
            begin = len(texts)
            units = [r["expanded_header"] + " " + s for s in r["expanded_subs"]] or [
                r["expanded_header"]
            ]
            texts.extend(units)
            slices.append((begin, len(texts)))
        sub_lengths = [
            len(t) for t in model.tokenizer(texts, truncation=False)["input_ids"]
        ]
        units = encode(texts)
        means = np.stack([units[a:b].mean(axis=0) for a, b in slices])
        np.save(run_dir / "legacy-means.npy", means)
        valid = np.array([bool(r["subs"]) for r in rows])
        historical_rows = [r for r in rows if r["subs"]]
        historical_means = means[valid]
        legacy, _, legacy_nn = diagnostics(historical_rows, historical_means)
        normalized = historical_means / np.linalg.norm(
            historical_means, axis=1, keepdims=True
        )
        corrected, _, corrected_nn = diagnostics(historical_rows, normalized)
        historical_lengths = [
            l for (a, b), r in zip(slices, rows) if r["subs"] for l in sub_lengths[a:b]
        ]
        legacy["valid_records"] = len(historical_rows)
        legacy["mean_norm_quantiles"] = np.quantile(
            np.linalg.norm(historical_means, axis=1), [0, 0.1, 0.5, 0.9, 1]
        ).tolist()
        legacy["subentry_units"] = len(historical_lengths)
        legacy["units_over_native"] = sum(l > native_max for l in historical_lengths)
        legacy["subentry_token_quantiles"] = np.quantile(
            historical_lengths, [0.5, 0.9, 0.95, 0.99, 1]
        ).tolist()
        legacy["normalizing_changes_top1_fraction"] = float(
            np.mean(legacy_nn[:, 0] != corrected_nn[:, 0])
        )
        metrics["legacy_aggregation"] = legacy
        metrics["normalized_legacy_aggregation"] = corrected
        # Expansion ablation: both corpus and query raw, not just a mismatched query.
        raw_vectors = encode([r["raw"] for r in rows])
        metrics["raw_index"], _, _ = diagnostics(rows, raw_vectors)
        np.save(run_dir / "raw-vectors.npy", raw_vectors)
    gpu_s = time.perf_counter() - gpu_start
    peak = torch.cuda.max_memory_allocated() / 2**30
    model.to("cpu")
    torch.cuda.empty_cache()
    cpu_queries = [
        rows[i]["expanded"] for i in np.linspace(0, len(rows) - 1, 20, dtype=int)
    ]
    # Warm, single-query fp32 latency; eight threads, local CPU, not server claims.
    model.float()
    model.encode(cpu_queries[:1], prompt=prefix, show_progress_bar=False)
    latencies = []
    for text in cpu_queries:
        started = time.perf_counter()
        model.encode([text], prompt=prefix, show_progress_bar=False)
        latencies.append(time.perf_counter() - started)
    metrics["run"] = {
        "model": name,
        "revision": revision,
        "native_max": native_max,
        "effective_max": model.max_seq_length,
        "batch": batch,
        "dimension": int(vectors.shape[1]),
        "download_seconds": download_s,
        "gpu_seconds": gpu_s,
        "peak_allocated_gib": peak,
        "lengths": lengths,
        "cpu_warm_single_seconds": latencies,
        "cpu_median_seconds": float(np.median(latencies)),
        "cpu_p95_seconds": float(np.quantile(latencies, 0.95)),
        "cpu_threads": 8,
        "prefix": prefix,
        "precision": "GPU fp16; CPU fp32",
        "platform": platform.platform(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in [
                "torch",
                "sentence-transformers",
                "transformers",
                "faiss-cpu",
                "numpy",
            ]
        },
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    }
    dump(run_dir / "metrics.json", metrics)
    print(json.dumps(metrics["run"], ensure_ascii=False), flush=True)
    model = None
    gc.collect()
    torch.cuda.empty_cache()


def lexical(output):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    rows = json.loads((output / "data/sample.json").read_text(encoding="utf-8"))
    matrix = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=100000
    ).fit_transform([r["expanded"] for r in rows])
    # Same exact inner-product ranking; a strong cheap string baseline, not an embedding judge.
    scores = (matrix @ matrix.T).toarray()
    np.fill_diagonal(scores, -1)
    neighbours = np.argsort(-scores, axis=1)[:, :10]
    # Reuse diagnostic logic through an SVD-free adapter by recording proxy metrics directly.
    result = {}
    for label in ["name_anchor", "diocese_anchor", "church_anchor"]:
        anchors = [
            set(
                r["labels"][label]
                if isinstance(r["labels"][label], list)
                else [r["labels"][label]]
            )
            - {""}
            for r in rows
        ]
        hits = []
        for i, a in enumerate(anchors):
            positives = {j for j, b in enumerate(anchors) if i != j and a & b}
            if positives:
                hits.append(bool(set(neighbours[i, :5]) & positives))
        result[label] = {"hit5": interval(hits)}
    folder = output / "runs/char-tfidf"
    folder.mkdir(parents=True, exist_ok=True)
    dump(folder / "metrics.json", result)
    np.savez(
        folder / "neighbours.npz",
        scores=np.take_along_axis(scores, neighbours, axis=1),
        indices=neighbours,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=[*MODELS, "char-tfidf"], required=True)
    parser.add_argument(
        "--revision",
        help="Pinned Hub commit; defaults to current SHA, recorded in metrics",
    )
    args = parser.parse_args()
    args.output = args.output.resolve()
    lexical(args.output) if args.model == "char-tfidf" else encode_run(args)
