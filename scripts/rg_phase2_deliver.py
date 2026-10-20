# Evaluation tooling only; excluded from the installed embedding package.
"""Build the chosen setup with the real package CLI, and verify stored provenance."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rg_phase2_data import dump
from rg_phase2_encoder import MODELS, setup


def build(root, key):
    setup(root)
    folder = root / "phase2"
    dest = root / "deliverable"
    dest.mkdir(exist_ok=True)
    rows = json.loads((folder / "data/rows.json").read_text(encoding="utf-8"))
    provenance = json.loads(
        (folder / "data/provenance.json").read_text(encoding="utf-8")
    )
    run = json.loads((folder / f"runs/{key}/run.json").read_text(encoding="utf-8"))
    commit = provenance["source_commit"]
    documents = dest / "documents.jsonl"
    with documents.open("w", encoding="utf-8", newline="\n") as file:
        for r in rows:
            file.write(
                json.dumps(
                    {
                        "document_key": r["id"],
                        "document_id": r["id"],
                        "project_id": "public-rg-evaluation",
                        "corpus_id": "rg-xml-335bd2dc",
                        "revision": commit,
                        "text": r["raw"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    table_sha = provenance["abbreviation_table"]["sha256"]
    prep = f"rg-xml-1.1.0:{commit}:raw:expansion-disabled:unused-table-{table_sha}"
    command = [
        sys.executable,
        "-m",
        "embedding.cli",
        "index",
        "build",
        "--backend",
        "faiss",
        "--device",
        "auto",
        "--index",
        str(dest / "rg.faiss"),
        "--documents",
        str(documents),
        "--model-cache",
        str(root / "hf/hub"),
        "--model-id",
        run["model"],
        "--model-revision",
        run["revision"],
        "--chunk-tokens",
        str(run["cap"]),
        "--batch-size",
        str(MODELS[key][2]),
        "--preprocessing-version",
        prep,
        "--output",
        str(dest / "build-result.json"),
    ]
    start = time.perf_counter()
    if run["query_instruction"]:
        command += ["--query-instruction", run["query_instruction"]]
    with (dest / "build.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, stdout=log, stderr=log, check=False)
    assert result.returncode == 0, "inspect deliverable/build.log"
    build_seconds = time.perf_counter() - start
    manifest = json.loads((dest / "rg.manifest.json").read_text(encoding="utf-8"))
    assert manifest["package"]["version"] == "0.5.0"
    assert manifest["documents"] == {r["id"]: r["sha256"] for r in rows}
    from embedding.indexing.faiss_backend import FaissDocumentIndex

    index = FaissDocumentIndex.load(dest / "rg.faiss", manifest["index_revision"])
    assert len(index.document_text_hashes) == 72696
    # Independently compare actual CLI fp32 vectors against experiment fp16 vectors.
    reference = np.load(folder / f"runs/{key}/raw-vectors.npy", mmap_mode="r")
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    cosines = []
    for row_number, vid in enumerate(index.ids):
        r = index.references[vid].document
        assert r.revision == commit
        vector = np.asarray(index.row_vector(row_number))
        cosines.append(float(vector @ reference[by_id[r.document_key]]))
    assert min(cosines) > 0.99, min(cosines)
    lexical = folder / "runs/lexical"
    for name in ["raw-matrix.npz", "raw-vectorizer.joblib"]:
        shutil.copy2(lexical / name, dest / name)
    dump(dest / "lexical-document-order.json", [r["id"] for r in rows])
    shutil.copy2(
        folder / "conversion/manifest.json", dest / "corpus-conversion.manifest.json"
    )
    dump(
        dest / "provenance.json",
        {
            **provenance,
            "corpus_conversion_manifest_sha256": provenance["manifest_sha256"],
            "evaluation_model_key": key,
            "model": run["model"],
            "revision": run["revision"],
            "package_base_commit": "7144980",
            "package_source_commit": manifest["package"]["source_commit"],
            "package_local_extension": "--chunk-tokens; normalized nonoverlapping token-chunk means; queries infer cap from manifest",
            "encoder_settings": {
                "chunk_tokens": run["cap"],
                "pooling": run["pooling"],
                "query_instruction": run["query_instruction"],
                "expansion_applied": False,
            },
            "documents_input_sha256": hashlib.sha256(
                documents.read_bytes()
            ).hexdigest(),
            "command": command,
            "build_wall_seconds": build_seconds,
            "vector_cosine_min": min(cosines),
            "vector_cosine_median": float(np.median(cosines)),
            "hybrid": {"method": "RRF", "k": 60, "depth": 100, "weights": [1, 1]},
            "index_manifest_sha256": hashlib.sha256(
                (dest / "rg.manifest.json").read_bytes()
            ).hexdigest(),
        },
    )
    print(
        f"verified {len(cosines)} document digests and vectors; build {build_seconds:.1f}s; min cosine {min(cosines):.6f}",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", required=True, choices=MODELS)
    args = p.parse_args()
    build(args.root.resolve(), args.model)
