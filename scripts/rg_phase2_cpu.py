# Evaluation tooling only; excluded from the installed embedding package.
"""Final serial CPU timings, after preprocessing and GPU jobs have finished."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
from rg_phase2_data import dump
from rg_phase2_encoder import ChunkEncoder, instruction, setup


def run(root):
    setup(root)
    folder = root / "phase2"
    rows = json.loads((folder / "data/rows.json").read_text(encoding="utf-8"))
    selected = json.loads(
        (folder / "data/query-indices.json").read_text(encoding="utf-8")
    )
    texts = [
        rows[selected[i]]["raw"]
        for i in np.linspace(0, len(selected) - 1, 20, dtype=int)
    ]
    for model_dir in sorted((folder / "runs").iterdir()):
        if not (model_dir / "run.json").exists():
            continue
        record = json.loads((model_dir / "run.json").read_text(encoding="utf-8"))
        path = (
            root
            / "hf/hub"
            / ("models--" + record["model"].replace("/", "--"))
            / "snapshots"
            / record["revision"]
        )
        encoder = ChunkEncoder(path, record["cap"], 1, device="cpu")
        encoder.encode(texts[:1], instruction(model_dir.name))
        latencies = []
        for text in texts:
            started = time.perf_counter()
            encoder.encode([text], instruction(model_dir.name))
            latencies.append(time.perf_counter() - started)
        record["cpu"] = {
            "threads": 8,
            "dtype": "fp32",
            "warm_seconds": latencies,
            "median": float(np.median(latencies)),
            "p95": float(np.quantile(latencies, 0.95)),
            "timed_after_other_experiment_jobs": True,
            "scope": "tokenization + full query encoding, excludes load/search",
        }
        dump(model_dir / "run.json", record)
        print(
            f"{model_dir.name}: median {record['cpu']['median']:.3f}s p95 {record['cpu']['p95']:.3f}s",
            flush=True,
        )
        del encoder
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    run(p.parse_args().root.resolve())
