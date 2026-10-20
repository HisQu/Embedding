# Evaluation tooling only; excluded from the installed embedding package.
"""Check evaluation artifacts against independent arithmetic and source controls."""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
from rg_eval_pilot import MODELS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(output):
    rows = read(output / "data/sample.json")
    assert len(rows) == len({r["id"] for r in rows}) == 5000
    assert set(
        collections.Counter((r["volume"], r["length_stratum"]) for r in rows).values()
    ) == {100}
    expert = read(output / "expert/dataset.json")
    assert len(expert["pairs"]) == 10
    assert sum(len(p["positives"]) for p in expert["pairs"]) == 142
    assert len({l for p in expert["pairs"] for l in p["positives"]}) == 61
    # Verify generated YAML against read-only workbook cells, not its author metadata.
    sheet = read(output / "expert/workbook-values.json")[0]["rows"]
    headers = [c["value"] for c in sheet[0]]
    for source, pair in zip(sheet[1:], expert["pairs"], strict=True):
        values = dict(zip(headers, [c["value"] for c in source]))
        for header, value in values.items():
            assert str(pair[header]) == str(value), (pair["entry_id"], header)
    for m in MODELS:
        folder = output / f"runs/{m}"
        v = np.load(folder / "vectors.npy")
        q = np.load(folder / "queries.npy")
        assert v.shape == q.shape and len(v) == 5000
        assert np.isfinite(v).all() and np.isfinite(q).all()
        assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=2e-6)
        assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=2e-6)
        nn = np.load(folder / "neighbours.npz")
        for i in [0, 520, 2487, 2978, 4999]:
            exact = v @ q[i]
            exact[i] = -np.inf
            # Ties may differ, so compare retrieved values with the exact order statistic.
            best = np.sort(exact)[-10:][::-1]
            assert i not in nn["indices"][i]
            assert np.allclose(exact[nn["indices"][i]], best, atol=2e-6)
            assert np.allclose(nn["scores"][i], best, atol=2e-6)
        e = read(output / f"expert/{m}.json")
        for name, value in e.items():
            if name == "metadata":
                continue
            per = value["per_entry"]
            assert len(per) == 10
            for row in per:
                ranks = list(row["positive_ranks"].values())
                assert len(ranks) == row["positive_count"]
                assert np.isclose(row["rr"], 1 / min(ranks))
                for k in [1, 5, 10, 20]:
                    assert np.isclose(
                        row[f"recall{k}"], sum(r <= k for r in ranks) / len(ranks)
                    )
            for key in ["mrr", "recall1", "recall5", "recall10", "recall20"]:
                assert np.isclose(
                    value[key]["mean"],
                    np.mean([r["rr" if key == "mrr" else key] for r in per]),
                )
    review = (output / "review/human-review.html").read_text(encoding="utf-8")
    key = read(output / "review/blind-key.json")
    assert len(key["queries"]) == 20
    assert review.count("<article>") == len(key["candidates"])
    assert review.count('<option value="">Unreviewed</option>') == 4 * len(
        key["candidates"]
    )
    assert " selected" not in review
    assert all(
        m not in review for m in ["bge-m3", "e5-instruct", "qwen-0.6b", "MPNet", "Qwen"]
    )
    assert all(len(q["hits"][m]) == 5 for q in key["queries"] for m in MODELS)
    print(
        "Verified: sample strata; workbook/YAML match; normalized vectors; exact nonself FAISS rankings; expert recall/MRR arithmetic; 20-query blinded sheet with blank ratings."
    )


def record_completion(output):
    sizes = {
        directory.name: sum(
            f.stat().st_size for f in directory.rglob("*") if f.is_file()
        )
        for directory in output.iterdir()
        if directory.is_dir()
    }
    stages = []
    for path in output.glob("*.log"):
        raw = path.read_bytes()
        text = raw.decode(
            "utf-16" if raw.startswith(b"\xff\xfe") else "utf-8", errors="replace"
        )
        for line in text.splitlines():
            if line.startswith('{"model":'):
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                seconds = data.get("gpu_seconds", data.get("gpu_stage_seconds"))
                if seconds is not None:
                    stages.append(
                        {"log": path.name, "model": data["model"], "seconds": seconds}
                    )
    result = {
        "verification": "sample strata, workbook/YAML equality, exact nonself rankings, unit vectors, expert arithmetic, blank blinded sheet",
        "ruff": "check and format passed on all seven evaluation scripts",
        "directories_logical_bytes": sizes,
        "total_logical_bytes": sum(
            f.stat().st_size for f in output.rglob("*") if f.is_file()
        ),
        "reclaimed_bytes": 0,
        "cleanup": "Automatic approval review rejected recursive deletion of the verified literal uv-cache path: blocked by policy. Cache retained; no alternate deletion attempted.",
        "gpu_stage_elapsed_seconds_including_repeats": sum(
            s["seconds"] for s in stages
        ),
        "gpu_stages": stages,
        "gpu_timing_note": "Elapsed encoding/diagnostic stages, not pure kernel time; excludes loading/downloads and subsequent CPU query timing.",
        "containers_created": 0,
        "commits_or_pushes": 0,
        "phase2_started": False,
    }
    (output / "completion.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                in [
                    "total_logical_bytes",
                    "reclaimed_bytes",
                    "gpu_stage_elapsed_seconds_including_repeats",
                ]
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output.resolve()
    verify(output)
    record_completion(output)
