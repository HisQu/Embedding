# Evaluation tooling only; excluded from the installed embedding package.
"""Extra model-independent diagnostics from frozen vectors; no embedding calls."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from rg_eval_pilot import diagnostics, interval


def analyze(output):
    rows = json.loads((output / "data/sample.json").read_text(encoding="utf-8"))
    results = {}
    results["preprocessing"] = {
        "raw_records_with_et": sum(bool(re.search(r"\bet\b", r["raw"])) for r in rows),
        "expanded_records_with_etas": sum(
            bool(re.search(r"\betas\b", r["expanded"])) for r in rows
        ),
        "expanded_records_with_editorial_gloss": sum(
            any(t in r["expanded"] for t in ["(Plural)", "Ablativus", "ohne Zusatz"])
            for r in rows
        ),
        "sample_header_only": sum(not r["subs"] for r in rows),
        "sample_non_numeric_ids": sum(not r["id"].isdigit() for r in rows),
    }
    rng = np.random.default_rng(20261020)
    random_neighbours = np.array(
        [
            rng.choice(np.delete(np.arange(len(rows)), i), 5, replace=False)
            for i in range(len(rows))
        ]
    )
    random_hits = {}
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
            if any(i != j and a & b for j, b in enumerate(anchors)):
                hits.append(any(a & anchors[j] for j in random_neighbours[i]))
        random_hits[label] = interval(hits)
    results["random_hit5"] = random_hits
    for model in ["production", "bge-m3", "e5-instruct", "qwen-0.6b"]:
        folder = output / "runs" / model
        vectors = np.load(folder / "vectors.npy")
        queries = np.load(folder / "queries.npy")
        global_nn = np.load(folder / "neighbours.npz")["indices"]
        scoped_count = []
        for i in range(0, len(rows), 25):
            eligible = np.array(
                [
                    j
                    for j, r in enumerate(rows)
                    if r["volume"] == rows[i]["volume"] % 10 + 1
                ]
            )
            # Correct scope: search only eligible vectors. Verify exact scoring and exclusion.
            scores = vectors[eligible] @ queries[i]
            scoped = eligible[np.argsort(-scores)[:5]]
            assert len(scoped) == 5 and all(j in eligible for j in scoped)
            scoped_count.append(sum(j in eligible for j in global_nn[i, :5]))
        results[model] = {
            "global_top5_then_volume_filter_mean_count": float(np.mean(scoped_count)),
            "scoped_query_count": len(scoped_count),
            "proper_scoped_result_count": 5,
        }
    production = output / "runs/production"
    raw = np.load(production / "raw-vectors.npy")
    expanded = np.load(production / "vectors.npy")
    _, _, raw_nn = diagnostics(rows, raw)
    _, _, expanded_nn = diagnostics(rows, expanded)
    results["expansion_top5_overlap"] = interval(
        [len(set(a[:5]) & set(b[:5])) / 5 for a, b in zip(raw_nn, expanded_nn)]
    )
    # Paired bootstrap differences: query independence is only an approximation.
    for label in ["diocese_anchor", "church_anchor"]:
        anchors = [set(r["labels"][label]) - {""} for r in rows]
        differences = []
        for i, a in enumerate(anchors):
            if any(i != j and a & b for j, b in enumerate(anchors)):
                hraw = any(a & anchors[j] for j in raw_nn[i, :5])
                hexp = any(a & anchors[j] for j in expanded_nn[i, :5])
                differences.append(int(hexp) - int(hraw))
        results[f"expanded_minus_raw_{label}_hit5"] = interval(differences)
    (output / "analysis.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    analyze(parser.parse_args().output.resolve())
