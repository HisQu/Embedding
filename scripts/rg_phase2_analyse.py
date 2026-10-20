# Evaluation tooling only; excluded from the installed embedding package.
"""Exact lexical control, frozen depth-100 RRF and full-search-space diagnostics."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from rg_phase2_data import dump
from rg_phase2_run import GERMAN
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

ANCHORS = ["name_anchor", "diocese_anchor", "church_anchor"]


def bootstrap(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    rng = np.random.default_rng(20261020)
    means = [rng.choice(values, len(values), replace=True).mean() for _ in range(1000)]
    return np.quantile(means, [0.025, 0.975]).tolist()


def lexical_rank(matrix, queries, excludes):
    results, values = [], []
    for a in range(0, queries.shape[0], 64):
        scores = (queries[a : a + 64] @ matrix.T).toarray()
        for i, row in enumerate(scores):
            exclude = excludes[a + i]
            if exclude >= 0:
                row[exclude] = -1
            # Stable ties: corpus row order, matching all lexical runs.
            order = np.argsort(-row, kind="stable")[:100]
            results.append(order)
            values.append(row[order])
    return np.array(values), np.array(results)


def fusion(dense, lexical):
    result = []
    for dd, ll in zip(dense, lexical):
        scores = {}
        for order in [dd[:100], ll[:100]]:
            for rank, idx in enumerate(order, 1):
                scores[int(idx)] = scores.get(int(idx), 0.0) + 1 / (60 + rank)
        result.append(sorted(scores, key=lambda j: (-scores[j], j))[:100])
    return np.array(result)


def anchors(rows):
    inverted = {a: {} for a in ANCHORS}
    for i, row in enumerate(rows):
        for anchor in ANCHORS:
            value = row["labels"][anchor]
            for label in [value] if isinstance(value, str) else value:
                if label:
                    inverted[anchor].setdefault(label, set()).add(i)
    return inverted


def evaluate(rows, selected, order, inverted):
    result, individual = {}, {}
    for anchor in ANCHORS:
        hits = []
        for i, neighbours in zip(selected, order):
            values = rows[i]["labels"][anchor]
            values = [values] if isinstance(values, str) else values
            positives = set().union(
                *(inverted[anchor].get(v, set()) for v in values)
            ) - {i}
            if positives:
                hits.append(int(bool(positives & set(neighbours[:5]))))
        individual[anchor] = hits
        result[anchor] = {
            "n": len(hits),
            "hit5": float(np.mean(hits)) if hits else None,
            "ci95": bootstrap(hits),
        }
    count = np.bincount(order[:, :5].ravel(), minlength=len(rows))
    result["hubness"] = {
        "top1_percent_share": float(
            np.sort(count)[-max(1, len(rows) // 100) :].sum() / count.sum()
        ),
        "max_top5_occurrences": int(count.max()),
        "definition": "share of 5000 queries' top5 assigned to top 1% of 72696 corpus documents",
    }
    return result, individual


def expert_metrics(expert, order):
    labels = expert["candidate_labels"]
    per = []
    for pair, indices in zip(expert["pairs"], order):
        ranking = [labels[i] for i in indices]
        ranks = [
            ranking.index(label) + 1 if label in ranking else len(labels) + 1
            for label in pair["positives"]
        ]
        per.append(
            {
                "recall10": sum(r <= 10 for r in ranks) / len(ranks),
                "rr": 1 / min(ranks) if min(ranks) <= len(labels) else 0.0,
            }
        )
    return {
        "recall10": float(np.mean([p["recall10"] for p in per])),
        "mrr": float(np.mean([p["rr"] for p in per])),
        "per_entry": per,
    }


def analyse(root):
    folder = root / "phase2"
    rows = json.loads((folder / "data/rows.json").read_text(encoding="utf-8"))
    selected = json.loads(
        (folder / "data/query-indices.json").read_text(encoding="utf-8")
    )
    expert = json.loads((folder / "data/expert.json").read_text(encoding="utf-8"))
    inverted = anchors(rows)
    summary = {
        "protocol": "5000 frozen query IDs, 72696 candidate documents; raw string anchors; self excluded; RRF equal weights k=60 depth=100",
        "query_count": len(selected),
        "document_count": len(rows),
        "models": {},
    }
    out = folder / "runs/lexical"
    out.mkdir(parents=True, exist_ok=True)
    example_rows = []
    for variant in ["raw", "expanded"]:
        vf = out / f"{variant}-vectorizer.joblib"
        if vf.exists():
            vectorizer = joblib.load(vf)
            from scipy.sparse import load_npz

            matrix = load_npz(out / f"{variant}-matrix.npz")
        else:
            vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                max_features=100000,
                dtype=np.float32,
            )
            matrix = vectorizer.fit_transform([r[variant] for r in rows])
            joblib.dump(vectorizer, vf)
            save_npz(out / f"{variant}-matrix.npz", matrix)
        rank_file = out / f"{variant}-ranks.npz"
        if rank_file.exists():
            lexical = np.load(rank_file)["indices"]
        else:
            scores, lexical = lexical_rank(matrix, matrix[selected], selected)
            np.savez(rank_file, scores=scores, indices=lexical)
        gs, gi = lexical_rank(matrix, vectorizer.transform(GERMAN), [-1] * 5)
        np.savez(out / f"{variant}-german.npz", scores=gs, indices=gi)
        for qi, query in enumerate(GERMAN):
            example_rows.append(
                {
                    "model": "lexical",
                    "variant": variant,
                    "query": query,
                    "dense": [
                        {
                            "id": rows[j]["id"],
                            "score": float(s),
                            "snippet": rows[j]["raw"][:240],
                        }
                        for s, j in zip(gs[qi, :5], gi[qi, :5])
                    ],
                    "hybrid": [],
                }
            )
        summary["models"][f"lexical/{variant}"], _ = evaluate(
            rows, selected, lexical, inverted
        )
        # Label-only lexical control fitted on the same 725 candidate labels.
        ev = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32)
        label_matrix = ev.fit_transform(
            [label.replace("_", " ") for label in expert["candidate_labels"]]
        )
        escores = (
            ev.transform([p[variant] for p in expert["pairs"]]) @ label_matrix.T
        ).toarray()
        ei = np.argsort(-escores, axis=1, kind="stable")
        summary["models"][f"lexical/{variant}"]["expert"] = expert_metrics(expert, ei)
        for model_dir in sorted((folder / "runs").iterdir()):
            if not (model_dir / "run.json").exists():
                continue
            key = model_dir.name
            record = json.loads((model_dir / "run.json").read_text(encoding="utf-8"))
            dense = np.load(model_dir / f"{variant}-ranks.npz")
            hybrid = fusion(dense["indices"], lexical)
            np.savez(model_dir / f"{variant}-hybrid.npz", indices=hybrid)
            metrics, hits = evaluate(rows, selected, dense["indices"], inverted)
            hm, hhits = evaluate(rows, selected, hybrid, inverted)
            metrics["hybrid"] = hm
            metrics["hybrid_minus_dense"] = {
                a: {
                    "mean": float(np.mean(np.asarray(hhits[a]) - np.asarray(hits[a]))),
                    "ci95": bootstrap(np.asarray(hhits[a]) - np.asarray(hits[a])),
                }
                for a in ANCHORS
            }
            metrics["paired_hits"] = {"dense": hits, "hybrid": hhits}
            metrics["run"] = record
            metrics["expert"] = json.loads(
                (model_dir / "expert.json").read_text(encoding="utf-8")
            )[variant]
            metrics["expert"]["recall10_ci95"] = bootstrap(
                [p["recall10"] for p in metrics["expert"]["per_entry"]]
            )
            metrics["expert"]["mrr_ci95"] = bootstrap(
                [p["rr"] for p in metrics["expert"]["per_entry"]]
            )
            unchanged = [
                p
                for p, alignment in zip(
                    metrics["expert"]["per_entry"], expert["phase2_alignment"]
                )
                if alignment["normalized_regest_equal"]
                and alignment["normalized_header_equal"]
            ]
            metrics["expert"]["unchanged_passages_sensitivity"] = {
                "n": len(unchanged),
                "recall10": float(np.mean([p["recall10"] for p in unchanged])),
                "mrr": float(np.mean([p["rr"] for p in unchanged])),
            }
            de = np.load(model_dir / f"{variant}-expert.npz")["indices"]
            closed_labels = {
                label for pair in expert["pairs"] for label in pair["positives"]
            }
            closed_indices = np.array(
                [
                    [j for j in order if expert["candidate_labels"][j] in closed_labels]
                    for order in de
                ]
            )
            metrics["expert"]["closed_vocabulary_sensitivity"] = {
                "candidate_count": len(closed_labels),
                **expert_metrics(expert, closed_indices),
            }
            metrics["hybrid_expert"] = expert_metrics(expert, fusion(de, ei))
            vectors = np.load(model_dir / f"{variant}-vectors.npy", mmap_mode="r")
            queries = np.load(model_dir / f"{variant}-queries.npy")
            rng = np.random.default_rng(20261020)
            random_indices = (
                np.array(selected) + rng.integers(1, len(rows), len(selected))
            ) % len(rows)
            random_scores = np.einsum("ij,ij->i", queries, vectors[random_indices])
            metrics["scores"] = {
                "top1_quantiles": np.quantile(
                    dense["scores"][:, 0], [0, 0.1, 0.5, 0.9, 1]
                ).tolist(),
                "random_quantiles": np.quantile(
                    random_scores, [0, 0.1, 0.5, 0.9, 1]
                ).tolist(),
                "top1_top2_gap_median": float(
                    np.median(dense["scores"][:, 0] - dense["scores"][:, 1])
                ),
            }
            summary["models"][f"{key}/{variant}"] = metrics
            dg = np.load(model_dir / f"{variant}-german.npz")
            hg = fusion(dg["indices"], gi)
            np.savez(model_dir / f"{variant}-hybrid-german.npz", indices=hg)
            for qi, query in enumerate(GERMAN):
                example_rows.append(
                    {
                        "model": key,
                        "variant": variant,
                        "query": query,
                        "dense": [
                            {
                                "id": rows[j]["id"],
                                "score": float(s),
                                "snippet": rows[j]["raw"][:240],
                            }
                            for s, j in zip(dg["scores"][qi, :5], dg["indices"][qi, :5])
                        ],
                        "hybrid": [
                            {"id": rows[j]["id"], "snippet": rows[j]["raw"][:240]}
                            for j in hg[qi, :5]
                        ],
                    }
                )
        print(f"analysed {variant}", flush=True)
    summary["expansion_minus_raw"] = {}
    for key in {k.split("/")[0] for k in summary["models"]}:
        raw = summary["models"].get(f"{key}/raw")
        expanded = summary["models"].get(f"{key}/expanded")
        if raw is None or expanded is None:
            continue
        delta = {a: expanded[a]["hit5"] - raw[a]["hit5"] for a in ANCHORS}
        delta["expert_recall10"] = (
            expanded["expert"]["recall10"] - raw["expert"]["recall10"]
        )
        if key != "lexical":
            r = np.load(folder / f"runs/{key}/raw-ranks.npz")["indices"]
            e = np.load(folder / f"runs/{key}/expanded-ranks.npz")["indices"]
            delta["top5_set_overlap"] = float(
                np.mean([len(set(rr[:5]) & set(ee[:5])) / 5 for rr, ee in zip(r, e)])
            )
        summary["expansion_minus_raw"][key] = delta
    dump(folder / "metrics.json", summary)
    dump(folder / "example-searches.json", example_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    analyse(p.parse_args().root.resolve())
