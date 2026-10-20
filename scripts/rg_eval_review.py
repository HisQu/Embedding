# Evaluation tooling only; excluded from the installed embedding package.
"""Create an unlabelled, model-blinded public-data review form and separate key."""

from __future__ import annotations

import argparse
import html
import json
import random
from pathlib import Path

import numpy as np


def create(output):
    rows = json.loads((output / "data/sample.json").read_text(encoding="utf-8"))
    models = ["production", "bge-m3", "e5-instruct", "qwen-0.6b"]
    ranks = {m: np.load(output / f"runs/{m}/neighbours.npz")["indices"] for m in models}
    metrics = {
        m: json.loads((output / f"runs/{m}/metrics.json").read_text(encoding="utf-8"))
        for m in models
    }
    rng = random.Random(20261021)
    queries = []
    for volume in range(1, 11):
        pool = [i for i, r in enumerate(rows) if r["volume"] == volume]
        indices = rng.sample(pool, 2 if volume <= 5 else 1)
        for i in indices:
            queries.append(
                {
                    "query": rows[i]["expanded"],
                    "source_id": rows[i]["id"],
                    "hits": {
                        m: [rows[j]["id"] for j in ranks[m][i, :5]] for m in models
                    },
                }
            )
    for probe in range(5):
        queries.append(
            {
                "query": metrics[models[0]]["german_probes"][probe]["query"],
                "source_id": "German probe",
                "hits": {
                    m: [h["id"] for h in metrics[m]["german_probes"][probe]["hits"]]
                    for m in models
                },
            }
        )
    by_id = {r["id"]: r for r in rows}
    escape = html.escape
    key = []
    body = []
    for n, q in enumerate(queries, 1):
        qid = f"Q{n:02}"
        pool = list(dict.fromkeys(j for hits in q["hits"].values() for j in hits))
        rng.shuffle(pool)
        body.append(
            f"<section><h2>{qid} · {escape(q['source_id'])}</h2><details open><summary>Query text</summary><p>{escape(q['query'])}</p></details>"
        )
        for c, j in enumerate(pool, 1):
            cid = f"{qid}-C{c:02}"
            record = by_id[j]
            key.append(
                {
                    "query": qid,
                    "candidate": cid,
                    "id": j,
                    "memberships": [
                        {"model": m, "rank": hits.index(j) + 1}
                        for m, hits in q["hits"].items()
                        if j in hits
                    ],
                }
            )
            body.append(
                f"<article><h3>{cid} · RG {escape(j)}</h3><p>{escape(record['expanded'][:700])}</p><details><summary>Full expanded text</summary><p>{escape(record['expanded'])}</p></details>"
            )
            for field, label in [
                ("fewshot", "Useful annotation example"),
                ("topic", "Same historical topic or relation"),
                ("identity", "Same person, place or institution"),
                ("equivalence", "Equivalent record or assertion"),
            ]:
                body.append(
                    f'<label>{label} <select data-key="{cid}:{field}"><option value="">Unreviewed</option><option value="0">0 · no</option><option value="1">1 · partly / uncertain</option><option value="2">2 · yes</option><option value="NA">Cannot assess</option></select></label>'
                )
            body.append(
                f'<label>Reason / misleading similarity <textarea data-key="{cid}:reason"></textarea></label></article>'
            )
        body.append("</section>")
    script = """<script>
const store='rg-embedding-review-v1'; let saved={};try{saved=JSON.parse(localStorage.getItem(store)||'{}')}catch(e){}
for(const e of document.querySelectorAll('[data-key]')){e.value=saved[e.dataset.key]||'';e.addEventListener('change',()=>{saved[e.dataset.key]=e.value;localStorage.setItem(store,JSON.stringify(saved));});}
document.querySelector('#export').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({schema:'rg-review/1',ratings:saved},null,2)],{type:'application/json'}));a.download='rg-human-ratings.json';a.click();URL.revokeObjectURL(a.href);};
</script>"""
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Blinded RG retrieval review</title><style>body{font:17px system-ui;max-width:1000px;margin:40px auto;padding:0 20px;color:#182530;background:#f7f5ef}p{white-space:pre-wrap;line-height:1.5}article{background:white;padding:20px;border:1px solid #ccc;margin:20px 0}section{margin:60px 0}label{display:block;margin:12px 0}select{padding:6px;margin-left:12px}textarea{width:95%;height:60px}button{padding:12px;position:sticky;top:5px}h2{border-top:3px solid #376656;padding-top:20px}</style><h1>Blinded RG retrieval review</h1><p>20 queries. Each pool is the deduplicated union of the top five from four encoders. Model names, scores and ranks are hidden; candidate order is randomized. All ratings start blank. Judge each use separately: sharing a diocese is not identity, and a useful annotation example need not describe the same person. German queries are exploratory translations of common tasks, not gold questions. Scores: 0 no, 1 partial or uncertain, 2 yes. Use Cannot assess rather than guessing. Add a reason for especially misleading hits. The expanded text itself may contain errors; flag them.</p><p>This file makes no network requests. Your browser saves edits locally where supported. Export before closing or moving the file; local storage is not a backup. Keep the separate blind-key.json closed until ratings are frozen.</p><button id="export">Export ratings JSON</button>'
        + "".join(body)
        + script
        + "</html>"
    )
    folder = output / "review"
    folder.mkdir(exist_ok=True)
    (folder / "human-review.html").write_text(page, encoding="utf-8")
    (folder / "blind-key.json").write_text(
        json.dumps(
            {
                "schema": "rg-review-key/1",
                "seed": 20261021,
                "queries": queries,
                "candidates": key,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Review: {len(queries)} queries; {len(key)} distinct query-candidate pairs; all ratings blank"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    create(parser.parse_args().output.resolve())
