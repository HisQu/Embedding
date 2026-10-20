# Evaluation tooling only; excluded from the installed embedding package.
"""Ten-query blinded review, including lexical-only and hybrid-only candidates."""

import argparse
import html
import json
import random
from pathlib import Path

import numpy as np
from rg_phase2_data import dump
from rg_phase2_run import GERMAN


def create(root):
    folder = root / "phase2"
    rows = json.loads((folder / "data/rows.json").read_text(encoding="utf-8"))
    selected = json.loads(
        (folder / "data/query-indices.json").read_text(encoding="utf-8")
    )
    rng = random.Random(20261022)
    # Five register queries, including RG 10, and the same five German probes.
    original = [
        rng.choice([i for i, j in enumerate(selected) if rows[j]["volume"] == v])
        for v in [1, 3, 5, 7, 10]
    ]
    methods = {}
    for run in sorted((folder / "runs").iterdir()):
        if run.name != "lexical" and not (run / "run.json").exists():
            continue
        methods[run.name] = (
            np.load(run / "raw-ranks.npz")["indices"],
            np.load(run / "raw-german.npz")["indices"],
        )
        if run.name != "lexical":
            methods[run.name + "/hybrid"] = (
                np.load(run / "raw-hybrid.npz")["indices"],
                np.load(run / "raw-hybrid-german.npz")["indices"],
            )
    queries = [
        {
            "text": rows[selected[i]]["raw"][:360],
            "id": rows[selected[i]]["id"],
            "hits": {m: rank[0][i, :5].tolist() for m, rank in methods.items()},
        }
        for i in original
    ]
    queries += [
        {
            "text": q,
            "id": "German probe",
            "hits": {m: rank[1][i, :5].tolist() for m, rank in methods.items()},
        }
        for i, q in enumerate(GERMAN)
    ]
    body, key = [], []
    for qi, query in enumerate(queries, 1):
        qid = f"Q{qi:02}"
        pool = sorted({j for order in query["hits"].values() for j in order})
        rng.shuffle(pool)
        mandatory = {order[0] for order in query["hits"].values()}
        primary = [j for j in pool if j in mandatory]
        primary += [j for j in pool if j not in mandatory][: max(0, 20 - len(primary))]
        rng.shuffle(primary)
        extras = [j for j in pool if j not in primary]
        pool = primary + extras
        body.append(
            f"<section><h2>{qid} · {html.escape(query['id'])}</h2><p>{html.escape(query['text'])}</p>"
        )
        for ci, j in enumerate(pool, 1):
            if ci == len(primary) + 1:
                body.append(
                    f'<details class="extras"><summary>Optional additional candidates ({len(extras)}); unrated means unknown</summary>'
                )
            cid = f"{qid}-C{ci:02}"
            key.append(
                {
                    "query": qid,
                    "candidate": cid,
                    "id": rows[j]["id"],
                    "primary": ci <= len(primary),
                    "memberships": [
                        {"method": m, "rank": order.index(j) + 1}
                        for m, order in query["hits"].items()
                        if j in order
                    ],
                }
            )
            body.append(
                f"<article><h3>{cid} · RG {html.escape(rows[j]['id'])}</h3><p>{html.escape(rows[j]['raw'][:360])}</p>"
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
        if extras:
            body.append("</details>")
        body.append("</section>")
    script = """<script>const store='rg-review-phase2-335bd2dc-primary20';let saved={};try{saved=JSON.parse(localStorage.getItem(store)||'{}')}catch(e){};
for(const e of document.querySelectorAll('[data-key]')){e.value=saved[e.dataset.key]||'';e.addEventListener('change',()=>{saved[e.dataset.key]=e.value;localStorage.setItem(store,JSON.stringify(saved));});}
document.querySelector('button').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({schema:'rg-review/2',source:'335bd2dc',ratings:saved},null,2)],{type:'application/json'}));a.download='rg-phase2-ratings.json';a.click();URL.revokeObjectURL(a.href);};</script>"""
    page = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>RG Phase 2 blinded review</title><style>body{font:17px system-ui;max-width:960px;margin:40px auto;padding:20px;background:#f6f5ef;color:#18312e}p{white-space:pre-wrap;line-height:1.5}article{background:white;border:1px solid #ccc;padding:20px;margin:20px 0}section{margin:60px 0}label{display:block;margin:12px 0}textarea{width:95%}button{position:sticky;top:5px;padding:12px}</style><h1>RG Phase 2 blinded review</h1><p>10 queries: five original register passages and five German searches. New XML source 335bd2dc, 72,696 documents. Start with at most 20 primary candidates per query (including the top result from every method). Remaining top-five candidates are optional collapsed extras. Unrated extras remain unknown, never irrelevant. Candidate order is randomized within each tier. Pools retain every raw dense, hybrid and lexical top five. Model names, scores and ranks are hidden. All ratings start blank. Four independent categories; shared wording or diocese is not identity. These are short 360-character excerpts, not complete records: use Cannot assess if context is insufficient and check RG IDs against the public source. This convenience sample cannot establish corpus-wide precision or equivalence thresholds.</p><p>No network requests. Export ratings before closing; local browser storage is not a backup. Keep blind-key.json closed until ratings are frozen.</p><button>Export ratings JSON</button>'
        + "".join(body)
        + script
        + "</html>"
    )
    review = root / "review"
    review.mkdir(exist_ok=True)
    (review / "human-review.html").write_text(page, encoding="utf-8")
    dump(
        review / "blind-key.json",
        {"seed": 20261022, "queries": queries, "candidates": key},
    )
    dump(
        review / "counts.json",
        {
            "queries": 10,
            "candidates": len(key),
            "primary_candidates": sum(c["primary"] for c in key),
            "methods": len(methods),
            "ratings": "all unreviewed",
            "source": "335bd2dc",
        },
    )
    print(f"10 queries, {len(key)} candidates, {len(methods)} methods", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    create(p.parse_args().root.resolve())
