# Evaluation tooling only; excluded from the installed embedding package.
"""Public RG sample and deliberately weak, model-independent structural labels."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

from embedding.abbreviations import load_packaged_table
from embedding.resolve_abbreviations import resolve_text_with_abbreviations

SEED = 20261020


def normal(text):
    return " ".join(re.findall(r"[^\W\d_]+", text.lower()))


def fields(entry):
    head = entry.get("header", {})
    head = head.get("text", "") if isinstance(head, dict) else str(head)
    subs = entry.get("subentries", {})
    subs = [v.get("text", "") for _, v in sorted(subs.items(), key=lambda x: int(x[0]))]
    return head, [s for s in subs if s.strip()]


def labels(head, text):
    # These are string anchors, NOT entity identity or relevance judgements.
    name = re.split(
        r"\b(?:cler|presb|ep|abb|can|laic|mag|rect|mon|dioc|eccl)\.?\b",
        head,
        maxsplit=1,
    )[0]
    name = normal(name)
    name = name if len(name.split()) >= 3 else ""
    dioceses = sorted({normal(x) for x in re.findall(r"([\w-]+)\.?\s+dioc\b", text)})
    churches = sorted(
        {normal(x) for x in re.findall(r"\beccl\.\s+([^,;:.]{5,70})", text)}
    )
    return {"name_anchor": name, "diocese_anchor": dioceses, "church_anchor": churches}


def prepare(root: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    rows, source_hashes = [], {}
    for volume in range(1, 11):
        path = root / f"rg{volume}.json"
        source_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for key, entry in json.loads(path.read_text(encoding="utf-8")).items():
            head, subs = fields(entry)
            text = " ".join([head, *subs]).strip()
            rows.append(
                {
                    "id": key,
                    "volume": volume,
                    "header": head,
                    "subs": subs,
                    "raw": text,
                    "labels": labels(head, text),
                }
            )
    selected = []
    for volume in range(1, 11):
        group = sorted(
            (r for r in rows if r["volume"] == volume),
            key=lambda r: (len(r["raw"]), r["id"]),
        )
        for quantile in range(5):
            bucket = group[
                len(group) * quantile // 5 : len(group) * (quantile + 1) // 5
            ]
            for row in rng.sample(bucket, 100):
                selected.append({**row, "length_stratum": quantile})
    table = load_packaged_table()
    mapping = table.as_mapping()
    for i, row in enumerate(selected):
        row["expanded_header"] = resolve_text_with_abbreviations(row["header"], mapping)
        row["expanded_subs"] = [
            resolve_text_with_abbreviations(t, mapping) for t in row["subs"]
        ]
        row["expanded"] = " ".join(
            [row["expanded_header"], *row["expanded_subs"]]
        ).strip()
        if i % 500 == 0:
            print(f"expanded {i}/{len(selected)}", flush=True)
    heads = collections.defaultdict(list)
    for r in rows:
        heads[normal(r["header"])].append(r)
    repeated = [v for k, v in heads.items() if k and len(v) > 1]
    refs = [
        {"id": r["id"], "text": r["raw"][:1200]}
        for r in rows
        if re.search(r"\b(?:siehe|vgl|s\.\s*(?:o|u)\.)", r["raw"], re.IGNORECASE)
    ]
    stats = {
        "seed": SEED,
        "entries": len(rows),
        "sample": len(selected),
        "volume_counts": dict(collections.Counter(r["volume"] for r in rows)),
        "subentry_count": sum(len(r["subs"]) for r in rows),
        "no_subentries": sum(not r["subs"] for r in rows),
        "repeated_normalized_header_groups": len(repeated),
        "crossvolume_repeated_header_groups": sum(
            len({r["volume"] for r in v}) > 1 for v in repeated
        ),
        "repeated_header_examples": [
            [{"id": r["id"], "header": r["header"]} for r in v] for v in repeated[:20]
        ],
        "editorial_reference_marker_count": len(refs),
        "editorial_reference_examples": refs[:20],
        "german_marker_count": sum(
            bool(
                re.search(
                    r"\b(?:und|der|die|das|von|nicht|siehe|vgl)\b",
                    r["raw"],
                    re.IGNORECASE,
                )
            )
            for r in rows
        ),
        "source_sha256": source_hashes,
        "abbreviation_table": table.identity.to_dict(),
    }
    (output / "sample.json").write_text(
        json.dumps(selected, ensure_ascii=False), encoding="utf-8"
    )
    (output / "corpus-stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps({k: v for k, v in stats.items() if not isinstance(v, (list, dict))})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.corpus, args.output)
