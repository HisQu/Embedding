# Evaluation tooling only; excluded from the installed embedding package.
"""Freeze the documented XML conversion and map historic labels conservatively."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rg_eval_data import labels, normal

from embedding.abbreviations import load_packaged_table
from embedding.resolve_abbreviations import resolve_text_with_abbreviations


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def expand(text):
    return resolve_text_with_abbreviations(text, load_packaged_table().as_mapping())


def main(root):
    folder = root / "phase2"
    manifest = folder / "conversion/manifest.json"
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert m["source_commit"] == "335bd2dcead037e54e0636458c79221afe72f275"
    table = load_packaged_table()
    mapping = table.as_mapping()
    rows = []
    for volume in range(1, 11):
        for line in (
            (folder / f"conversion/documents/rg{volume}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ):
            doc = json.loads(line)
            head, *subs = doc["text"].split("\n")
            rows.append(
                {
                    "id": doc["key"],
                    "volume": volume,
                    "header": head,
                    "subs": subs,
                    "raw": doc["text"],
                    "labels": labels(head, doc["text"]),
                    "sha256": hashlib.sha256(doc["text"].encode()).hexdigest(),
                    "expanded": "",
                }
            )
        print(f"prepared RG {volume}: {len(rows)}", flush=True)
    assert len(rows) == 72696 and len({r["id"] for r in rows}) == 72696
    with ProcessPoolExecutor(max_workers=6) as workers:
        for i, text in enumerate(
            workers.map(expand, (r["raw"] for r in rows), chunksize=100)
        ):
            rows[i]["expanded"] = text
            if i % 5000 == 0:
                print(f"expanded {i}", flush=True)
    dump(folder / "data/rows.json", rows)
    index = {r["id"]: i for i, r in enumerate(rows)}
    frozen_ids = folder / "data/evaluation-query-ids.json"
    if frozen_ids.exists():
        query_ids = json.loads(frozen_ids.read_text(encoding="utf-8"))
    else:
        old = json.loads((root / "data/sample.json").read_text(encoding="utf-8"))
        query_ids = [r["id"] for r in old]
    selected = [index[key] for key in query_ids]
    dump(frozen_ids, query_ids)
    dump(folder / "data/query-indices.json", selected)
    expert_source = root / "expert/dataset.json"
    if not expert_source.exists():
        expert_source = folder / "data/expert.json"
    expert = json.loads(expert_source.read_text(encoding="utf-8"))
    alignments = []
    for pair in expert["pairs"]:
        nums = re.findall(r"\d+", str(pair["entry_id"]))
        key = str(10000000 + int(nums[0]) * 100000 + int(nums[1]))
        row = rows[index[key]]
        # Old labelled subentry may have been consolidated; find a containing
        # current regest by lexical coverage, but never transfer labels to new prose.
        target = set(normal(pair["Sublemma"]).split())
        overlaps = [
            len(target & set(normal(s).split())) / max(1, len(target))
            for s in row["subs"]
        ]
        best = max(range(len(overlaps)), key=overlaps.__getitem__)
        raw = row["header"] + " " + row["subs"][best]
        alignments.append(
            {
                "id": key,
                "regest_index": best,
                "old_token_coverage": overlaps[best],
                "new_regest_tokens": len(
                    set(normal(row["subs"][best]).split()) - target
                ),
                "normalized_regest_equal": normal(row["subs"][best])
                == normal(pair["Sublemma"]),
                "normalized_header_equal": normal(row["header"])
                == normal(pair["Header"]),
            }
        )
        pair["raw"] = raw
        pair["expanded"] = resolve_text_with_abbreviations(raw, mapping)
    expert["phase2_alignment"] = alignments
    dump(folder / "data/expert.json", expert)
    dump(
        folder / "data/provenance.json",
        {
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "source_commit": m["source_commit"],
            "abbreviation_table": table.identity.to_dict(),
            "evaluation_query_count": len(selected),
            "query_selection": "same 5000 phase-1 IDs, new XML text; full 72696 search space",
            "expert_warning": "Historic labels transferred by maximum lexical regest coverage, not re-annotated; inspect alignment before interpreting.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    main(p.parse_args().root.resolve())
