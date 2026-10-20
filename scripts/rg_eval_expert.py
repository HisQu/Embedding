# Evaluation tooling only; excluded from the installed embedding package.
"""Read expert controls from Git objects and run small entry-to-ontology retrieval."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import yaml
from rg_eval_pilot import MODELS, interval


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def prepare(repo, output):
    folder = output / "expert"
    folder.mkdir(exist_ok=True)
    revision = git(repo, "rev-parse", "origin/main").decode().strip()
    files = (
        git(repo, "ls-tree", "-r", "--name-only", "-z", revision).decode().split("\0")
    )
    source = "Kontrollen/Retrieval_TestPairs-RG_Gesamtontologie-2.yaml"
    raw = git(repo, "show", f"{revision}:{source}")
    (folder / "pairs.yaml").write_bytes(raw)
    pairs = yaml.safe_load(raw)["Tabelle1"]
    docs = []
    for name in files:
        if name.startswith("Kontrollen/") and name.endswith(".docx"):
            blob = git(repo, "show", f"{revision}:{name}")
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                node = ET.fromstring(z.read("word/document.xml"))
                ns = {
                    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
                }
                text = "\n".join(
                    "".join(p.itertext()) for p in node.findall(".//w:p", ns)
                )
                # Element text nodes only: do not inspect document author/contact metadata.
                text = "\n".join(
                    "".join(t.text or "" for t in p.findall(".//w:t", ns))
                    for p in node.findall(".//w:p", ns)
                )
                docs.append({"path": name, "text": text})
    (folder / "instructions.json").write_text(
        json.dumps(docs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    xlsx = "Kontrollen/Retrieval_TestPairs-RG_Gesamtontologie-2.xlsx"
    blob = git(repo, "show", f"{revision}:{xlsx}")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            node = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = [
                "".join(t.text or "" for t in s.findall(".//x:t", ns))
                for s in node.findall("x:si", ns)
            ]
        sheets = []
        for name in z.namelist():
            if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name):
                sheet = []
                for row in ET.fromstring(z.read(name)).findall(".//x:row", ns):
                    cells = []
                    for cell in row.findall("x:c", ns):
                        v = cell.find("x:v", ns)
                        value = (
                            v.text
                            if v is not None
                            else "".join(
                                t.text or "" for t in cell.findall(".//x:t", ns)
                            )
                        )
                        if cell.attrib.get("t") == "s":
                            value = shared[int(value)]
                        cells.append({"cell": cell.attrib["r"], "value": value})
                    sheet.append(cells)
                sheets.append({"path": name, "rows": sheet})
        (folder / "workbook-values.json").write_text(
            json.dumps(sheets, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    # Ontology is the actual candidate vocabulary, not just the observed positives.
    import rdflib

    ontology = "files/processed/rg_ontology.ttl"
    ontology_revision = git(repo, "rev-parse", "9d1db23").decode().strip()
    ttl = git(repo, "show", f"{ontology_revision}:{ontology}")
    (folder / "ontology.ttl").write_bytes(ttl)
    graph = rdflib.Graph()
    graph.parse(data=ttl, format="turtle")
    labels = []
    for s in set(graph.subjects(rdflib.RDF.type, rdflib.OWL.Class)):
        for label in graph.objects(s, rdflib.RDFS.label):
            labels.append(
                {"uri": str(s), "label": str(label), "language": label.language}
            )
    # Exact frozen strings from the controls can name non-class source types / individuals.
    positives = sorted(
        {
            t.strip()
            for p in pairs
            for t in p["Ontologie Klassen"].split(",")
            if t.strip()
        }
    )
    all_labels = sorted({l["label"] for l in labels})
    missing = sorted(set(positives) - set(all_labels))

    def canonical(label):
        return " ".join(
            unicodedata.normalize("NFC", label).replace("_", " ").lower().split()
        )

    # Collapse only mechanically identical space/underscore spellings, never infer synonyms.
    merged = {canonical(l): l for l in all_labels}
    merged.update({canonical(l): l for l in positives})
    candidates = sorted(merged.values())
    from embedding.abbreviations import load_packaged_table
    from embedding.resolve_abbreviations import resolve_text_with_abbreviations

    mapping = load_packaged_table().as_mapping()
    for pair in pairs:
        pair["positives"] = sorted(
            {t.strip() for t in pair["Ontologie Klassen"].split(",") if t.strip()}
        )
        pair["raw"] = pair["Header"] + " " + pair["Sublemma"]
        pair["expanded"] = resolve_text_with_abbreviations(pair["raw"], mapping)
    data = {
        "source_repo": "legacy/deps/Ontology-Development",
        "source_revision": revision,
        "source_path": source,
        "ontology_path": ontology,
        "ontology_revision": ontology_revision,
        "ontology_class_labels": len(all_labels),
        "missing_positive_labels": missing,
        "candidate_labels": candidates,
        "pairs": pairs,
    }
    (folder / "dataset.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "revision": revision,
                "rows": len(pairs),
                "unique_positive_labels": len(positives),
                "candidates": len(candidates),
                "missing": missing,
            },
            ensure_ascii=False,
        )
    )
    for doc in docs:
        print(doc["path"], "\n", doc["text"])


def run(output, model_key):
    os.environ["HF_HOME"] = str(output / "hf")
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(8)
    torch.cuda.set_per_process_memory_fraction(0.78)
    data = json.loads((output / "expert/dataset.json").read_text(encoding="utf-8"))
    prior = json.loads(
        (output / f"runs/{model_key}/metrics.json").read_text(encoding="utf-8")
    )["run"]
    model_id, _, cap, batch = MODELS[model_key]
    path = (
        output
        / "hf/hub"
        / ("models--" + model_id.replace("/", "--"))
        / "snapshots"
        / prior["revision"]
    )
    assert (path / "config.json").is_file(), (
        "Provision the pinned pilot checkpoint first"
    )
    model = SentenceTransformer(
        str(path),
        device="cuda",
        trust_remote_code=False,
        model_kwargs={"dtype": torch.float16},
    )
    model.max_seq_length = min(model.max_seq_length, cap)
    if model_key.startswith("qwen"):
        model.tokenizer.padding_side = "left"
    # This is a DIFFERENT task, so instruction models receive a task-appropriate query instruction.
    prompt = (
        "Instruct: Retrieve German ontology classes applicable to this medieval Latin register passage.\nQuery: "
        if MODELS[model_key][1]
        else ""
    )

    def encode(texts, prefix=""):
        v = model.encode(
            texts,
            batch_size=batch,
            prompt=prefix,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    started = time.perf_counter()
    results = {}
    expert_labels = sorted({l for p in data["pairs"] for l in p["positives"]})
    for scope, labels in [
        ("closed61", expert_labels),
        ("ontology", data["candidate_labels"]),
    ]:
        vectors = encode([l.replace("_", " ") for l in labels])
        for variant in ["raw", "expanded"]:
            queries = encode([p[variant] for p in data["pairs"]], prompt)
            order = np.argsort(-(queries @ vectors.T), axis=1)
            per = []
            for pair, rank in zip(data["pairs"], order):
                relevant = set(pair["positives"])
                ordered = [labels[j] for j in rank]
                ranks = [ordered.index(label) + 1 for label in relevant]
                row = {
                    "entry_id": pair["entry_id"],
                    "positive_count": len(relevant),
                    "rr": 1 / min(ranks),
                    "top10": ordered[:10],
                    "positive_ranks": dict(
                        zip(
                            sorted(relevant),
                            [ordered.index(l) + 1 for l in sorted(relevant)],
                        )
                    ),
                }
                for k in [1, 5, 10, 20]:
                    row[f"recall{k}"] = sum(r <= k for r in ranks) / len(ranks)
                per.append(row)
            results[f"{scope}_{variant}"] = dict(
                per_entry=per,
                mrr=interval([r["rr"] for r in per]),
                **{
                    f"recall{k}": interval([r[f"recall{k}"] for r in per])
                    for k in [1, 5, 10, 20]
                },
            )
    results["metadata"] = {
        "model": model_id,
        "revision": prior["revision"],
        "prompt": prompt,
        "gpu_stage_seconds": time.perf_counter() - started,
        "closed_candidates": len(expert_labels),
        "ontology_candidates": len(data["candidate_labels"]),
        "query_count": len(data["pairs"]),
        "task": "entry-to-German-ontology-label",
        "candidate_text": "German label only; underscores replaced by spaces; no examples, definitions or triggers",
    }
    (output / f"expert/{model_key}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(results["metadata"], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--model", choices=MODELS)
    args = parser.parse_args()
    prepare(args.repo, args.output.resolve()) if args.repo else run(
        args.output.resolve(), args.model
    )
