# Evaluation tooling only; excluded from the installed embedding package.
"""Independent artifact arithmetic and actual-tokenizer consistency checks."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
from rg_phase2_data import dump
from rg_phase2_encoder import instruction
from sentence_transformers import SentenceTransformer

from embedding.token_chunks import encode_token_chunks


def verify(root):
    folder = root / "phase2"
    rows = json.loads((folder / "data/rows.json").read_text(encoding="utf-8"))
    selected = np.array(
        json.loads((folder / "data/query-indices.json").read_text(encoding="utf-8"))
    )
    manifest = json.loads(
        (folder / "conversion/manifest.json").read_text(encoding="utf-8")
    )
    for volume in manifest["volumes"]:
        source = (
            root.parent.parent / "components/RG_data/rg_xml" / volume["source"]["path"]
        )
        assert (
            hashlib.sha256(source.read_bytes()).hexdigest()
            == volume["source"]["sha256"]
        )
        for field in ["documents", "segments"]:
            item = volume[field]
            assert (
                hashlib.sha256(
                    (folder / "conversion" / item["path"]).read_bytes()
                ).hexdigest()
                == item["sha256"]
            )
    verified = {}
    for run in sorted((folder / "runs").iterdir()):
        if not (run / "run.json").exists():
            continue
        record = json.loads((run / "run.json").read_text(encoding="utf-8"))
        check = {}
        for variant in ["raw", "expanded"]:
            vectors = np.load(run / f"{variant}-vectors.npy", mmap_mode="r")
            queries = np.load(run / f"{variant}-queries.npy")
            ranks = np.load(run / f"{variant}-ranks.npz")
            assert len(vectors) == 72696 and len(queries) == 5000
            assert np.isfinite(vectors).all()
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=2e-6)
            assert not (ranks["indices"] == selected[:, None]).any()
            # Exact inner products independently verify the stored top ten scores.
            for i in [0, 999, 2499, 4999]:
                scores = vectors @ queries[i]
                scores[selected[i]] = -2
                expected = np.sort(scores)[-10:][::-1]
                np.testing.assert_allclose(ranks["scores"][i, :10], expected, atol=2e-5)
            check[variant] = (
                "finite unit vectors; all self excluded; four full exact score comparisons"
            )
        path = (
            root
            / "hf/hub"
            / ("models--" + record["model"].replace("/", "--"))
            / "snapshots"
            / record["revision"]
        )
        model = SentenceTransformer(
            str(path), device="cpu", local_files_only=True, trust_remote_code=False
        )
        model.float()
        # Confirm the direct-token route matches the model's normal inference for short input.
        short = "Fictivus clericus ecclesie Nusquam."
        direct, _ = encode_token_chunks(model, [short], cap=record["cap"], batch_size=1)
        standard = model.encode([short], prompt="", normalize_embeddings=True)
        np.testing.assert_allclose(direct, standard, atol=2e-5)
        prefix = instruction(run.name)
        prompted, _ = encode_token_chunks(
            model, [short], cap=record["cap"], batch_size=1, prompt=prefix
        )
        standard_prompted = model.encode(
            [short], prompt=prefix, normalize_embeddings=True
        )
        np.testing.assert_allclose(prompted, standard_prompted, atol=2e-5)
        # Re-encode a real frozen full record in eval mode: catches dropout and tail loss.
        # A moderate long record needs chunks even under the 1024-token cap.
        long_row = next(i for i, r in enumerate(rows) if 6500 < len(r["raw"]) < 7500)
        actual, stats = encode_token_chunks(
            model, [rows[long_row]["raw"]], cap=record["cap"], batch_size=1
        )
        assert stats["chunks"] > 1
        reference = np.load(run / "raw-vectors.npy", mmap_mode="r")[long_row]
        cosine = float(actual[0] @ reference)
        assert cosine > 0.99, (run.name, cosine)
        check["fresh_fp32_eval_vs_recorded_fp16_cosine"] = cosine
        verified[run.name] = check
        del model
        gc.collect()
        print(f"verified {run.name}", flush=True)
    review = json.loads((root / "review/blind-key.json").read_text(encoding="utf-8"))
    assert len(review["queries"]) == 10
    assert len({(c["query"], c["candidate"]) for c in review["candidates"]}) == len(
        review["candidates"]
    )
    page = (root / "review/human-review.html").read_text(encoding="utf-8")
    assert page.count('<option value="">Unreviewed</option>') == 4 * len(
        review["candidates"]
    )
    primary = sum(c.get("primary", False) for c in review["candidates"])
    assert primary == 200
    assert all(
        c["primary"]
        for c in review["candidates"]
        if any(m["rank"] == 1 for m in c["memberships"])
    )
    dump(
        folder / "verification.json",
        {
            "models": verified,
            "review_queries": 10,
            "review_candidates": len(review["candidates"]),
            "review_primary_candidates": primary,
            "review_optional_candidates": len(review["candidates"]) - primary,
            "ratings": "blank",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    verify(p.parse_args().root.resolve())
