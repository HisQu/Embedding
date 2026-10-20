# Local RG retrieval experiment

Evaluation tooling only. These scripts are outside `src/embedding` and are not
included in the installed package. `rg_eval_*` preserves the phase-1 experiment;
its old-source inputs must not be used for phase 2. Run `rg_phase2_*` below for
the XML corpus.

Branch: `eval/rg-retrieval`, based on package 0.5.0 / `7144980`.
The package implementation is committed at
`d6de5ccc726ff230ca82c95162738d5912fa7394`; later evaluation-tooling commits
do not change that implementation.
No production default is changed. No secrets or paid APIs are used.
Use only the pinned public XML source and the ignored local run directory.

From DMW, the Python environment is
`.local/embedding-eval/.venv/Scripts/python.exe`. Substitute that executable for
`python` below. Corpus conversion uses the v2 server's Python 3.13 environment.
Install the package from that local Git commit to record a PEP 610 source reference
without waiting for a push:

```powershell
$packageSource = (Resolve-Path components/Embedding).Path.Replace('\', '/')
uv pip install --python .local/embedding-eval/.venv/Scripts/python.exe --no-deps `
  "embedding @ git+file:///${packageSource}@d6de5ccc726ff230ca82c95162738d5912fa7394"
```

The environment also needs the public model/evaluation dependencies used by the
scripts (SentenceTransformers, torch, FAISS, numpy, scipy, scikit-learn and joblib).
Model weights removed during cleanup must be fetched again for a fresh full run.

The converter below is **v2 commit
`50c1076dad0083bdaab18afc96111aac327e066f`**, version 1.1.0, with RG_data at
`335bd2dcead037e54e0636458c79221afe72f275`. Subsequent shared-workspace converter
edits use a different source pipeline. They must not silently replace this frozen
experiment. The retained `phase2/conversion/manifest.json` has SHA-256
`878b035110102508fc6505b7e21c3245a5e9a238af3d7f861bf50cb71d210d20`.
Reuse that verified conversion, or regenerate with the pinned revisions into a
new or empty output directory; do not change either shared checkout while other
work is running. The following conversion command requires those pinned revisions.
Skip it when reusing the retained conversion.

```powershell
# From v2/tools/rg, documented converter command:
uv run --project ../../server --no-sync python -m dmw_rg.convert `
  --source-directory ../../../components/RG_data/rg_xml `
  --output-directory ../../../.local/embedding-eval/phase2/conversion

# From DMW (run each stage after the preceding stage finishes):
python components/Embedding/scripts/rg_phase2_data.py --root .local/embedding-eval
python components/Embedding/scripts/rg_phase2_batch.py --root .local/embedding-eval
python components/Embedding/scripts/rg_phase2_cpu.py --root .local/embedding-eval
python components/Embedding/scripts/rg_phase2_analyse.py --root .local/embedding-eval
python components/Embedding/scripts/rg_phase2_review.py --root .local/embedding-eval
python components/Embedding/scripts/rg_phase2_verify.py --root .local/embedding-eval
python components/Embedding/scripts/rg_phase2_deliver.py --root .local/embedding-eval --model <chosen-key>
```

`rg_phase2_batch` owns one child encoder process at a time and records its exact
PID. It does not kill processes. Never run two encoders concurrently. The process
VRAM fraction is 0.65. A completed model has `cpu` in `runs/<key>/run.json`.
If a run fails, inspect the log before restarting. GPU-stage totals exclude
downloads and CPU benchmarks but include tokenization and chunk preparation.
The optional Qwen arm is admitted only while the primary total remains below
90 minutes; the overall experiment is capped at two GPU hours.

All 72,696 documents receive raw and legacy-expanded vectors. Each model uses its
published SentenceTransformer pooling within chunks, then unit chunk vectors,
equal-weight averaging, and final unit normalization. Nonoverlapping token chunks
cover every source token, with no decode/re-tokenize round trip. Chunks are 128
tokens for production and SPhilBERTa, 512 for E5, and 1,024 for BGE/Granite/Qwen,
including special tokens and query instructions. These are bounded operational
caps, not each model's native maximum context. This is a chunking experiment,
not a claim to have compared every aggregation policy or native context size.

The package CLI's local `--chunk-tokens` extension uses the same implementation.
Its preprocessing identity records the chunk size, and text queries infer it
from the manifest. The normal package behavior remains the default when this
option is absent. The deliverable is built by the real `embedding index build
--backend faiss --device auto` command, with this explicit option. Query and
document instructions are asymmetric for E5/Qwen; the research scripts apply
them. The local package extension also accepts `--query-instruction`: it freezes
the UTF-8 prefix in the preprocessing identity (URL-safe base64), keeps passages
unprefixed, and infers the instruction for subsequent text queries.

The query IDs are the phase-1 stratified 5,000 IDs, but their text and the entire
candidate universe come from the new XML conversion. Literal anchors use raw
source text for both variants. They are string proxies, not historical identities.
Hubness is the top 1% of corpus documents' share of the 5,000 queries' top five.
The lexical control fits word-boundary character 3–5-gram TF-IDF on all documents,
with `min_df=2`, at most 100,000 features, and exact cosine ranking. Equal-weight
RRF uses `k=60` and depth 100, fixed before looking at results.

Ten historical ontology controls retain the phase-1 labels and 725 candidate
strings. The old annotated subentry's words have complete normalized coverage
in each corresponding current first regest. This does not prove semantic
equivalence or exhaustive labels. Nine normalize identically in header and
annotated regest; RG 5/1 changes and gains ten distinct regest words. A nine-entry
sensitivity check excludes it. Alignment details are in `data/expert.json`. Dense MRR ranks all 725 candidates;
the auxiliary hybrid MRR is truncated at fusion depth 100, with no hit scored zero.

Final CPU timings are serial, fp32, eight torch threads, twenty identical raw
queries with full token coverage, after the other experiment jobs have finished.
They include tokenization and encoding, exclude model load and search, and do not
predict the server CPU. Other applications remain running.

The ten-query review includes five sampled register queries (RG 1, 3, 5, 7, 10)
and the original five German probes. The pool includes every raw dense, hybrid,
and lexical top five. The 200 primary candidates include the top result of every
method and a seeded sample of the remaining candidates; 162 extras are optional
collapsed sections. Unrated extras are unknown, never negatives, so partial review
does not support complete top-five precision or nDCG. All ratings remain blank. Source and candidate excerpts
are limited to 360 characters, so insufficient context must be rated accordingly.
The separate key must remain closed during human review.

After independent verification, retain the package FAISS artifacts, raw lexical
matrix/vectorizer and row mapping needed for hybrid search, the chosen model's
cache, the executable Python environment, review files, and compact metrics,
provenance and snippets. Remove other model caches, discarded vectors and bulky
conversion intermediates only after final use; report logical bytes removed.
