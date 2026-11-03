# The `dev` integration branch

`dev` collects open work so that a caller (DMW v2) can pin one commit that contains it.
`main` stays the owners' branch; nothing here is merged into `main` without its owner.

## What came from where

| Order | Source | How it entered `dev` | Notes |
|---|---|---|---|
| 1 | `main` at `234a792` | branch point | |
| 2 | PR #25 `refactor/query-index` at `d283d9b` (Johannes Mitschunas) | merge commit, no conflicts | lightweight document index, `encode` and `build` extras, version 0.3.0 |
| 3 | PR #23 `feature/connectMoreModels` at `1dedc4d` (Lotta Frey) | merge commit | one conflict in `lemma_embedding.py`, see below |
| 4 | port of #23 | commit `51ffcba` "Mask padding when pooling token vectors (port of #23)" | fixes #23's pooling, see below |

### The conflict in #23

`main` commit `2b46b8f` ("Centralize embedding text selection") moved
`get_text_from_regest` out of `lemma_embedding.py` into `text_selection.py`. #23 still
carried the old function next to its new `embed_lemma(..., mean_pooling)` signature.
Resolution: keep `main`'s removal and take #23's new signature. Nothing else conflicted;
#23 and #25 touch different modules (#23 the FAISS lemma and sentence flows, #25 the new
document index).

### What was ported rather than merged

#23 replaced `SentenceTransformer` with `AutoModel` plus a hand-written pooling, copied
three times. Its `torch.mean` and `torch.max` ran over all tokens including padding. In
a padded batch (`embed_sentence`) every shorter sentence therefore got a different vector
than when embedded alone, and `embed_lemma` did not truncate long texts. The port keeps
#23's intent (any Hugging Face model, mean or max pooling) and moves the code into
`src/embedding/transformer_pooling.py`, which masks padding and truncates at 512 tokens.
`tests/test_transformer_pooling.py` covers it.

## Open points for the owners

- **Vectors of the FAISS flows changed with #23.** v1's stores were built by
  `SentenceTransformer("all-mpnet-base-v2")`, which truncates at 384 tokens and pools with
  the attention mask. #23 (with the port) truncates at 512, so texts between 384 and 512
  tokens get different vectors than in existing stores. Short texts are unaffected. Whether
  to truncate at the model's `max_seq_length` instead is an owner's decision (#23).
- **#23 downloads models at run time** (`AutoModel.from_pretrained(name)`). The document
  index path (#25 and later) loads local checkpoints only.
- The tests under `src/tests/` need a live MongoDB and were not run; `tests/` runs offline.

## Later work based on `dev`

Pull requests opened by the DMW v2 integration work and merged into `dev` in order with
merge commits, so that a caller can pin one `dev` commit. They are not
merged into `main`; that stays the owners' review.

| PR | Branch | Gap closed |
|---|---|---|
| #26 | `feature/lazy-heavy-dependencies` | importing the package loads no MongoDBAPI or pandas; `mongo` extra |
| #27 | `feature/packaged-abbreviation-table` | `eindeutigeAbk.json` shipped as package data, versioned, with digest |
| #28 | `feature/expansion-offset-map` | expansion returns a source map and the abbreviations applied |
| #29 | `feature/query-by-text-and-vector` | query by free text or vector; configurable bounds |
| #30 | `feature/incremental-index-manifest` | incremental build and index manifest; version 0.4.0 |
| #31 | `feature/v1-store-migration` | one-time migration from v1 stores; `faiss` extra |
| #32 | `feature/sandbox-cli` | `embedding index build\|update\|query` and `embedding model fetch` |
| #33 | `feature/faiss-backend` | a FAISS backend for corpus-sized indexes, same manifest; `--backend`, `--device` |
| #34 | `feature/default-model-and-v1-import` | default model `paraphrase-multilingual-mpnet-base-v2` (v1 production); `index migrate` into either backend |
| #36 | `release/0.5.0` | version 0.5.0, so a pre-built wheel of `dev` (FAISS backend, default model) is pinned by version |
| #37 | `fix/fetch-encoder-files` | `model fetch` takes only what the local encoder reads (1.1 GB of the default model's 11 GB); version 0.5.1 |
| #38 | `build/uv-build` | the wheel is built with `uv_build`: one commit, one wheel, on any machine (an LF checkout given); same files, same version |

#27 has no merge commit of its own: its merge call failed with a GitHub API error, and
#28's merge brought its commits into `dev`, after which GitHub marked #27 merged.
