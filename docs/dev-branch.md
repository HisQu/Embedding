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

Stacked pull requests, each merged into `dev` in order:

| PR | Branch | Gap |
|---|---|---|
| see README | `feature/lazy-heavy-dependencies` | importing the package loads no MongoDBAPI or pandas |
| | `feature/packaged-abbreviation-table` | `eindeutigeAbk.json` shipped as package data, versioned, with digest |
| | `feature/expansion-offset-map` | expansion returns an offset map and the abbreviations applied |
| | `feature/query-by-text-and-vector` | query by free text or vector, configurable bounds |
| | `feature/incremental-index-manifest` | incremental build and index manifest |
| | `feature/v1-store-migration` | one-time migration from v1 stores |
| | `feature/sandbox-cli` | `embedding index build|update|query` for sandboxed tools |
