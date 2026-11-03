# Table of contents
- [Table of contents](#table-of-contents)
- [About this repository](#about-this-repository)
- [Installation instructions](#installation-instructions)
    - [Prerequisites](#prerequisites)
    - [Step by Step:](#step-by-step)
- [Functionalities](#functionalities)
  - [Lemmas (Build for RG Entries)](#lemmas-build-for-rg-entries)
    - [Resolving Abbreviations](#resolving-abbreviations)
    - [Embedding](#embedding)
    - [Similarity search](#similarity-search)
  - [Sentences](#sentences)
    - [Embedding](#embedding-1)
    - [Similarity Search](#similarity-search-1)

# About this repository
This repository provides the ability to generate sentence embeddings
for the Repertorium Germanicum.
These embeddings may be used to search entries from within the RG
which have a high semantic similarity to a given lemma.

Example: Semantic similarity
1. Sentence: 'I like to take a walk on sunny days'
2. Sentence: 'My computer does not work at the moment.'
3. Sentence: 'If the sun shone, I would be outside.'
-> Sentence 1 und 3 seem to be more similar than 2 and 3.

Semantic similarity is usually represented as a number between 0
and 1. A similarity of 100% (that is 1) between two sentences means
that the sentences are likely identical.

When using the "all-mpnet-base-v2" SentenceTransformer the sentences 1
and 3 from the example above have a similarity of 55 % percent to each
other, whereas the similarity of the sentences 2 and 3 lies at only 5 %.

The embeddings we create are stored in a faiss vectorstore, as they provide
a fast method for searching for semanticly similar vectores.

Please consult the guide directory for the tutorial or more detailed
information about sentence embeddings and faiss vectorstores.

# Installation instructions

## Neutral whole-document indexes

`embedding.index_builder.build_index` accepts exact `IndexDocument` values and
an injected batched encoder. It validates source text, source section hashes,
code-point spans and duplicate document identities before encoding; the existing
`DocumentIndex` validates vectors before atomically replacing the export. An
encoder failure leaves the previous file intact. There is no database access.

The schema-2 manifest includes model ID, exact caller-supplied checkpoint version,
preprocessing identity, dimension and explicit vector-to-source mappings. Each
vector maps to one opaque document key, scoped document/revision/full-text hash,
the complete embedded document span, and source section IDs/spans/hashes. Queries
resolve that mapping to the caller's document keys and compare the exact document
hash against eligibility. Ranking remains whole-document cosine similarity;
section mappings are provenance, not separate section vectors. Unicode offsets
are half-open Python code-point offsets.

Version 0.3.0 deliberately rejects the prior schema-1 derived files with a rebuild
instruction. Rebuild those disposable indexes from exact sources; do not relabel
the old payload or copy numeric RG vector IDs into neutral source mappings. The
one-time path for that rebuild is below. The
legacy RG/FAISS entry points and external source data are outside this change.

The base package remains standard-library-only. `pip install 'embedding[encode]'`
installs the optional SentenceTransformer dependency for `LocalSentenceTransformer`.
This adapter uses the same `SentenceTransformer.encode` API as the existing
builders, requires an existing local model directory, sets `local_files_only=True`
and disables remote model code. It never downloads a checkpoint. The caller must
provide an immutable checkpoint identity that matches those local files, and must
change that identity when the model/configuration changes. The `build` extra is
still available for the legacy FAISS and Mongo workflows.

## Extras and import boundaries

| Install | Adds | Needed for |
|---|---|---|
| `embedding` | nothing (standard library) | abbreviation expansion, document index queries and writes |
| `embedding[encode]` | sentence-transformers (with torch) | `LocalSentenceTransformer`, building indexes from text |
| `embedding[mongo]` | MongoDBAPI | the MongoDB-backed loaders in `resolve_abbreviations` |
| `embedding[faiss]` | faiss-cpu, numpy | the FAISS index backend; reading v1 FAISS stores during migration |
| `embedding[build]` | `encode`, `mongo`, `faiss`, pandas, xlrd, scikit-learn | the FAISS lemma and sentence flows, rebuilding the abbreviation table |

Importing `embedding`, `embedding.resolve_abbreviations` or the index modules loads no
MongoDBAPI, pandas, FAISS, torch or numpy. Functions that need an extra import it when
called and name the missing extra in their error. `tests/test_import_boundaries.py`
guards this.

**Building the wheel:** `uv build --wheel`. The `uv_build` backend writes every file with the
same mode and time, so one commit builds one wheel, byte for byte, on any machine, provided its
files are checked out as committed: `git -c core.autocrlf=false checkout …`. Git for Windows'
default, `core.autocrlf=true`, would write CRLF into it.

**Three ways to query** an index (`DocumentIndex.load(path, revision)`), all ranked by
cosine, ties by document key:

| Query by | Call |
|---|---|
| an indexed document | `index.similar(query_key, query_text_sha256, eligible, limit)`; skips the query document |
| a vector | `index.similar_to_vector(vector, eligible, limit, exclude=())`; the vector must come from the index's model |
| free text | `embedding.indexing.query.similar_to_text(index, text, embedder=…, model_id=…, model_version=…, eligible=…, limit=…)`; refuses an embedder whose model identity differs from the index's |

`eligible` maps document keys to the text SHA-256 the caller expects, so a stale
vector never matches; for vector and text queries `None` means every indexed document
(`index.document_text_hashes`). Free text must get the same preprocessing as the
indexed texts, for example abbreviation expansion with the same table.

**Bounds.** Each search takes `bounds=SearchBounds(max_results=100,
max_candidates=10_000)`; these defaults are the previous fixed limits: at most 100
results from at most 10,000 eligible documents per search. Raise them per call when
needed. Scoring is a pure-Python dot product per candidate, about half a second for 10,000
documents of 768 dimensions on a desktop CPU. Such an index is about 160 MB of JSON
and takes about 10 s to load; corpus-wide search over far more documents needs FAISS or
an approximate index.

**Incremental builds and the index manifest.** `embedding.indexing.incremental` builds
and updates an index by stable document key and content digest:

- `build_document_index(path, documents, embedder=…, identity=…)` writes a new index of
  exactly these documents;
- `update_document_index(path, documents, embedder=…, identity=…, remove=[…])` embeds only
  documents that are new or whose text SHA-256 changed, keeps the stored vectors of
  unchanged ones byte for byte, keeps documents it was not given and drops `remove`. An
  update that changes nothing leaves the index and its revision as they were. Without an
  index it builds one.

Both return what they did (`encoded`, `reused`, `kept`, `removed`) and write
`<index stem>.manifest.json` next to the index:

| Field | Meaning |
|---|---|
| `index_file`, `index_revision` | the index this manifest describes |
| `model_id`, `model_version`, `dimension` | the model and checkpoint revision |
| `preprocessing_version`, `abbreviation_table` | the preprocessing; `preprocessing_version_for(base, table)` puts the table digest into it, so the index revision changes with the table |
| `package` | `name`, `version` and, for Git installs (PEP 610), `source_commit` |
| `documents` | document key → SHA-256 of the embedded text |

`IndexIdentity(model_id, model_version, dimension, preprocessing_version,
abbreviation_table)` is what all vectors of an index share. An update with another
identity, or of an index without a manifest, raises `IndexIdentityMismatch`; build a new
index instead. A caller records `index_revision` (or the whole manifest) to name exactly
which index answered a query.

**Migrating from v1 stores (one time).** `embedding.indexing.migration.migrate_index`
builds a new index (with manifest) from exact source documents and a v1 vector source:

| v1 source | Reader | A stored vector is reused when |
|---|---|---|
| schema-1 index file (0.2) | `SchemaOneIndexVectors(path, identity=…, legacy_ids=…)` | model ID, model version, dimension and preprocessing equal the new identity, and the stored text SHA-256 equals the document's |
| FAISS store of `lemma_embedding` / `embed_sentence` (`embedding[faiss]`) | `FaissStoreVectors(path, legacy_ids={document key: FAISS ID})` | the caller maps the document to the ID that was embedded from exactly its text |

Before reusing anything, `migrate_index` re-embeds a deterministic sample (16 by default)
with the current model and requires a cosine of at least 0.999 between each sample's
stored and fresh vector. If one fails, no stored vector of that source is used and every
document is embedded on the CPU; `MigrationReport` says which happened. Whole-document
vectors cannot be made from v1's per-sub-entry lemma vectors, so a lemma store is
reusable only where a DMW document is one sub-entry's text (header, space, sub-entry).

```
from embedding.indexing.migration import FaissStoreVectors, migrate_index
report = migrate_index("examples.json", documents,
                       source=FaissStoreVectors("RG_embedded/all-mpnet-base-v2_resolved",
                                                legacy_ids={"doc-1": 10300001001}),
                       embedder=encoder, identity=identity)
report.stored_vectors_used, report.write.encoded, report.seconds
```

`backend=FaissBackend()` writes the new index with the FAISS backend, which suits a
whole corpus. From the command line:
```
embedding index migrate --index out/corpus.faiss --backend faiss \n    --documents in/documents.jsonl --v1-faiss-store RG_embedded/paraphrase-multilingual-mpnet_resolved \n    --legacy-ids in/ids.jsonl --model-cache /path/to/models --model-revision <commit> \n    [--verify-sample 16] [--minimum-cosine 0.999] [--device auto] --output out/migration.json
```
`--legacy-ids` lines hold `document_key` and `faiss_id`. v1's lemma stores number each
sub-entry `<regest ID><three digits>` and embed `header + " " + sub-entry` with
abbreviations expanded, so a document that is exactly that text maps to that ID.
`--schema-one-index` reads a schema-1 index file instead.

Measured with `scripts/migration_benchmark.py` for 1,000 fictional documents of 60 to
200 words with `all-mpnet-base-v2` on the CPU (AMD Ryzen 7 7800X3D, 8 cores, batch size
32): reusing verified FAISS vectors took 4.9 s (16 re-embedded for verification);
re-embedding all 1,000 took 199 s, about 0.2 s per document.

## Command line for sandboxed tools

`embedding index build|update|query` reads and writes files only and prints (or writes
with `--output`) one JSON result. The index commands set `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` and load the model from a cache folder with
`local_files_only`, so they open no network socket and need no credentials. Errors are a
JSON object `{"error": …}` on standard error with exit code 1.

**Pre-fetch the model once at install time** (this step uses the network):
```
embedding model fetch --model-cache /path/to/models
# or, from Python:
from embedding.local_encoder import fetch_model
fetch_model("/path/to/models")   # the default model, ref main
```
The default model is `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`, the
model of v1's production index `paraphrase-multilingual-mpnet_resolved` (768 dimensions).
It is only a default: every command takes `--model-id`, and callers should pass the model
they chose as a parameter. Both print or return the exact commit. The fetch takes only
what the local encoder reads: the configurations and tokenizer of the root and of each
module in `modules.json`, and one copy of the weights (`model.safetensors`, else
`pytorch_model.bin`). ONNX, OpenVINO and TensorFlow exports stay on the hub. The folder uses the
Hugging Face cache layout (`models--<org>--<name>/snapshots/<commit>/`, about 1.1 GB for
the default model, whose repository holds 11 GB) and can be mounted read-only afterwards. `--model-revision <commit>` pins the exact checkpoint;
the default `main` resolves through the cache's own ref, without network.

**Build or update** from a JSON Lines file of documents (one object per line with
`document_key`, `project_id`, `corpus_id`, `document_id`, `revision`, `text` and optional
`segments` of `segment_id`, `start`, `end` in code points):
```
embedding index build  --index out/examples.json --documents in/documents.jsonl \
    --model-cache /path/to/models [--model-revision <commit>] [--expand-abbreviations] \
    [--preprocessing-version <name>] [--batch-size 32] --output out/build.json
embedding index update --index out/examples.json --documents in/changed.jsonl \
    --model-cache /path/to/models [--remove-file in/removed.txt] [same options as build]
```
`--expand-abbreviations` embeds the text expanded with the packaged table, maps segments
onto it and records the table in the manifest and `preprocessing_version`. The result
lists the index identity (revision, model ID and commit, preprocessing, table, package)
and which documents were `encoded`, `reused`, `kept` and `removed`. The manifest is
written next to the index.

**Query** by free text, vector file or indexed document:
```
embedding index query --index out/examples.json --text "…" --model-cache /path/to/models \
    [--eligible in/eligible.jsonl] [--exclude <key>] [--limit 10] \
    [--max-results 100] [--max-candidates 10000] --output out/hits.json
embedding index query --index out/examples.json --vector-file in/vector.json …
embedding index query --index out/examples.json --document <key> …
```
The query reads the model identity and preprocessing from the manifest: a text query
loads exactly the commit the index was built with and expands abbreviations if the index
did. `--eligible` lines hold `document_key` with either `text_sha256` (of the indexed
text) or `text` (preprocessed like the index); without it every indexed document is a
candidate. The result holds the index identity, the query (for text: the text actually
embedded) and `hits` with `document_key`, `score`, `document_id`, `revision` and
`text_sha256`, best first, ties by key.

**FAISS backend for whole corpora.** The JSON index scores in pure Python and suits
up to about 10,000 documents. For a corpus, build with `--backend faiss` (needs the
`faiss` extra) and give the index a `.faiss` name:
```
embedding index build --index out/corpus.faiss --documents in/documents.jsonl \
    --backend faiss [--faiss-factory Flat] [--faiss-metric inner_product] \
    [--device auto] --model-cache /path/to/models
```
It writes the same manifest (with `backend: {kind, factory, metric}`) and the same
per-vector source mappings, and stays incremental by document digest: `update` embeds
only new or changed documents and keeps the other vectors byte for byte. Beside the
`.faiss` search structure it keeps `<stem>.vectors.npy` (L2-normalised float32, the
source of truth) and `<stem>.mapping.json`, whose digest is the `index_revision` and
covers the vector bytes. The default `Flat` searches exactly, so its rankings equal the
JSON index's (cosine, ties by key); any FAISS factory string works, for example
`HNSW32` for approximate search. `query` reads the backend from the manifest, and no
candidate bound applies. Queries run on the CPU (`faiss-cpu`). `--device auto` runs the
model on a GPU when one is there; GPU and CPU vectors may differ in the last digits, so
record the index revision, not the device. From Python: `build_document_index(...,
backend=FaissBackend())` from `embedding.indexing.faiss_backend`.

**From a PEP 723 tool**, pin the package by commit and install with the `encode` extra:
```
# /// script
# dependencies = ["embedding[encode] @ git+https://github.com/HisQu/Embedding@<commit>"]
# ///
```
The repository is private, so the install step needs Git access; the tool run does not.

The offline tests verify production, mapping, eligibility, deterministic ranking
and atomic writes using injected encoders. They do not measure a real model's
semantic retrieval quality.

### Prerequisites
- [Python](https://wiki.python.org/moin/BeginnersGuide/Download) (e.g., from 3.10.1 upwards – see [Python version guide](https://devguide.python.org/versions/))  
- [Git](https://git-scm.com/)  

### Step by Step:
1. Clone this repository to your local device.  
   **Alternatively:** If you don't have Git installed, download the project as a .zip file and extract all data into a folder.
   ```
   git clone https://github.com/HisQu/Embedding.git
   cd Embedding
   ```
2. [Create and activate a virtual environment](https://github.com/HisQu/.github-private/tree/main/coding-practices/PythonVENV) in your project folder.
   ```
   # Create the virtual environment
   python -m venv venv
   # Activate it (on macOS/Linux)
   source venv/bin/activate
   # Or on Windows
   \venv\Scripts\activate
   ```
3. Install the query-only package, or include an extra (see [Extras and import boundaries](#extras-and-import-boundaries)). This project uses `pyproject.toml` to manage dependencies:
   ```
   pip install -e .
   pip install -e '.[build]'
   ```
   The first command installs the standard-library `embedding.document_index` query API without heavy dependencies. Use the second command for all existing embedding builders, legacy similarity searches and the tests below. The `-e` flag installs the package in editable mode.
   Should the installation fail due to the MongoDBAPI installation you try to install it locally, follow its installation instructions
   and change the path in the Embedding pytoml to your local path
4. Set up your [``.env file``](https://github.com/HisQu/.github-private/tree/main/coding-practices/DotEnv) with the necessary Environmental Variables. Never commit .env files → always
   protect them with .gitignore (e.g. for Mongo DB)
```
MONGO_URI="mongodb://<username>:<password>@<serverIP>/UserData"

ASSISTANT_ID=use_default
MONGO_DB="UserData"
RG_RAW_COLLECTION="RG_raw"
ANNOTATION_COLLECTION="annotations"
ONTOLOGIES_COLLECTION="ontologies"  
```
5. Run the test files from the src/tests directory
```
python .\src\tests\test_abbreviation.py
python .\src\tests\test_lemma_funtionalities.py
python .\src\tests\test_sentence_functionalities.py
```

# Functionalities
Due to the structure of the RG entries we implemented the embedding and
similarity search for two different data types: Lemmas and Sentences.
A lemma contains a header and one or more subentries, that each are
read by concatinating $<header_text> + <subentry_text>,$ whereas a
sentence just is a string that stands on its own.

## Lemmas (Build for RG Entries)
### Resolving Abbreviations
**The table** (`eindeutigeAbk.json`) ships inside the package as
`embedding/abbreviations/data/eindeutigeAbk.json` and is read with
`importlib.resources`, so an installed package (wheel or `pip install git+…`) contains
it. `load_packaged_table()` returns it with an identity to record in provenance:
```
from embedding.abbreviations import load_packaged_table
table = load_packaged_table()
table.identity.to_dict()  # {"name": "rg-abbreviations", "version": "1", "sha256": "c9dbf88f…"}
table.as_mapping()        # the v1 JSON shape that resolve_text_with_abbreviations takes
```
The digest is the SHA-256 of the table's canonical JSON (entries in application order,
no whitespace), so line endings and indentation do not change it. Loading checks it
against `PACKAGED_TABLE_SHA256`. When `abk_finden()` writes a new table, bump
`PACKAGED_TABLE_VERSION` and `PACKAGED_TABLE_SHA256` in
`src/embedding/abbreviations/table.py` in the same commit. `abk_finden()` needs the
`build` extra; its sources `RGAbkVerz.xls` and `Dioc-Abkuerzungen.txt` stay in
`src/data/meta/`.

**Expanding with a source map.** `expand_abbreviations(text, table)` applies v1's rules
(whole words, case-insensitive, longest entries first, full stops put back) and returns
an `Expansion`:

| Field | Meaning |
|---|---|
| `expanded_text` | identical to `resolve_text_with_abbreviations(text, table.as_mapping())` |
| `source_map` | `SourceSpan`s that partition the expanded text; each maps `[expanded_start, expanded_end)` to `[original_start, original_end)` of the original text. `copy`: equal text; `expansion`: an abbreviation was replaced; `inserted`: a full stop put back where the original had none (empty original span) |
| `applied` | each replacement in order: table key, abbreviation, matched text, expansion and the original span it replaced |

`expansion.original_span(start, end)` maps any expanded span (a hit, an annotation, a
quote) back to the smallest original span that covers it. Offsets are Python code-point
offsets. Record `table.identity` next to the result.
```
from embedding.abbreviations import expand_abbreviations, load_packaged_table
expansion = expand_abbreviations("Petrus can. eccl. Fictiv.", load_packaged_table())
expansion.expanded_text, [span.to_dict() for span in expansion.source_map]
```
`resolve_text_with_abbreviations(text, abk_data)` stays as a thin wrapper that returns
the text only.

Resolving the abreviations used in the lemmas may lead to embeddings
with a greater quality.

**Example resolved lemma**
```
{
  "id": "10300002",
  "header": "Albericus archidiac. Poznan. ac nuntius et secr. Wladislai regis Polon.",
  "subentries": [
    "salc. cond. 5 apr. 1410 V 339 89v."
  ],
  "resolved_header": "Albericus archidiac. Poznaniensis ac nuntius etas secretarius Wladislai regis Polon.",
  "resolved_subentries": [
    "salc. cond. 5 aprilis 1410 V 339 89v."
  ]
}
```
As can be seen above not all abbreviations are resolved. This is due
to the fact, that not all abbreviations have only one possible
solution.

resolve_abbreviations_for_regest_list_mongodb() tries to resolve the
abbreviations of all input ids and adds their resolved versions to
their entry in the MongoDB

Input:
- regest_ids (List[str]): List of regest IDs to process

Output:
dict: Summary of results

### Embedding
embed_lemma() embeds the individual entries from a MongoDB using a
[Hugging Face models](https://huggingface.co/models) embedding model
and saves them in a FAISS vectorstore. 
As this takes a while, the method examines whether the vectorstore
for the spezific embedding model already exists and only embeds entries
which are not yet in the vectorstore. 
Each lemma has to have an unique id.

Input:
- vs_path (str): Path to the vectorstore, for example:
  "src/RG_embedded/sentence-transformers/all-mpnet-base-v2_resolved". 
  The naming convention for the vectorstores is
  "<model_name>_<(un)resolved>", depending on
  whether the abbreviations in the entries are resolved or not
- model_name (Optional[str]): Official name of the model, incase name
  in vs_path differs from huggingface model (eg name is abbreviated)
- mean_pooling (bool): If True: mean pooling, else: max pooling

Output:
None: Creates/updates FAISS index file

Example:
```
# Creates a vectorstore using resolved abbreviations and the
# "all-mpnet-base-v2" model
# Regest entries are taken from MongoDB spezified in env file
from src.embedding.lemma_embedding import embed_lemma
embed_lemma("src/RG_embedded/all-mpnet-base-v2_resolved")
```

### Similarity search
search_lemma() retrieves the top-N most similar entries to a
given lemma id from the specified search space. This method treats each
subentry (sublemma) of the inquiry ID as its own search vector.
Depending on whether return_lemmas is true or false the found sublemmas
are either merged via a selection logic or just returned in their
similarity score sequence. Simply put searching for lemmas means, that
each lemma will appear at most ones in the results, whereas searching
for subentries may lead to multiple subentries of one lemma appearing.

Input:
- input_id (str): lemma id, needs to be in the vectorstore.
  If not: try sentence_search instead
- vs_path (str): Path to the vectorstore, for example:
  "src/RG_embedded/all-mpnet-base-v2_resolved"
- n (int): number of hits to return
- search_space (list[str]|None): Ids within the store that should be
  looked at
- return_lemma (bool): Determines whether results are treated like
  lemmas or sentences

Output:
$<SimilaritySearchResults>$ object, defined in search_classes.py
Contains a list[tuple[str, float]] that can be retrieved with
get_results(). Each tuple contains a lemma, its subentry that
produced the similarity score as well as the score

Example:
```
# Searches for the 10 most similar ids to input_id in the vectorstore
# Result is dependent on the vectorstore contents
from src.embedding.lemma_similarity_search import search_lemma
id = "10300001" # Id must be in vectorstore
search_lemma(id, "src/RG_embedded/all-mpnet-base-v2_resolved", 10).get_result()
```

## Sentences
### Embedding
embed_sentence() embeds the entries of a list[str]. The data
divition in "sentences" should happen upstream, as the best divition
method is highly dependent on the data.
The new embedding data will be appended to the vectorstore in case it
already exists.

Input:
- data (list[str]): Each string will be embedded and added to the
  store
- vs_path (str): Path to the vectorstore, for example:
  "src/vectorstores/all-mpnet-base-v2"
- model_name (Optional[str]): Official name of the model, incase name
  in vs_path differs from huggingface model
- mean_pooling (bool): If True: mean pooling, else: max pooling

Output:
None: Creates/updates FAISS index file

Example:
```
from src.embedding.sentence_embedding import embed_sentence
text_lst = ["I have a car", "I love sunshine", "Tommorow I will be going to the swimming pool", "You are cooking"]
embed_sentence(text_lst, "src/vectorstores/all-mpnet-base-v2")
```

### Similarity Search
search_sentence() retrieves the top-N most similar entries to a given
sentence. The sentence will not be added to the vector store.

Sentence similarity can also be performed on a vector store containing
rg volumes. When performing the search on rg volumes you must set
lemma_structure to true and can either search for lemmas or subentries.

Input:
- sentence (str): Sentence for which to search for similar sentences
- index_path (Path): Path to the vectorstore
- n (int): number of hits to return
- model (SentenceTransformer): Used to embed the input sentence
- search_space (list[str]|None): Ids within the store that
  should be looked at
- lemma_structure (bool): Tells the code whether the data is in a lemma
  format
- return_lemma (bool): Only important if lemma_structure is true.
  Decides if lemmas or subentries are returned

Output:
$<SimilaritySearchResults>$ object, defined in search_classes.py
Contains a list[tuple[str, str, float]] that can be retrieved with
get_results(). Each tuple contains a lemma, its subentry that
produced the similarity score as well as the score.
If the data is not in the lemma format the subentry_id will be None

Example:
```
from src.embedding.sentence_similarity_search import search_sentence
sentence = 'The weather is great today'
search_sentence(sentence, "src/vectorstores/all-mpnet-base-v2", 10).get_result()
```
Returns:
```
[('1', 0.46534), ('2', 0.41242), ('3', 0.22333), ('0', 0.1465)]
```
