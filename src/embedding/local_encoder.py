"""Optional local-only adapter for the package's existing SentenceTransformer encoder."""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Sequence, cast

from .index_builder import validate_batch_size

# The model of v1's production index `paraphrase-multilingual-mpnet_resolved` (768
# dimensions), built by lemma_embedding.py on abbreviation-expanded text. Only a default:
# callers pass the model as a parameter (`--model-id`), and a model evaluation may
# recommend another.
DEFAULT_MODEL_ID = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

_COMMIT = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class CachedModel:
    """A checkpoint in a Hugging Face cache folder, named by its exact commit."""

    model_id: str
    revision: str
    path: Path


def resolve_cached_model(cache_folder: str | Path, model_id: str = DEFAULT_MODEL_ID,
                         revision: str = "main") -> CachedModel:
    """Find a pre-fetched checkpoint without any network access.

    `cache_folder` is the `cache_dir` it was fetched into (see `fetch_model`); `revision`
    is a commit or a ref such as `main`, which the cache maps to a commit.
    """
    repository = Path(cache_folder) / ("models--" + model_id.replace("/", "--"))
    commit = revision
    if not _COMMIT.fullmatch(revision):
        ref = repository / "refs" / revision
        if not ref.is_file():
            raise ValueError(f"model {model_id}@{revision} is not in {cache_folder}; "
                             "fetch it at install time with `embedding model fetch`")
        commit = ref.read_text(encoding="utf-8").strip()
    snapshot = repository / "snapshots" / commit
    if not snapshot.is_dir():
        raise ValueError(f"model {model_id}@{commit} is not in {cache_folder}; "
                         "fetch it at install time with `embedding model fetch`")
    return CachedModel(model_id, commit, snapshot)


def fetch_model(cache_folder: str | Path, model_id: str = DEFAULT_MODEL_ID,
                revision: str = "main") -> CachedModel:
    """Download a checkpoint into `cache_folder`. Install time only: this uses the network."""
    try:
        hub = import_module("huggingface_hub")
    except ModuleNotFoundError as error:
        if error.name != "huggingface_hub":
            raise
        raise RuntimeError("fetching a model requires the optional embedding[encode] extra") \
            from None
    path = Path(hub.snapshot_download(model_id, revision=revision, cache_dir=str(cache_folder)))
    return CachedModel(model_id, path.name, path)


class LocalSentenceTransformer:
    def __init__(self, model_path: str | Path, *, device: str = "cpu",
                 batch_size: int = 32, chunk_tokens: int | None = None,
                 prompt: str = "") -> None:
        path = Path(model_path).resolve()
        if not path.is_dir():
            raise ValueError("embedding model must be an existing local directory; provision a checkpoint first")
        validate_batch_size(batch_size)
        if device == "auto":
            device = "cuda" if import_module("torch").cuda.is_available() else "cpu"
        try:
            model_type = import_module("sentence_transformers").SentenceTransformer
        except ModuleNotFoundError as error:
            if error.name != "sentence_transformers":
                raise
            raise RuntimeError("local model encoding requires the optional embedding[encode] extra") from None
        self._model = model_type(str(path), device=device, local_files_only=True,
                                 trust_remote_code=False)
        self._batch_size = batch_size
        self._prompt = prompt
        if chunk_tokens is not None and chunk_tokens < 3:
            raise ValueError("chunk_tokens must be at least three")
        self._chunk_tokens = min(chunk_tokens, self._model.max_seq_length) \
            if chunk_tokens is not None else None

    @property
    def dimension(self) -> int:
        # Renamed in sentence-transformers 6; 5.x has only the old name.
        method = getattr(self._model, "get_embedding_dimension", None)
        if method is None:
            method = self._model.get_sentence_embedding_dimension
        return int(method())

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        if self._chunk_tokens is not None:
            from .token_chunks import encode_token_chunks
            values, _ = encode_token_chunks(self._model, texts, cap=self._chunk_tokens,
                                            batch_size=self._batch_size, prompt=self._prompt)
            return cast(list[list[float]], values.tolist())
        values = self._model.encode(list(texts), batch_size=self._batch_size,
                                    show_progress_bar=False, convert_to_numpy=True,
                                    **({"prompt": self._prompt} if self._prompt else {}))
        return cast(list[list[float]], values.tolist())
