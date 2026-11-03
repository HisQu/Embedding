"""Optional local-only adapter for the package's existing SentenceTransformer encoder."""

from __future__ import annotations

import json
import posixpath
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
# The weights the encoder's torch backend reads, in its order of preference, and every
# weight format a checkpoint repository may carry beside them (TensorFlow, Flax, Rust,
# ONNX, GGUF), which a fetch leaves out.
_ENCODER_WEIGHTS = (".safetensors", ".bin")
_WEIGHT_FORMATS = (*_ENCODER_WEIGHTS, ".h5", ".msgpack", ".ot", ".onnx", ".gguf")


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
    """Download the files of a checkpoint the local encoder reads into `cache_folder`.

    Install time only: this uses the network. A repository may also hold exports for other
    runtimes (ONNX, OpenVINO, TensorFlow) and a second copy of the weights; those stay on
    the hub, so the default model takes about 1.1 GB of its 11 GB.
    """
    try:
        hub = import_module("huggingface_hub")
    except ModuleNotFoundError as error:
        if error.name != "huggingface_hub":
            raise
        raise RuntimeError("fetching a model requires the optional embedding[encode] extra") \
            from None
    info = hub.HfApi().model_info(model_id, revision=revision)
    files = [sibling.rfilename for sibling in info.siblings or ()]
    module_folders: list[str] = []
    if "modules.json" in files:
        listing = hub.hf_hub_download(model_id, "modules.json", revision=info.sha,
                                      cache_dir=str(cache_folder))
        module_folders = [module["path"]
                          for module in json.loads(Path(listing).read_text(encoding="utf-8"))]
    wanted = _encoder_files(files, module_folders)
    if not any(name.endswith(_ENCODER_WEIGHTS) for name in wanted):
        raise RuntimeError(f"model {model_id}@{revision} has no weights the local encoder reads "
                           "(model.safetensors or pytorch_model.bin)")
    path = Path(hub.snapshot_download(model_id, revision=revision, cache_dir=str(cache_folder),
                                      allow_patterns=wanted))
    if path.name != info.sha:
        raise RuntimeError(f"model {model_id}@{revision} moved to another commit during the "
                           "fetch; fetch it again")
    return CachedModel(model_id, path.name, path)


def _encoder_files(repository_files: Sequence[str], module_folders: Sequence[str]) -> list[str]:
    """The files of a checkpoint the local encoder reads.

    `SentenceTransformer` reads the repository's root and the folder of each module its
    `modules.json` names: every configuration and tokenizer file there, and one copy of the
    weights, safetensors where the folder has them, else PyTorch's `.bin` (the order
    transformers and sentence-transformers load them in).
    """
    chosen: list[str] = []
    for folder in {""} | {folder.strip("/") for folder in module_folders}:
        here = [name for name in repository_files if posixpath.dirname(name) == folder]
        weights = ".safetensors" if any(name.endswith(".safetensors") for name in here) else ".bin"
        chosen += [name for name in here
                   if not name.endswith(_WEIGHT_FORMATS) or name.endswith(weights)]
    return sorted(chosen)


class LocalSentenceTransformer:
    def __init__(self, model_path: str | Path, *, device: str = "cpu",
                 batch_size: int = 32) -> None:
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

    @property
    def dimension(self) -> int:
        # Renamed in sentence-transformers 6; 5.x has only the old name.
        method = getattr(self._model, "get_embedding_dimension", None)
        if method is None:
            method = self._model.get_sentence_embedding_dimension
        return int(method())

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        values = self._model.encode(list(texts), batch_size=self._batch_size,
                                    show_progress_bar=False, convert_to_numpy=True)
        return cast(list[list[float]], values.tolist())
