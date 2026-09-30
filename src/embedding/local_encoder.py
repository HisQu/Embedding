"""Optional local-only adapter for the package's existing SentenceTransformer encoder."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Sequence, cast

from .index_builder import validate_batch_size


class LocalSentenceTransformer:
    def __init__(self, model_path: str | Path, *, device: str = "cpu",
                 batch_size: int = 32) -> None:
        path = Path(model_path).resolve()
        if not path.is_dir():
            raise ValueError("embedding model must be an existing local directory; provision a checkpoint first")
        validate_batch_size(batch_size)
        try:
            model_type = import_module("sentence_transformers").SentenceTransformer
        except ModuleNotFoundError as error:
            if error.name != "sentence_transformers":
                raise
            raise RuntimeError("local model encoding requires the optional embedding[encode] extra") from None
        self._model = model_type(str(path), device=device, local_files_only=True,
                                 trust_remote_code=False)
        self._batch_size = batch_size

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        values = self._model.encode(list(texts), batch_size=self._batch_size,
                                    show_progress_bar=False, convert_to_numpy=True)
        return cast(list[list[float]], values.tolist())
