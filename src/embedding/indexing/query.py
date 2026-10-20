"""Free-text queries against a document index, embedded with the index's own model."""

from __future__ import annotations

from typing import Collection, Mapping

from ..document_index import DEFAULT_SEARCH_BOUNDS, SearchBounds, SearchResult
from ..index_builder import BatchEmbedder
from .backends import SearchableIndex


def similar_to_text(
    index: SearchableIndex, text: str, *, embedder: BatchEmbedder, model_id: str,
    model_version: str, eligible: Mapping[str, str] | None, limit: int,
    exclude: Collection[str] = (), bounds: SearchBounds = DEFAULT_SEARCH_BOUNDS,
) -> SearchResult:
    """Embed `text` and rank eligible documents against it.

    `model_id` and `model_version` name the embedder's model and must equal the
    index's, so a query is never compared with vectors of another model. The text must
    have had the same preprocessing as the indexed texts (for example abbreviation
    expansion with the same table).
    """
    if (model_id, model_version) != (index.model_id, index.model_version):
        raise ValueError(
            f"query model {model_id}@{model_version} differs from the index model "
            f"{index.model_id}@{index.model_version}")
    if not text:
        raise ValueError("query text must not be empty")
    encoded = embedder.encode([text])
    if len(encoded) != 1:
        raise ValueError("embedding encoder returned an incomplete batch")
    return index.similar_to_vector(encoded[0], eligible, limit, exclude=exclude, bounds=bounds)
