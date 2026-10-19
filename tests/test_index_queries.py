"""Queries by indexed document, by vector and by free text, with configurable bounds."""

from __future__ import annotations

import pytest

from embedding.document_index import DocumentIndex, SearchBounds
from embedding.index_builder import IndexDocument, build_index
from embedding.index_provenance import DocumentReference, SegmentReference, text_hash
from embedding.indexing.query import similar_to_text

VECTORS = {"north": [1.0, 0.0], "north-east": [1.0, 1.0], "east": [0.0, 1.0],
           "south": [-1.0, 0.0]}


class DirectionEncoder:
    """A fictional two-dimensional model: each text is a compass direction."""

    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        return [VECTORS[text] for text in texts]


def document(text):
    return IndexDocument(
        DocumentReference(text, "project", "corpus", text, "v1", text_hash(text)),
        text, (SegmentReference("document", 0, len(text), text_hash(text)),))


@pytest.fixture
def index(tmp_path):
    path = tmp_path / "index.json"
    revision = build_index(path, [document(text) for text in VECTORS], embedder=DirectionEncoder(),
                           model_id="directions", model_version="1", dimension=2)
    return DocumentIndex.load(path, revision)


def keys(result):
    return [hit.document_id for hit in result.hits]


def test_vector_query_over_all_or_eligible_documents(index):
    assert keys(index.similar_to_vector([2.0, 0.1], None, 4)) == [
        "north", "north-east", "east", "south"]
    assert keys(index.similar_to_vector([2.0, 0.1], None, 2, exclude={"north"})) == [
        "north-east", "east"]
    eligible = {"east": text_hash("east"), "south": text_hash("south")}
    assert keys(index.similar_to_vector([1.0, 0.0], eligible, 5)) == ["east", "south"]
    stale = {"east": "0" * 64}
    assert index.similar_to_vector([1.0, 0.0], stale, 5).reason == "no_candidate_vectors"


@pytest.mark.parametrize("vector", [[1.0], [0.0, 0.0], [float("nan"), 1.0]])
def test_invalid_query_vectors_are_rejected(index, vector):
    with pytest.raises(ValueError, match="query vector"):
        index.similar_to_vector(vector, None, 1)


def test_text_query_uses_the_index_model(index):
    encoder = DirectionEncoder()
    result = similar_to_text(index, "north-east", embedder=encoder, model_id="directions",
                             model_version="1", eligible=None, limit=1, exclude={"north-east"})
    assert encoder.calls == [["north-east"]]
    assert keys(result) == ["east"]  # ties with "north"; ties go by key
    with pytest.raises(ValueError, match="differs from the index model"):
        similar_to_text(index, "north", embedder=encoder, model_id="directions",
                        model_version="2", eligible=None, limit=1)


def test_bounds_are_configurable(index):
    eligible = dict(index.document_text_hashes)
    with pytest.raises(ValueError, match="between 0 and 100"):
        index.similar_to_vector([1.0, 0.0], eligible, 101)
    assert len(index.similar_to_vector([1.0, 0.0], eligible, 101,
                                       bounds=SearchBounds(max_results=200)).hits) == 4
    with pytest.raises(ValueError, match="exceeds 3 documents"):
        index.similar("north", text_hash("north"), eligible, 1,
                      bounds=SearchBounds(max_candidates=3))
    with pytest.raises(ValueError):
        SearchBounds(max_results=0)
