"""A FAISS backend for whole-document indexes: corpus-sized sets (needs the `faiss` extra).

An index at `<stem>.faiss` is three files plus the shared manifest:

- `<stem>.vectors.npy`: the L2-normalised float32 vectors, one row per vector ID in
  sorted order. They are the source of truth: an update keeps them byte for byte.
- `<stem>.faiss`: the search structure, made from those rows with a FAISS factory
  string (default `Flat`, exact search) and a metric (default inner product, which on
  normalised vectors is the cosine).
- `<stem>.mapping.json`: canonical JSON naming the model, preprocessing, factory, metric,
  each row's vector ID, source mapping and text hash, and the SHA-256 of the vector bytes.
  Its digest is the `index_revision`, so the revision covers the vectors exactly.

Searching ranks by cosine, ties by document key, as the JSON index does. FAISS returns a
few more hits than asked (`TIE_MARGIN`) so ties at the cut are ordered by key, too.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from types import MappingProxyType
from typing import Any, Collection, Mapping, Sequence

from ..document_index import DEFAULT_SEARCH_BOUNDS, Hit, SearchBounds, SearchResult
from ..index_provenance import VectorReference, require_index_identifier
from .backends import StoredVectors
from .manifest import IndexIdentity

MAPPING_SCHEMA = "embedding-faiss-index/1"
METRICS = ("inner_product", "l2")
DEFAULT_FACTORY = "Flat"
DEFAULT_METRIC = "inner_product"
TIE_MARGIN = 32


def mapping_path(index_path: str | Path) -> Path:
    return Path(index_path).with_suffix(".mapping.json")


def vectors_path(index_path: str | Path) -> Path:
    return Path(index_path).with_suffix(".vectors.npy")


@dataclass(frozen=True)
class FaissBackend:
    factory: str = DEFAULT_FACTORY
    metric: str = DEFAULT_METRIC

    def __post_init__(self) -> None:
        if self.metric not in METRICS:
            raise ValueError(f"FAISS metric must be one of {METRICS}")
        if not self.factory or not self.factory.isprintable():
            raise ValueError("FAISS factory must be a printable factory string")

    @classmethod
    def from_description(cls, description: Mapping[str, object]) -> FaissBackend:
        factory, metric = description.get("factory"), description.get("metric")
        if not isinstance(factory, str) or not isinstance(metric, str):
            raise ValueError("a FAISS backend names its factory and metric")
        return cls(factory, metric)

    def describe(self) -> Mapping[str, object]:
        return MappingProxyType({"kind": "faiss", "factory": self.factory, "metric": self.metric})

    def write(self, path: str | Path, identity: IndexIdentity,
              references: Mapping[str, VectorReference],
              vectors: Mapping[str, Sequence[float]]) -> str:
        np, faiss = _numpy(), _faiss()
        ids = sorted(references)
        if set(ids) != set(vectors):
            raise ValueError("every vector requires one explicit source mapping")
        matrix = np.asarray([vectors[vid] for vid in ids], dtype="float32").reshape(
            len(ids), identity.dimension)
        if not np.isfinite(matrix).all():
            raise ValueError("vectors must be finite numbers")
        norms = np.linalg.norm(matrix, axis=1)
        if (norms == 0).any():
            raise ValueError("vectors must have a positive norm")
        matrix = np.ascontiguousarray(matrix / norms[:, None], dtype="float32")
        payload = self._payload(identity, ids, references, _sha256(matrix.tobytes()))
        revision = _digest(payload)
        index = self._search_structure(matrix)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # The mapping goes last: it names the revision, so a reader never pairs it with
        # vectors of another write.
        _replace(vectors_path(target), lambda file: np.save(file, matrix, allow_pickle=False))
        _replace(target, lambda file: file.write(
            faiss.serialize_index(index).tobytes()))
        _replace(mapping_path(target), lambda file: file.write(
            _canonical({"index_revision": revision, **payload})))
        return revision

    def read(self, path: str | Path, revision: str) -> StoredVectors:
        loaded = FaissDocumentIndex.load(path, revision)
        return StoredVectors(loaded.references,
                             {vid: loaded.row_vector(row) for row, vid in enumerate(loaded.ids)})

    def load(self, path: str | Path, revision: str) -> FaissDocumentIndex:
        loaded = FaissDocumentIndex.load(path, revision)
        if (loaded.factory, loaded.metric) != (self.factory, self.metric):
            raise ValueError("the FAISS index was made with another factory or metric")
        return loaded

    def _payload(self, identity: IndexIdentity, ids: Sequence[str],
                 references: Mapping[str, VectorReference], vectors_sha256: str,
                 ) -> dict[str, object]:
        return {
            "schema": MAPPING_SCHEMA, "model_id": identity.model_id,
            "model_version": identity.model_version,
            "preprocessing_version": identity.preprocessing_version,
            "dimension": identity.dimension, "factory": self.factory, "metric": self.metric,
            "rows": list(ids),
            "references": {vid: references[vid].to_dict() for vid in ids},
            "vectors_sha256": vectors_sha256,
        }

    def _search_structure(self, matrix: Any) -> Any:
        faiss = _faiss()
        metric = (faiss.METRIC_INNER_PRODUCT if self.metric == "inner_product"
                  else faiss.METRIC_L2)
        index = faiss.index_factory(int(matrix.shape[1]), self.factory, metric)
        if not index.is_trained:
            index.train(matrix)
        index.add(matrix)
        return index


class FaissDocumentIndex:
    """A loaded FAISS index with the same query surface as `DocumentIndex`."""

    def __init__(self, path: Path, mapping: dict[str, object], revision: str) -> None:
        np, faiss = _numpy(), _faiss()
        if mapping.get("schema") != MAPPING_SCHEMA:
            raise ValueError(f"not a FAISS index mapping of schema {MAPPING_SCHEMA}")
        if _digest(mapping) != revision:
            raise ValueError("FAISS index revision does not match its mapping")
        for name in ("model_id", "model_version", "preprocessing_version"):
            require_index_identifier(mapping.get(name))
        rows, raw_references = mapping.get("rows"), mapping.get("references")
        dimension = mapping.get("dimension")
        if not isinstance(rows, list) or not isinstance(raw_references, dict) \
                or set(rows) != set(raw_references) or type(dimension) is not int:
            raise ValueError("FAISS index mapping needs rows, references and a dimension")
        matrix = np.load(vectors_path(path), allow_pickle=False)
        if matrix.dtype != np.float32 or matrix.shape != (len(rows), dimension) \
                or _sha256(np.ascontiguousarray(matrix).tobytes()) != mapping["vectors_sha256"]:
            raise ValueError("FAISS index vectors differ from those its mapping names")
        index = faiss.deserialize_index(np.frombuffer(path.read_bytes(), dtype="uint8"))
        if index.ntotal != len(rows) or index.d != dimension:
            raise ValueError("FAISS search structure differs from its vectors")
        references = {vid: VectorReference.parse(raw_references[vid]) for vid in rows}
        self.revision = revision
        self.model_id = mapping["model_id"]
        self.model_version = mapping["model_version"]
        self.preprocessing_version = mapping["preprocessing_version"]
        self.dimension = dimension
        self.factory = str(mapping["factory"])
        self.metric = str(mapping["metric"])
        self.ids: tuple[str, ...] = tuple(rows)
        self._matrix = matrix
        self._index = index
        self.references: Mapping[str, VectorReference] = MappingProxyType(references)
        self.document_vectors: Mapping[str, str] = MappingProxyType(
            {reference.document.document_key: vid for vid, reference in references.items()})
        self._rows = {vid: row for row, vid in enumerate(rows)}

    @classmethod
    def load(cls, path: str | Path, revision: str) -> FaissDocumentIndex:
        target = Path(path)
        mapping = json.loads(mapping_path(target).read_text(encoding="utf-8"))
        if not isinstance(mapping, dict) or mapping.pop("index_revision", None) != revision:
            raise ValueError("FAISS index revision metadata mismatch")
        return cls(target, mapping, revision)

    @property
    def document_text_hashes(self) -> Mapping[str, str]:
        return MappingProxyType({key: self.references[vid].document.text_sha256
                                 for key, vid in self.document_vectors.items()})

    def row_vector(self, row: int) -> list[float]:
        return [float(value) for value in self._matrix[row]]

    def similar(
        self, query_id: str, query_text_sha256: str, eligible: Mapping[str, str], limit: int, *,
        bounds: SearchBounds = DEFAULT_SEARCH_BOUNDS,
    ) -> SearchResult:
        """Rank eligible documents against an indexed query document, skipping the query."""
        _check_limit(limit, bounds)
        vid = self.document_vectors.get(query_id)
        if limit and eligible and (
                vid is None or self.references[vid].document.text_sha256 != query_text_sha256):
            return SearchResult((), "missing_query_vector")
        if vid is None:
            return SearchResult((), "no_eligible_candidates")
        return self._rank(self._matrix[self._rows[vid]], eligible, limit, {query_id})

    def similar_to_vector(
        self, vector: Sequence[float], eligible: Mapping[str, str] | None, limit: int, *,
        exclude: Collection[str] = (), bounds: SearchBounds = DEFAULT_SEARCH_BOUNDS,
    ) -> SearchResult:
        """Rank documents against a vector of this index's model; `eligible=None` means
        every indexed document. Unlike the JSON index, no candidate bound applies."""
        _check_limit(limit, bounds)
        np = _numpy()
        query = np.asarray(vector, dtype="float32")
        if query.shape != (self.dimension,) or not np.isfinite(query).all():
            raise ValueError(f"query vector needs dimension {self.dimension}")
        norm = float(np.linalg.norm(query))
        if norm == 0:
            raise ValueError("query vector must have a positive finite norm")
        return self._rank(query / norm, eligible, limit, exclude)

    def _rank(self, query: Any, eligible: Mapping[str, str] | None, limit: int,
              exclude: Collection[str]) -> SearchResult:
        np, faiss = _numpy(), _faiss()
        allowed = [
            self._rows[vid] for key, vid in self.document_vectors.items()
            if key not in exclude and (
                eligible is None
                or eligible.get(key) == self.references[vid].document.text_sha256)
        ]
        if limit == 0 or not allowed or (eligible is not None and not eligible):
            return SearchResult((), "no_eligible_candidates")
        wanted = min(len(allowed), limit + TIE_MARGIN)
        parameters = None
        if len(allowed) < len(self.ids):
            parameters = faiss.SearchParameters(
                sel=faiss.IDSelectorBatch(np.asarray(sorted(allowed), dtype="int64")))
        scores, rows = self._index.search(
            np.ascontiguousarray(query.reshape(1, -1), dtype="float32"), wanted,
            params=parameters)
        hits = [
            Hit(self.references[self.ids[row]].document.document_key, self._score(score))
            for score, row in zip(scores[0], rows[0]) if row >= 0
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.document_id))
        return SearchResult(tuple(hits[:limit]))

    def _score(self, raw: float) -> float:
        """The cosine: inner product directly, squared L2 of unit vectors as 1 - d/2."""
        return float(raw) if self.metric == "inner_product" else 1.0 - float(raw) / 2.0


def _check_limit(limit: int, bounds: SearchBounds) -> None:
    if type(limit) is not int or not 0 <= limit <= bounds.max_results:
        raise ValueError(f"result limit must be between 0 and {bounds.max_results}")


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _digest(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(_canonical(dict(payload))).hexdigest()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _replace(target: Path, write: Any) -> None:
    """Write through a temporary file in the same folder, then replace atomically."""
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent,
                                         prefix=f".{target.name}.", delete=False) as output:
            temporary = output.name
            write(output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def _faiss() -> Any:
    return _optional("faiss")


def _numpy() -> Any:
    return _optional("numpy")


def _optional(name: str) -> Any:
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        raise RuntimeError("the FAISS index backend requires the optional embedding[faiss] "
                           "extra") from None
