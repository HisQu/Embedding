"""The index manifest: which model, preprocessing, table, package and documents made an index.

It sits next to the index as `<index stem>.manifest.json` and names the index by its
`index_revision`, so a caller can record exactly which index answered a query.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ..abbreviations.table import TableIdentity
from ..index_provenance import require_index_identifier

MANIFEST_SCHEMA = "embedding-index-manifest/1"
PACKAGE_NAME = "embedding"
JSON_BACKEND = MappingProxyType({"kind": "json"})
"""The backend of manifests written before backends existed: the schema-2 JSON index."""


def manifest_path(index_path: str | Path) -> Path:
    return Path(index_path).with_suffix(".manifest.json")


@dataclass(frozen=True)
class PackageIdentity:
    """The installed package; `source_commit` is set when it was installed from Git."""

    name: str
    version: str
    source_commit: str | None

    @classmethod
    def installed(cls) -> PackageIdentity:
        try:
            distribution = metadata.distribution(PACKAGE_NAME)
        except metadata.PackageNotFoundError:
            raise RuntimeError("the embedding package is not installed; install it to "
                               "record its version in index manifests") from None
        return cls(PACKAGE_NAME, distribution.version, _source_commit(distribution))

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "version": self.version, "source_commit": self.source_commit}


@dataclass(frozen=True)
class IndexIdentity:
    """What every vector of one index shares; an update must keep all of it."""

    model_id: str
    model_version: str
    dimension: int
    preprocessing_version: str
    abbreviation_table: TableIdentity | None = None

    def __post_init__(self) -> None:
        for value in (self.model_id, self.model_version, self.preprocessing_version):
            require_index_identifier(value)
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError("embedding dimension must be positive")

    def to_dict(self) -> dict[str, object]:
        return {"model_id": self.model_id, "model_version": self.model_version,
                "dimension": self.dimension, "preprocessing_version": self.preprocessing_version,
                "abbreviation_table": (self.abbreviation_table.to_dict()
                                       if self.abbreviation_table else None)}


def preprocessing_version_for(base: str, table: TableIdentity | None) -> str:
    """Name the preprocessing so the index revision changes with the abbreviation table."""
    require_index_identifier(base)
    if table is None:
        return base
    return f"{base}+abbreviations:{table.name}@{table.version}:{table.sha256}"


@dataclass(frozen=True)
class IndexManifest:
    index_file: str
    index_revision: str
    identity: IndexIdentity
    package: PackageIdentity
    documents: Mapping[str, str]  # document key -> SHA-256 of the embedded text
    backend: Mapping[str, object] = JSON_BACKEND
    """How the vectors are stored and searched (`embedding.indexing.backends`)."""

    def to_dict(self) -> dict[str, object]:
        return {"schema": MANIFEST_SCHEMA, "index_file": self.index_file,
                "index_revision": self.index_revision, **self.identity.to_dict(),
                "backend": dict(self.backend),
                "package": self.package.to_dict(), "document_count": len(self.documents),
                "documents": dict(sorted(self.documents.items()))}

    @classmethod
    def from_dict(cls, value: object) -> IndexManifest:
        if not isinstance(value, dict) or value.get("schema") != MANIFEST_SCHEMA:
            raise ValueError(f"not an index manifest of schema {MANIFEST_SCHEMA}")
        try:
            return cls._from_fields(value)
        except (KeyError, TypeError) as error:
            raise ValueError(f"index manifest is malformed: {error}") from None

    @classmethod
    def _from_fields(cls, value: dict[str, object]) -> IndexManifest:
        table = value["abbreviation_table"]
        package = value["package"]
        documents = value["documents"]
        backend = value.get("backend", JSON_BACKEND)
        if not isinstance(package, dict) or not isinstance(documents, dict) \
                or not isinstance(backend, Mapping) or len(documents) != value["document_count"]:
            raise ValueError("index manifest package, backend or documents are malformed")
        return cls(
            index_file=str(value["index_file"]), index_revision=str(value["index_revision"]),
            identity=IndexIdentity(
                str(value["model_id"]), str(value["model_version"]),
                _integer(value["dimension"]), str(value["preprocessing_version"]),
                TableIdentity(**table) if isinstance(table, dict) else None),
            package=PackageIdentity(**package),
            documents=MappingProxyType({str(key): str(sha) for key, sha in documents.items()}),
            backend=MappingProxyType(dict(backend)),
        )


def write_manifest(index_path: str | Path, manifest: IndexManifest) -> Path:
    """Atomically write the manifest next to its index."""
    target = manifest_path(index_path)
    data = json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent,
                                         prefix=f".{target.name}.", delete=False) as output:
            temporary = output.name
            output.write(data.encode("utf-8"))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)
    return target


def read_manifest(index_path: str | Path) -> IndexManifest:
    return IndexManifest.from_dict(
        json.loads(manifest_path(index_path).read_text(encoding="utf-8")))


def _integer(value: object) -> int:
    if type(value) is not int:
        raise TypeError("dimension must be an integer")
    return value


def _source_commit(distribution: metadata.Distribution) -> str | None:
    """The Git commit from PEP 610 `direct_url.json`, if the install recorded one."""
    text = distribution.read_text("direct_url.json")
    if not text:
        return None
    vcs_info = json.loads(text).get("vcs_info")
    commit = vcs_info.get("commit_id") if isinstance(vcs_info, dict) else None
    return commit if isinstance(commit, str) else None
