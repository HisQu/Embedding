"""Abbreviation tables: entries in application order, a version and a content digest.

The packaged table is v1's `eindeutigeAbk.json`, built by
`embedding.resolve_abbreviations.abk_finden` from `RGAbkVerz.xls` and
`Dioc-Abkuerzungen.txt` with ambiguous solutions left out. A caller records
`table.identity` in its provenance to name exactly which table it used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Mapping

PACKAGED_TABLE_NAME = "rg-abbreviations"
PACKAGED_TABLE_FILE = "eindeutigeAbk.json"
# Bump both when abk_finden writes a new table; load_packaged_table checks the digest.
PACKAGED_TABLE_VERSION = "1"
PACKAGED_TABLE_SHA256 = "c9dbf88f92ee47729982ffeeee8ecfb8ca5bfc4fd4efc4448b0090f404ea6737"

ABBREVIATION_FIELD = "Abkuerzung"
EXPANSION_FIELD = "Ausformulierung"

# v1's JSON shape: {"0": {"Abkuerzung": str, "Ausformulierung": str}, ...}
LegacyTableMapping = Mapping[str, Mapping[str, str]]


def packaged_table_source_path() -> Path:
    """Where `abk_finden` writes the packaged table in a source checkout."""
    return Path(__file__).resolve().parent / "data" / PACKAGED_TABLE_FILE


@dataclass(frozen=True)
class Abbreviation:
    key: str
    abbreviation: str
    expansion: str


@dataclass(frozen=True)
class TableIdentity:
    name: str
    version: str
    sha256: str

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version, "sha256": self.sha256}


@dataclass(frozen=True)
class AbbreviationTable:
    """Entries are applied in this order: v1 sorted them longest first."""

    identity: TableIdentity
    entries: tuple[Abbreviation, ...]

    @classmethod
    def from_mapping(cls, mapping: LegacyTableMapping, *, name: str,
                     version: str) -> AbbreviationTable:
        entries = entries_from_mapping(mapping)
        return cls(TableIdentity(name, version, _sha256(entries)), entries)

    def as_mapping(self) -> dict[str, dict[str, str]]:
        """The v1 JSON shape, as `resolve_text_with_abbreviations` accepts it."""
        return _legacy_mapping(self.entries)


def entries_from_mapping(mapping: LegacyTableMapping) -> tuple[Abbreviation, ...]:
    """Validated entries of a v1-shaped table, in application order."""
    return tuple(_entry(key, value) for key, value in mapping.items())


def table_sha256(mapping: LegacyTableMapping) -> str:
    """SHA-256 of the table's canonical JSON; line endings and spacing do not count."""
    return _sha256(entries_from_mapping(mapping))


@lru_cache(maxsize=1)
def load_packaged_table() -> AbbreviationTable:
    """Read the shipped table through importlib.resources and verify its digest."""
    data = resources.files(__package__).joinpath("data", PACKAGED_TABLE_FILE)
    mapping = json.loads(data.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict):
        raise ValueError("the packaged abbreviation table must be a JSON object")
    table = AbbreviationTable.from_mapping(mapping, name=PACKAGED_TABLE_NAME,
                                           version=PACKAGED_TABLE_VERSION)
    if table.identity.sha256 != PACKAGED_TABLE_SHA256:
        raise ValueError(
            "the packaged abbreviation table differs from its recorded digest; "
            "bump PACKAGED_TABLE_VERSION and PACKAGED_TABLE_SHA256 with the new table")
    return table


def _entry(key: object, value: object) -> Abbreviation:
    if not isinstance(key, str) or not isinstance(value, Mapping) \
            or set(value) != {ABBREVIATION_FIELD, EXPANSION_FIELD}:
        raise ValueError(f"abbreviation entry {key!r} needs exactly "
                         f"{ABBREVIATION_FIELD!r} and {EXPANSION_FIELD!r}")
    abbreviation, expansion = value[ABBREVIATION_FIELD], value[EXPANSION_FIELD]
    if not isinstance(abbreviation, str) or not isinstance(expansion, str):
        raise ValueError(f"abbreviation entry {key!r} must hold strings")
    if not abbreviation.replace(".", "").strip():
        # The pattern would match at every word boundary.
        raise ValueError(f"abbreviation entry {key!r} has no characters besides full stops")
    return Abbreviation(key, abbreviation, expansion)


def _legacy_mapping(entries: tuple[Abbreviation, ...]) -> dict[str, dict[str, str]]:
    return {entry.key: {ABBREVIATION_FIELD: entry.abbreviation, EXPANSION_FIELD: entry.expansion}
            for entry in entries}


def _sha256(entries: tuple[Abbreviation, ...]) -> str:
    canonical = json.dumps(_legacy_mapping(entries), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
