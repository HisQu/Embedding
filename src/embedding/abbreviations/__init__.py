"""Abbreviation tables and their expansion; standard library only."""

from .expansion import (
    AppliedAbbreviation,
    Expansion,
    SourceSpan,
    expand_abbreviations,
    expand_with_entries,
)

from .table import (
    PACKAGED_TABLE_NAME,
    PACKAGED_TABLE_SHA256,
    PACKAGED_TABLE_VERSION,
    Abbreviation,
    AbbreviationTable,
    LegacyTableMapping,
    TableIdentity,
    entries_from_mapping,
    load_packaged_table,
    table_sha256,
)

__all__ = [
    "AppliedAbbreviation", "Expansion", "SourceSpan", "expand_abbreviations",
    "expand_with_entries", "entries_from_mapping",
    "PACKAGED_TABLE_NAME", "PACKAGED_TABLE_SHA256", "PACKAGED_TABLE_VERSION",
    "Abbreviation", "AbbreviationTable", "LegacyTableMapping", "TableIdentity",
    "load_packaged_table", "table_sha256",
]
