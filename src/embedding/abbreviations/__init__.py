"""Abbreviation tables and their expansion; standard library only."""

from .table import (
    PACKAGED_TABLE_NAME,
    PACKAGED_TABLE_SHA256,
    PACKAGED_TABLE_VERSION,
    Abbreviation,
    AbbreviationTable,
    LegacyTableMapping,
    TableIdentity,
    load_packaged_table,
    table_sha256,
)

__all__ = [
    "PACKAGED_TABLE_NAME", "PACKAGED_TABLE_SHA256", "PACKAGED_TABLE_VERSION",
    "Abbreviation", "AbbreviationTable", "LegacyTableMapping", "TableIdentity",
    "load_packaged_table", "table_sha256",
]
