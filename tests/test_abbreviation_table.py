"""The shipped abbreviation table: package data, version and a stable digest."""

from __future__ import annotations

import json

import pytest

from embedding.abbreviations import (
    PACKAGED_TABLE_NAME,
    PACKAGED_TABLE_SHA256,
    PACKAGED_TABLE_VERSION,
    AbbreviationTable,
    load_packaged_table,
    table_sha256,
)

FICTIONAL = {
    "0": {"Abkuerzung": "can. eccl.", "Ausformulierung": "canonicus ecclesie"},
    "1": {"Abkuerzung": "eccl.", "Ausformulierung": "ecclesia"},
}


def test_packaged_table_is_read_from_package_data_with_its_identity():
    table = load_packaged_table()
    assert table.identity.to_dict() == {
        "name": PACKAGED_TABLE_NAME, "version": PACKAGED_TABLE_VERSION,
        "sha256": PACKAGED_TABLE_SHA256,
    }
    assert len(table.entries) == 561
    assert table_sha256(table.as_mapping()) == PACKAGED_TABLE_SHA256


def test_digest_ignores_formatting_but_not_content_or_order():
    digest = table_sha256(FICTIONAL)
    reformatted = json.loads(json.dumps(FICTIONAL, indent=4).replace("\n", "\r\n"))
    assert table_sha256(reformatted) == digest
    changed = {**FICTIONAL, "1": {"Abkuerzung": "eccl.", "Ausformulierung": "ecclesie"}}
    reordered = {"1": FICTIONAL["1"], "0": FICTIONAL["0"]}
    assert table_sha256(changed) != digest
    assert table_sha256(reordered) != digest


@pytest.mark.parametrize("entry", [
    {"Abkuerzung": "eccl."},
    {"Abkuerzung": "eccl.", "Ausformulierung": 3},
    {"Abkuerzung": " . ", "Ausformulierung": "anything"},
])
def test_malformed_entries_are_rejected(entry):
    with pytest.raises(ValueError):
        AbbreviationTable.from_mapping({"0": entry}, name="test", version="1")
