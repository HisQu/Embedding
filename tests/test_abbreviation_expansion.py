"""Expansion with a source map: v1's exact output plus a map back to the original."""

from __future__ import annotations

import random
import re

import pytest

from embedding.abbreviations import (
    AbbreviationTable,
    expand_abbreviations,
    load_packaged_table,
)
from embedding.resolve_abbreviations import resolve_text_with_abbreviations

FICTIONAL = AbbreviationTable.from_mapping({
    "0": {"Abkuerzung": "can. eccl.", "Ausformulierung": "canonicus ecclesie"},
    "1": {"Abkuerzung": "eccl.", "Ausformulierung": "ecclesia"},
    "2": {"Abkuerzung": "prov.", "Ausformulierung": "provisio"},
    "3": {"Abkuerzung": "et", "Ausformulierung": "etiam"},
}, name="fictional", version="1")


# v1's implementation (main, src/embedding/resolve_abbreviations.py), kept as the oracle.
def reinsert_points(unresolved_text: str, resolved_text: str) -> str:
    '''
    Reinserts "." that had been removed for the regular expression.
    '''
    resolved_text.strip()
    word_list = []
    for word in unresolved_text.replace(',', '').split(' '):
        if word[-1:] == '.' and word != '.' and word not in word_list and re.search(r'\b' + re.escape(word[:-1]) + r'\b', resolved_text):
            split = re.split(r'\b' + re.escape(word[:-1]) + r'\b', resolved_text)
            text = ''
            for n in range(0, len(split) - 1):
                text = text + split[n] + word
            resolved_text = text + split[len(split) - 1]
            word_list += [word]
    return resolved_text


def reference(text: str, abk_data: dict) -> str:
    '''
    Resolves abbreviations in a single text string.
    
    Args:
        text (str): The original text with abbreviations
        abk_data (dict): Dictionary containing abbreviation mappings
    
    Returns:
        str: Text with abbreviations resolved
    '''
    # Logic copied from abk_ersetzen function
    resolved_text = text.replace(".", "")

    for abk in abk_data:
        abk_kurz = r'\b' + abk_data[abk]['Abkuerzung'] + r'\b'
        abk_lang = abk_data[abk]['Ausformulierung']

        resolved_text = re.sub(
            abk_kurz.replace(".", ""),
            abk_lang,
            resolved_text,
            flags=re.IGNORECASE
        )

    return reinsert_points(text, resolved_text)



def assert_map_is_exact(expansion):
    original, expanded = expansion.original_text, expansion.expanded_text
    position = 0
    for span in expansion.source_map:
        assert span.expanded_start == position < span.expanded_end
        position = span.expanded_end
        if span.kind == "copy":
            assert expanded[span.expanded_start:span.expanded_end] == \
                original[span.original_start:span.original_end]
        elif span.kind == "inserted":
            assert expanded[span.expanded_start:span.expanded_end] == "."
            assert span.original_start == span.original_end
        else:
            assert span.original_start < span.original_end
    assert position == len(expanded)
    for applied in expansion.applied:
        assert 0 <= applied.original_start <= applied.original_end <= len(original)


def test_fictional_expansion_maps_back_to_original_offsets():
    text = "Petrus can. eccl. Fictiv. et prov. eccl. Fictiv."
    expansion = expand_abbreviations(text, FICTIONAL)
    assert expansion.expanded_text == reference(text, FICTIONAL.as_mapping())
    assert expansion.expanded_text == (
        "Petrus canonicus ecclesie Fictiv. etiam provisio ecclesia Fictiv.")
    assert_map_is_exact(expansion)
    assert [(a.key, a.matched_text, a.expansion, text[a.original_start:a.original_end])
            for a in expansion.applied] == [
        ("0", "can eccl", "canonicus ecclesie", "can. eccl"),
        ("1", "eccl", "ecclesia", "eccl"),
        ("2", "prov", "provisio", "prov"),
        ("3", "et", "etiam", "et"),
    ]
    start = expansion.expanded_text.index("provisio")
    assert expansion.original_span(start, start + len("provisio")) == (
        text.index("prov."), text.index("prov.") + len("prov"))
    fictiv = expansion.expanded_text.index("Fictiv.")
    assert expansion.original_span(fictiv, fictiv + 7) == (text.index("Fictiv."),
                                                           text.index("Fictiv.") + 7)


def test_full_stop_without_original_counterpart_is_an_inserted_span():
    text = "eccl. eccl"
    expansion = expand_abbreviations(text, AbbreviationTable.from_mapping(
        {"0": {"Abkuerzung": "x.", "Ausformulierung": "y"}}, name="t", version="1"))
    assert expansion.expanded_text == reference(text, {"0": {"Abkuerzung": "x.",
                                                             "Ausformulierung": "y"}})
    assert [span.kind for span in expansion.source_map] == ["copy", "inserted"]
    assert_map_is_exact(expansion)


def test_legacy_function_is_a_thin_wrapper():
    text = "Johannes can. eccl. Fictiv."
    assert resolve_text_with_abbreviations(text, FICTIONAL.as_mapping()) == \
        expand_abbreviations(text, FICTIONAL).expanded_text


@pytest.mark.parametrize("seed", range(40))
def test_packaged_table_output_equals_v1_on_generated_texts(seed):
    table = load_packaged_table()
    mapping = table.as_mapping()
    generator = random.Random(seed)
    abbreviations = [entry.abbreviation for entry in table.entries]
    fillers = ["Johannes", "Fictivus", "de", "1410", "(", ")", ",", "et", "ac", "Lub.",
               "Bened.", "c.", "s.", "x.y.", "..", ".", "Ec", "ECCL.", "é", "\U0001f600"]
    parts = [generator.choice(abbreviations if generator.random() < 0.5 else fillers)
             for _ in range(generator.randint(1, 25))]
    text = generator.choice([" ", "", ", "]).join(parts)
    expansion = expand_abbreviations(text, table)
    assert expansion.expanded_text == reference(text, mapping)
    assert_map_is_exact(expansion)


def test_original_segments_map_onto_the_expanded_text():
    text = "Petrus can. eccl. Fictiv. et prov."
    expansion = expand_abbreviations(text, FICTIONAL)
    expanded = expansion.expanded_text

    def segment(part):
        start = text.index(part)
        begin, end = expansion.expanded_span(start, start + len(part))
        return expanded[begin:end]

    assert segment("can. eccl.") == "canonicus ecclesie"
    assert segment("Fictiv.") == "Fictiv."
    assert segment("Petrus") == "Petrus"
    assert segment("prov.") == "provisio"
    with pytest.raises(ValueError):
        expansion.expanded_span(0, len(text) + 1)
