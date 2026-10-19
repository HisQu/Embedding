"""Abbreviation expansion that maps every expanded character back to the original text.

The rules are v1's (`resolve_text_with_abbreviations`), applied in the same order so
the expanded text is identical:

1. remove every full stop;
2. for each table entry in order, replace whole-word, case-insensitive matches of the
   abbreviation (full stops removed) by its expansion; later entries also see the text
   of earlier expansions;
3. put a full stop back after every whole-word occurrence of a stem whose original word
   (split on spaces, commas ignored) ended in a full stop.

Offsets are half-open Python code-point offsets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Sequence

from .table import Abbreviation, AbbreviationTable

SpanKind = Literal["copy", "expansion", "inserted"]


@dataclass(frozen=True)
class SourceSpan:
    """`expanded_text[expanded_start:expanded_end]` comes from
    `original_text[original_start:original_end]`.

    `copy`: both texts are equal. `expansion`: an abbreviation (with any full stops
    inside it) was replaced. `inserted`: a full stop put back where the original had
    none; its original span is empty.
    """

    expanded_start: int
    expanded_end: int
    original_start: int
    original_end: int
    kind: SpanKind

    def to_dict(self) -> dict[str, object]:
        return {"expanded_start": self.expanded_start, "expanded_end": self.expanded_end,
                "original_start": self.original_start, "original_end": self.original_end,
                "kind": self.kind}


@dataclass(frozen=True)
class AppliedAbbreviation:
    """One replacement, in application order.

    `original_start`/`original_end` cover the original characters it replaced. When an
    entry matched text produced by an earlier expansion, that is the earlier span.
    """

    key: str
    abbreviation: str
    matched_text: str
    expansion: str
    original_start: int
    original_end: int

    def to_dict(self) -> dict[str, object]:
        return {"key": self.key, "abbreviation": self.abbreviation,
                "matched_text": self.matched_text, "expansion": self.expansion,
                "original_start": self.original_start, "original_end": self.original_end}


@dataclass(frozen=True)
class Expansion:
    original_text: str
    expanded_text: str
    source_map: tuple[SourceSpan, ...]
    applied: tuple[AppliedAbbreviation, ...]

    def original_span(self, expanded_start: int, expanded_end: int) -> tuple[int, int]:
        """The smallest original span covering an expanded span (for hits and quotes)."""
        if not 0 <= expanded_start <= expanded_end <= len(self.expanded_text):
            raise ValueError("expanded span lies outside the expanded text")
        starts: list[int] = []
        ends: list[int] = []
        for span in self.source_map:
            if span.expanded_end <= expanded_start or span.expanded_start >= expanded_end:
                continue
            if span.kind == "copy":
                starts.append(span.original_start + max(0, expanded_start - span.expanded_start))
                ends.append(span.original_end - max(0, span.expanded_end - expanded_end))
            else:
                starts.append(span.original_start)
                ends.append(span.original_end)
        if not starts:
            return (self._original_offset(expanded_start),) * 2
        return min(starts), max(ends)

    def expanded_span(self, original_start: int, original_end: int) -> tuple[int, int]:
        """The smallest expanded span made from an original span (for segment bounds).

        A full stop put back right after the original span counts as part of it.
        """
        if not 0 <= original_start <= original_end <= len(self.original_text):
            raise ValueError("original span lies outside the original text")
        starts: list[int] = []
        ends: list[int] = []
        for span in self.source_map:
            if span.kind == "inserted":
                if original_start < span.original_start <= original_end:
                    starts.append(span.expanded_start)
                    ends.append(span.expanded_end)
            elif span.original_end > original_start and span.original_start < original_end:
                if span.kind == "copy":
                    starts.append(span.expanded_start
                                  + max(0, original_start - span.original_start))
                    ends.append(span.expanded_end - max(0, span.original_end - original_end))
                else:
                    starts.append(span.expanded_start)
                    ends.append(span.expanded_end)
        if not starts:
            return (self._expanded_offset(original_start),) * 2
        return min(starts), max(ends)

    def _expanded_offset(self, original_offset: int) -> int:
        for span in self.source_map:
            if span.original_start >= original_offset:
                return span.expanded_start
        return len(self.expanded_text)

    def _original_offset(self, expanded_offset: int) -> int:
        for span in self.source_map:
            if span.expanded_start >= expanded_offset:
                return span.original_start
        return len(self.original_text)


def expand_abbreviations(text: str, table: AbbreviationTable) -> Expansion:
    """Expand `text` with `table`; record `table.identity` alongside the result."""
    return expand_with_entries(text, table.entries)


def expand_with_entries(text: str, entries: Sequence[Abbreviation]) -> Expansion:
    working = _Text.without_full_stops(text)
    applied: list[AppliedAbbreviation] = []
    for entry in entries:
        working = working.substitute(_abbreviation_pattern(entry.abbreviation), entry, applied)
    # v1's reinsert_points: each word once, in order, if its stem occurs at that point.
    reinserted: list[str] = []
    for word in text.replace(",", "").split(" "):
        if (word[-1:] == "." and word != "." and word not in reinserted
                and _stem_pattern(word[:-1]).search(working.text)):
            working = working.reinsert_full_stop(word, text)
            reinserted.append(word)
    return Expansion(text, working.text, working.source_map(text), tuple(applied))


# Origin of one working character: an original span, its kind, and the replacement
# it belongs to (-1 for copied characters), so adjacent replacements stay apart.
_Origin = tuple[int, int, SpanKind, int]


@dataclass(frozen=True)
class _Text:
    text: str
    origins: tuple[_Origin, ...]

    @classmethod
    def without_full_stops(cls, original: str) -> _Text:
        kept = [(index, character) for index, character in enumerate(original) if character != "."]
        return cls("".join(character for _, character in kept),
                   tuple((index, index + 1, "copy", -1) for index, _ in kept))

    def substitute(self, pattern: re.Pattern[str], entry: Abbreviation,
                   applied: list[AppliedAbbreviation]) -> _Text:
        characters: list[str] = []
        origins: list[_Origin] = []
        position = 0
        for match in pattern.finditer(self.text):
            characters.append(self.text[position:match.start()])
            origins.extend(self.origins[position:match.start()])
            start, end = self._covered_span(match.start(), match.end())
            replacement = match.expand(entry.expansion)
            characters.append(replacement)
            origins.extend((start, end, "expansion", len(applied)) for _ in replacement)
            applied.append(AppliedAbbreviation(entry.key, entry.abbreviation, match.group(),
                                               replacement, start, end))
            position = match.end()
        if position == 0 and not characters:
            return self
        characters.append(self.text[position:])
        origins.extend(self.origins[position:])
        return _Text("".join(characters), tuple(origins))

    def reinsert_full_stop(self, word: str, original: str) -> _Text:
        """Put a full stop after each whole-word occurrence of `word` without its stop."""
        characters: list[str] = []
        origins: list[_Origin] = []
        position = 0
        for match in _stem_pattern(word[:-1]).finditer(self.text):
            characters.append(self.text[position:match.end()] + ".")
            origins.extend(self.origins[position:match.end()])
            after = self.origins[match.end() - 1][1]
            if original[after:after + 1] == ".":
                origins.append((after, after + 1, "copy", -1))
            else:
                origins.append((after, after, "inserted", -1))
            position = match.end()
        characters.append(self.text[position:])
        origins.extend(self.origins[position:])
        return _Text("".join(characters), tuple(origins))

    def source_map(self, original: str) -> tuple[SourceSpan, ...]:
        spans: list[SourceSpan] = []
        run_start = 0
        for index in range(1, len(self.origins) + 1):
            if index < len(self.origins) and _continues(self.origins[index - 1],
                                                        self.origins[index]):
                continue
            first, last = self.origins[run_start], self.origins[index - 1]
            spans.append(SourceSpan(run_start, index, first[0], last[1], first[2]))
            run_start = index
        return tuple(spans)

    def _covered_span(self, start: int, end: int) -> tuple[int, int]:
        if start == end:
            offset = self.origins[start][0] if start < len(self.origins) else (
                self.origins[-1][1] if self.origins else 0)
            return offset, offset
        covered = self.origins[start:end]
        return min(origin[0] for origin in covered), max(origin[1] for origin in covered)


def _continues(previous: _Origin, current: _Origin) -> bool:
    if previous[2] != current[2]:
        return False
    if current[2] == "copy":
        return previous[1] == current[0]
    return current[2] == "expansion" and previous == current


@lru_cache(maxsize=4096)
def _abbreviation_pattern(abbreviation: str) -> re.Pattern[str]:
    # As in v1, the abbreviation is not escaped: entries such as "def. nat. (p. c.)"
    # form regex groups, and the expansion is a re.sub template.
    return re.compile((r"\b" + abbreviation + r"\b").replace(".", ""), re.IGNORECASE)


@lru_cache(maxsize=4096)
def _stem_pattern(stem: str) -> re.Pattern[str]:
    return re.compile(r"\b" + re.escape(stem) + r"\b")
