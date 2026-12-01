"""Conservative normalization for deterministic lexical matching."""

from __future__ import annotations

from dataclasses import dataclass
import unicodedata
from typing import Iterable, Tuple


_APOSTROPHE_VARIANTS = frozenset(("\u2018", "\u2019", "\u02bc", "\uff07"))


def is_word_character(character: str) -> bool:
    return character.isalnum() or unicodedata.category(character).startswith("M")


@dataclass(frozen=True)
class NormalizedText:
    """Normalized text plus a best-effort map back to original character spans."""

    original: str
    text: str
    source_spans: Tuple[Tuple[int, int], ...]

    def original_span(self, start: int, end: int) -> Tuple[int, int]:
        if start < 0 or end < start or end > len(self.source_spans):
            raise ValueError("normalized span is out of range")
        if start == end:
            return (0, 0)
        spans = self.source_spans[start:end]
        return min(span[0] for span in spans), max(span[1] for span in spans)

    def quote_for_span(self, start: int, end: int) -> Tuple[str, int, int]:
        source_start, source_end = self.original_span(start, end)
        return self.original[source_start:source_end], source_start, source_end


def _compatibility_casefold(text: str) -> list[tuple[str, int, int]]:
    characters: list[tuple[str, int, int]] = []
    for index, character in enumerate(text):
        if character in "\u200c\u200d" and 0 < index < len(text) - 1:
            if is_word_character(text[index - 1]) and is_word_character(text[index + 1]):
                continue
        normalized = unicodedata.normalize("NFKC", character).casefold()
        characters.extend(
            ("'" if item in _APOSTROPHE_VARIANTS else item, index, index + 1)
            for item in normalized
        )
    return characters


def _collapse_long_repeats(characters: Iterable[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    output: list[tuple[str, int, int]] = []
    items = list(characters)
    index = 0
    while index < len(items):
        character, start, end = items[index]
        run_end = index + 1
        while run_end < len(items) and items[run_end][0] == character:
            run_end += 1
        run_length = run_end - index
        if character.isalnum() and run_length >= 3:
            output.append((character, start, items[run_end - 1][2]))
        else:
            output.extend(items[index:run_end])
        index = run_end
    return output


def _remove_safe_separators(characters: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    output: list[tuple[str, int, int]] = []
    for index, item in enumerate(characters):
        character = item[0]
        previous = characters[index - 1][0] if index else ""
        following = characters[index + 1][0] if index + 1 < len(characters) else ""
        if character in "-_" and previous and is_word_character(previous) and following.isalnum():
            continue
        if character == "." and previous.isalnum() and following.isalnum() and _is_dotted_chain(characters, index):
            continue
        output.append(item)
    return output


def _is_dotted_chain(characters: list[tuple[str, int, int]], separator_index: int) -> bool:
    """Recognize dotted single-character chains such as ``f.u.c.k`` only."""
    period_count = 1
    index = separator_index
    while index >= 2 and characters[index - 1][0].isalnum() and characters[index - 2][0] == ".":
        period_count += 1
        index -= 2
    index = separator_index
    while index + 2 < len(characters) and characters[index + 1][0].isalnum() and characters[index + 2][0] == ".":
        period_count += 1
        index += 2
    return period_count >= 2


_LEET = str.maketrans({"@": "a", "$": "s", "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t"})


def _apply_conservative_leet(characters: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    output = list(characters)
    index = 0
    while index < len(output):
        if not (output[index][0].isalnum() or output[index][0] in "@$"):
            index += 1
            continue
        end = index
        while end < len(output) and (output[end][0].isalnum() or output[end][0] in "@$"):
            end += 1
        token = "".join(character for character, _, _ in output[index:end])
        letter_count = sum(character.isalpha() for character in token)
        has_leet = any(character in "@$013457" for character in token)
        if letter_count >= 2 and has_leet:
            output[index:end] = [
                (character.translate(_LEET), start, finish)
                for character, start, finish in output[index:end]
            ]
        index = end
    return output


def normalize_text(text: str) -> NormalizedText:
    """Normalize Unicode/case/repeats while preserving literal asterisks and spans."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    characters = _compatibility_casefold(text)
    characters = _collapse_long_repeats(characters)
    characters = _remove_safe_separators(characters)
    characters = _apply_conservative_leet(characters)
    return NormalizedText(
        original=text,
        text="".join(character for character, _, _ in characters),
        source_spans=tuple((start, end) for _, start, end in characters),
    )
