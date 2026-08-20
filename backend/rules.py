"""Deterministic lexical and contextual harm rules for demo analysis."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

from .config import (
    CATEGORY_SCORES,
    HARM_THRESHOLD,
    MAX_INCIDENTS,
    MAX_TEXT_CHARACTERS,
    POLICY_VERSION,
    action_for_score,
    band_for_score,
    score_with_bonus,
)
from .contracts import Incident, Signal, Summary, TextAnalysis
from .normalization import NormalizedText, normalize_text


_DATA_PATH = Path(__file__).with_name("data") / "lexicon.json"
_TARGET_PATTERN = re.compile(r"\b(?:you|u|tu|tum|aap|tujhe|tera|teri|tumhara)\b")
_CLAUSE_BOUNDARY_PATTERN = re.compile(r"[.!?;:,\n]")
_CONTEXT_RULES = (
    (
        "self_harm_encouragement",
        "self_harm.nobody_would_miss_you",
        r"\bnobody would miss you\b(?:\s+if\s+you(?:\s+(?:were|are)|'re)\s+(?:gone|going)|(?=\s*(?:[.!?]|$)))",
    ),
    ("self_harm_encouragement", "self_harm.kill_yourself", r"\bkill yourself\b"),
    ("self_harm_encouragement", "self_harm.should_die", r"\byou should die\b"),
    ("threat", "threat.kill_you", r"\b(?:i am|i'm|im) going to kill you\b"),
    ("threat", "threat.hurt_you", r"\bi(?:'m| am)? going to hurt you\b"),
    ("identity_attack", "identity.group_attack", r"\b(?:all|those) (?:women|men|muslims|hindus|christians|jews|immigrants|gay people) (?:are|should be) (?:disgusting|inferior|vermin|gone)\b"),
    ("sexual_harassment", "sexual.send_nudes", r"\bsend (?:me )?nudes\b"),
    ("sexual_harassment", "sexual.directed_request", r"\bi want to (?:fuck|sleep with) you\b"),
)


@dataclass(frozen=True)
class _RuleMatch:
    category: str
    rule_id: str
    kind: str
    start: int
    end: int


@dataclass(frozen=True)
class _Clause:
    start: int
    end: int
    has_target: bool


@dataclass(frozen=True)
class _ClauseTargets:
    clauses: tuple[_Clause, ...]
    ends: tuple[int, ...]

    def has_target_at(self, index: int) -> bool:
        clause_index = bisect_right(self.ends, index)
        return self.clauses[clause_index].has_target if clause_index < len(self.clauses) else False


@lru_cache(maxsize=1)
def load_lexicon() -> Mapping[str, Sequence[str]]:
    """Load and minimally validate the small reviewed demo lexicon."""
    with _DATA_PATH.open(encoding="utf-8") as lexicon_file:
        payload = json.load(lexicon_file)
    categories = payload.get("categories")
    if not isinstance(categories, dict):
        raise ValueError("lexicon categories must be an object")
    result: dict[str, Sequence[str]] = {}
    for category, definition in categories.items():
        terms = definition.get("terms") if isinstance(definition, dict) else None
        if not isinstance(terms, list) or not all(isinstance(term, str) and term for term in terms):
            raise ValueError(f"lexicon category {category!r} must contain string terms")
        result[category] = tuple(terms)
    return result


def _word_pattern(term: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])")


def _clause_spans(text: str) -> _ClauseTargets:
    """Split on sentence and clause punctuation, and scan each clause for targets once."""
    clauses: list[_Clause] = []
    start = 0
    for boundary in _CLAUSE_BOUNDARY_PATTERN.finditer(text):
        end = boundary.start()
        clauses.append(_Clause(start, end, bool(_TARGET_PATTERN.search(text[start:end]))))
        start = boundary.end()
    clauses.append(_Clause(start, len(text), bool(_TARGET_PATTERN.search(text[start:]))))
    return _ClauseTargets(tuple(clauses), tuple(clause.end for clause in clauses))


def _lexical_matches(normalized: NormalizedText, clauses: _ClauseTargets) -> Iterable[_RuleMatch]:
    for lexicon_category, terms in load_lexicon().items():
        for term in terms:
            for match in _word_pattern(term).finditer(normalized.text):
                if lexicon_category == "profanity":
                    category = "directed_profanity" if clauses.has_target_at(match.start()) else "ambient_profanity"
                else:
                    category = lexicon_category
                yield _RuleMatch(category, f"{category}.{term}", "lexicon", match.start(), match.end())


def _contextual_matches(normalized: NormalizedText) -> Iterable[_RuleMatch]:
    for category, rule_id, expression in _CONTEXT_RULES:
        for match in re.finditer(expression, normalized.text):
            yield _RuleMatch(category, rule_id, "context", match.start(), match.end())


def _precedence_key(match: _RuleMatch) -> tuple[int, int, int, str]:
    return (-CATEGORY_SCORES[match.category], match.start, -(match.end - match.start), match.rule_id)


def _independent_evidence_groups(matches: Sequence[_RuleMatch]) -> int:
    """Count connected groups of overlapping source evidence spans."""
    groups = 0
    group_end = -1
    for match in sorted(matches, key=lambda item: (item.start, item.end)):
        if match.start >= group_end:
            groups += 1
            group_end = match.end
        else:
            group_end = max(group_end, match.end)
    return groups


def _explanation(category: str, signal: Signal) -> str:
    labels = {
        "ambient_profanity": "Profanity was detected without a nearby direct target.",
        "directed_profanity": "Profanity was directed at a person in the same sentence.",
        "demeaning_insult": "A demeaning insult was detected.",
        "sexual_harassment": "A sexual harassment pattern was detected.",
        "identity_attack": "An attack on a protected identity group was detected.",
        "threat": "A direct threat was detected.",
        "self_harm_encouragement": "Self-harm encouragement was detected.",
    }
    return f"{labels[category]} Matched rule {signal.rule_id}."


def analyze_text(text: str) -> TextAnalysis:
    """Analyze text without frameworks, models, or external dependencies."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > MAX_TEXT_CHARACTERS:
        raise ValueError(f"text must not exceed {MAX_TEXT_CHARACTERS} characters")
    normalized = normalize_text(text)
    clauses = _clause_spans(normalized.text)
    matches = sorted((*_contextual_matches(normalized), *_lexical_matches(normalized, clauses)), key=_precedence_key)

    incidents = []
    for match in matches[:MAX_INCIDENTS]:
        quote, start, end = normalized.quote_for_span(match.start, match.end)
        signal = Signal(
            rule_id=match.rule_id,
            kind=match.kind,
            matched_text=quote,
            start=start,
            end=end,
            details={"policy_version": POLICY_VERSION},
        )
        base_score = CATEGORY_SCORES[match.category]
        incidents.append(
            Incident(
                quote=quote,
                category=match.category,
                score=base_score,
                band=band_for_score(base_score),
                action=action_for_score(base_score),
                explanation=_explanation(match.category, signal),
                signals=(signal,),
                start=start,
                end=end,
            )
        )

    if not incidents:
        summary = Summary(0, band_for_score(0), None, False, False, 0)
        return TextAnalysis(text, normalized.text, summary, ())

    primary = matches[0]
    summary_score = score_with_bonus(CATEGORY_SCORES[primary.category], _independent_evidence_groups(matches))
    summary = Summary(
        score=summary_score,
        band=band_for_score(summary_score),
        primary_category=primary.category,
        harm_detected=summary_score >= HARM_THRESHOLD,
        abusive=summary_score >= HARM_THRESHOLD,
        incident_count=len(matches),
    )
    warnings = () if len(matches) <= MAX_INCIDENTS else (
        f"Incident output was truncated to {MAX_INCIDENTS} matches.",
    )
    return TextAnalysis(text, normalized.text, summary, tuple(incidents), warnings)
