"""Stable, framework-independent data contracts for text analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Tuple


@dataclass(frozen=True)
class Signal:
    """Provenance for one lexical or contextual rule match."""

    rule_id: str
    kind: str
    matched_text: str
    start: int
    end: int
    details: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "kind": self.kind,
            "matched_text": self.matched_text,
            "start": self.start,
            "end": self.end,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class Incident:
    quote: str
    category: str
    score: int
    band: str
    action: str
    explanation: str
    signals: Tuple[Signal, ...]
    start: int
    end: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "quote": self.quote,
            "category": self.category,
            "score": self.score,
            "band": self.band,
            "action": self.action,
            "explanation": self.explanation,
            "signals": [signal.to_dict() for signal in self.signals],
            "start": self.start,
            "end": self.end,
        }


@dataclass(frozen=True)
class Summary:
    score: int
    band: str
    primary_category: str | None
    harm_detected: bool
    abusive: bool
    incident_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "band": self.band,
            "primary_category": self.primary_category,
            "harm_detected": self.harm_detected,
            "abusive": self.abusive,
            "incident_count": self.incident_count,
        }


@dataclass(frozen=True)
class TextAnalysis:
    text: str
    normalized_text: str
    summary: Summary
    incidents: Tuple[Incident, ...]
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "normalized_text": self.normalized_text,
            "summary": self.summary.to_dict(),
            "incidents": [incident.to_dict() for incident in self.incidents],
            "warnings": list(self.warnings),
        }
