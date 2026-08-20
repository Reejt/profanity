"""Policy constants and score helpers shared by backend layers."""

from __future__ import annotations

API_VERSION = "v1"
POLICY_VERSION = "demo-2026.1"
HARM_THRESHOLD = 40
MAX_TEXT_SIGNAL_BONUS = 5

CATEGORY_SCORES = {
    "ambient_profanity": 20,
    "directed_profanity": 50,
    "demeaning_insult": 60,
    "sexual_harassment": 80,
    "identity_attack": 85,
    "threat": 95,
    "self_harm_encouragement": 100,
}

# Higher values deterministically win when multiple rules match one input.
CATEGORY_PRECEDENCE = tuple(
    sorted(CATEGORY_SCORES, key=CATEGORY_SCORES.__getitem__, reverse=True)
)


def clamp_score(score: int) -> int:
    """Constrain externally visible scores to the policy's 0-100 range."""
    return max(0, min(100, int(score)))


def band_for_score(score: int) -> str:
    score = clamp_score(score)
    if score < 20:
        return "none"
    if score < 40:
        return "low"
    if score < 65:
        return "moderate"
    if score < 85:
        return "high"
    return "severe"


def action_for_score(score: int) -> str:
    band = band_for_score(score)
    return {
        "none": "allow",
        "low": "monitor",
        "moderate": "review",
        "high": "priority_review",
        "severe": "urgent_review",
    }[band]


def score_with_bonus(base_score: int, independent_signal_count: int) -> int:
    """Add at most five points when a second independent text signal exists."""
    bonus = MAX_TEXT_SIGNAL_BONUS if independent_signal_count > 1 else 0
    return clamp_score(base_score + bonus)
