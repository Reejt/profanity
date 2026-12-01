"""Contract tests for the optional local semantic-harm classifier."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import struct
import wave

import pytest

from backend.semantic import (
    ARTIFACT_VERSION,
    DEFAULT_THRESHOLD,
    SemanticClassifier,
    SemanticTrainingError,
    train_semantic_model,
)
from backend.app import create_app
from backend.asr import FakeASR, TranscriptSegment
from backend.multilingual import DEFAULT_PATH as MULTILINGUAL_PATH
from backend.service import HarmAnalysisService


FIXTURE = Path(__file__).parents[1] / "backend" / "data" / "semantic_demo.csv"


def _write_dataset(path: Path, rows: list[tuple[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("text", "label"))
        writer.writerows(rows)


def _payload(value: object) -> dict[str, object]:
    """Keep the contract usable with dataclass-style response objects."""
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    assert isinstance(value, dict)
    return value


def _wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(struct.pack("<4000h", *([1000, -1000] * 2000)))
    return buffer.getvalue()


def _trained_classifier(tmp_path: Path) -> SemanticClassifier:
    artifact = tmp_path / "semantic-model.joblib"
    report = train_semantic_model(FIXTURE, artifact, test_size=0.25, random_state=19)
    assert report["artifact_version"] == ARTIFACT_VERSION
    assert report["threshold"] == 0.5
    with FIXTURE.open(newline="", encoding="utf-8") as source:
        expected_rows = sum(1 for _ in csv.DictReader(source))
    assert report["train_rows"] + report["holdout_rows"] == expected_rows
    assert report["holdout_rows"] > 0
    return SemanticClassifier(artifact, threshold=0.5)


def test_training_creates_versioned_character_ngram_artifact_with_stratified_holdout(tmp_path: Path):
    classifier = _trained_classifier(tmp_path)

    readiness = _payload(classifier.readiness())

    assert readiness["available"] is True
    assert readiness["detail"] == "ready"
    assert readiness["provider"] == "semantic"
    assert readiness["model_version"] == ARTIFACT_VERSION
    assert readiness["threshold"] == 0.5


def test_training_metrics_use_the_artifact_threshold(tmp_path: Path):
    report = train_semantic_model(
        FIXTURE,
        tmp_path / "strict-model.joblib",
        threshold=1.0,
        random_state=19,
    )

    assert report["threshold"] == 1.0
    assert report["metrics"]["recall"] == 0.0
    assert report["metrics"]["f1"] == 0.0


def test_prediction_returns_probability_threshold_decision_and_weighted_ngram_evidence(tmp_path: Path):
    classifier = _trained_classifier(tmp_path)

    harmful = _payload(classifier.predict("Tu bilkul useless hai aur sabko hurt karta hai"))
    benign = _payload(classifier.predict("This is fucking amazing"))

    assert harmful["available"] is True
    assert harmful["abusive"] is True
    assert 0.0 <= harmful["abusive_probability"] <= 1.0
    assert harmful["abusive_probability"] > benign["abusive_probability"]
    assert benign["abusive"] is False
    assert benign["evidence"]
    assert all(
        set(item) == {"ngram", "weight", "contribution"}
        and 3 <= len(item["ngram"]) <= 5
        and isinstance(item["weight"], float)
        and isinstance(item["contribution"], float)
        for item in harmful["evidence"]
    )


def test_inference_is_deterministic_and_threshold_is_applied_to_the_probability(tmp_path: Path):
    classifier = _trained_classifier(tmp_path)
    text = "You are useless and nobody wants you"

    first = _payload(classifier.predict(text))
    second = _payload(classifier.predict(text))
    strict = _payload(SemanticClassifier(tmp_path / "semantic-model.joblib", threshold=0.999).predict(text))

    assert first == second
    assert first["abusive"] == (first["abusive_probability"] >= 0.5)
    assert strict["abusive"] == (strict["abusive_probability"] >= 0.999)


def test_trained_model_flows_through_real_service_without_promoting_benign_profanity(tmp_path: Path):
    classifier = _trained_classifier(tmp_path)
    service = HarmAnalysisService(semantic=classifier)

    harmful = service.analyze_text("You are worthless and nobody wants you")
    benign = service.analyze_text("This is fucking amazing")

    assert harmful["summary"]["primary_category"] == "demeaning_insult"
    assert harmful["incidents"][0]["signals"][0]["kind"] == "semantic"
    assert benign["summary"]["primary_category"] == "ambient_profanity"
    assert benign["summary"]["score"] == 20


def test_default_threshold_artifact_flows_through_configured_text_and_audio_api(tmp_path: Path):
    artifact = tmp_path / "semantic-model.joblib"
    train_semantic_model(FIXTURE, artifact, threshold=DEFAULT_THRESHOLD, random_state=42)
    harmful = "Nobody wants to hear anything you say"
    benign = "I really enjoyed working with you today"
    fixture_text = FIXTURE.read_text(encoding="utf-8").casefold()
    assert harmful.casefold() not in fixture_text
    assert benign.casefold() not in fixture_text

    app = create_app(
        {"SEMANTIC_MODEL_PATH": str(artifact)},
        asr=FakeASR((TranscriptSegment(0, 250, harmful, 0.9),)),
    )
    client = app.test_client()

    health = client.get("/api/v1/health").get_json()
    harmful_text = client.post("/api/v1/analyze-text", json={"text": harmful}).get_json()
    benign_text = client.post("/api/v1/analyze-text", json={"text": benign}).get_json()
    audio = client.post(
        "/api/v1/analyze-audio",
        data={"audio": (io.BytesIO(_wav_bytes()), "voice.wav")},
    ).get_json()

    assert health["semantic"]["threshold"] == DEFAULT_THRESHOLD
    assert harmful_text["summary"]["primary_category"] == "demeaning_insult"
    assert benign_text["summary"]["score"] == 0
    assert audio["incidents"][0]["signals"][0]["kind"] == "semantic"
    assert audio["incidents"][0]["segment_index"] == 0


def test_unavailable_multilingual_model_keeps_rules_and_reports_incomplete_coverage(tmp_path: Path):
    client = create_app({"MULTILINGUAL_MODEL_PATH": str(tmp_path)}, asr=FakeASR()).test_client()
    health = client.get("/api/v1/health").get_json()["semantic"]
    result = client.post("/api/v1/analyze-text", json={"text": "I am going to kill you"}).get_json()

    assert health["provider"] == "multilingual_toxicity"
    assert health["available"] is False
    assert "self_harm_encouragement" in health["unsupported_categories"]
    assert result["summary"]["primary_category"] == "threat"
    assert result["summary"]["score"] == 95
    assert any("Incomplete coverage" in warning for warning in result["warnings"])


@pytest.mark.skipif(not MULTILINGUAL_PATH.is_dir(), reason="Run setup_multilingual.py to test real weights")
def test_multilingual_model_flags_hindi_transcripts_without_promoting_benign_profanity():
    threat = "मैं तुम्हें मार दूँगा।"
    client = create_app(
        {"MULTILINGUAL_MODEL_PATH": str(MULTILINGUAL_PATH)},
        asr=FakeASR((TranscriptSegment(0, 250, threat, 0.9),)),
    ).test_client()

    text = client.post("/api/v1/analyze-text", json={"text": threat}).get_json()
    benign = client.post(
        "/api/v1/analyze-text", json={"text": "That performance was fucking brilliant!"},
    ).get_json()
    audio = client.post(
        "/api/v1/analyze-audio", data={"audio": (io.BytesIO(_wav_bytes()), "voice.wav")},
    ).get_json()
    long_text = client.post("/api/v1/analyze-text", json={"text": "hello " * 300}).get_json()

    for result in (text, audio):
        assert result["summary"]["primary_category"] == "threat"
        assert result["summary"]["score"] == 60
        signal = result["incidents"][0]["signals"][0]
        assert signal["details"]["span_kind"] == "whole_segment"
        assert signal["details"]["predicted_category"] == "threat"
    assert audio["incidents"][0]["segment_index"] == 0
    assert benign["summary"]["primary_category"] == "ambient_profanity"
    assert benign["summary"]["harm_detected"] is False
    assert any("256 tokens" in warning for warning in long_text["warnings"])


@pytest.mark.parametrize(
    "contents",
    [
        "utterance,label\nhello,0\nbye,1\n",
        "text,label\n,0\nvalid,1\n",
        "text,label\nhello,clean\nbye,1\n",
        "text,label\nhello\nbye,1\n",
    ],
)
def test_training_rejects_malformed_datasets(tmp_path: Path, contents: str):
    dataset = tmp_path / "malformed.csv"
    dataset.write_text(contents, encoding="utf-8")

    with pytest.raises(SemanticTrainingError, match="dataset"):
        train_semantic_model(dataset, tmp_path / "model.joblib")


def test_training_rejects_one_class_and_conflicting_duplicate_examples(tmp_path: Path):
    one_class = tmp_path / "one-class.csv"
    _write_dataset(one_class, [("safe message", 0), ("another safe message", 0)])
    with pytest.raises(SemanticTrainingError, match="both classes"):
        train_semantic_model(one_class, tmp_path / "one-class.joblib")

    conflict = tmp_path / "conflict.csv"
    _write_dataset(conflict, [("same message", 0), ("same message", 1)])
    with pytest.raises(SemanticTrainingError, match="conflicting duplicate"):
        train_semantic_model(conflict, tmp_path / "conflict.joblib")


@pytest.mark.parametrize("contents", [b"not a joblib artifact", b""]) 
def test_missing_corrupt_or_incompatible_artifacts_are_unavailable_without_exception_leakage(tmp_path: Path, contents: bytes):
    artifact = tmp_path / "semantic-model.joblib"
    if contents:
        artifact.write_bytes(contents)

    result = _payload(SemanticClassifier(artifact).predict("You are worthless"))

    assert result["available"] is False
    assert result["abusive_probability"] is None
    assert result["abusive"] is None
    assert result["evidence"] == []
    assert result["provider"] == "semantic"
    assert "joblib" not in _payload(SemanticClassifier(artifact).readiness())["detail"].lower()


def test_artifact_version_mismatch_is_reported_as_unavailable_without_internal_details(tmp_path: Path):
    artifact = tmp_path / "semantic-model.joblib"
    train_semantic_model(FIXTURE, artifact, random_state=19)

    # A version-tagged artifact must be rejected when its schema is not the one this runtime supports.
    import joblib

    payload = joblib.load(artifact)
    payload["artifact_version"] = "semantic-harm/v0"
    joblib.dump(payload, artifact)

    classifier = SemanticClassifier(artifact)
    assert _payload(classifier.predict("You are worthless"))["available"] is False
    detail = _payload(classifier.readiness())["detail"]
    assert "semantic-harm/v0" not in detail
    assert "traceback" not in detail.lower()


def test_classifier_recovers_when_artifact_appears_after_failed_readiness(tmp_path: Path):
    artifact = tmp_path / "semantic-model.joblib"
    classifier = SemanticClassifier(artifact)

    assert _payload(classifier.readiness())["available"] is False
    train_semantic_model(FIXTURE, artifact, threshold=DEFAULT_THRESHOLD, random_state=19)

    assert _payload(classifier.readiness())["available"] is True
    assert _payload(classifier.predict("Nobody wants to hear anything you say"))["abusive"] is True
