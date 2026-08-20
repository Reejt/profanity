import io
import struct
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from unittest.mock import patch

from backend.asr import ASRProcessingError, ASRUnavailableError, FakeASR, TranscriptSegment
from backend.config import MAX_INCIDENTS, MAX_TEXT_CHARACTERS
from backend.semantic import SemanticPrediction, SemanticReadiness
from backend.service import AnalysisError, HarmAnalysisService


def wav_bytes(frames=4000, amplitude=1000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(struct.pack("<{}h".format(frames), *([amplitude, -amplitude] * (frames // 2))))
    return buffer.getvalue()


def wav_from_samples(samples):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(struct.pack("<{}h".format(len(samples)), *samples))
    return buffer.getvalue()


class UnavailableASR:
    name = "unavailable"

    def readiness(self):
        return type("Readiness", (), {"available": False, "detail": "offline recognizer missing"})()

    def transcribe(self, audio):
        raise ASRUnavailableError("offline recognizer missing")


class FakeSemanticClassifier:
    name = "semantic"

    def __init__(self, probability=0.91, abusive=True, available=True):
        self.probability = probability
        self.abusive = abusive
        self.available = available

    def readiness(self):
        return SemanticReadiness(self.available, "ready" if self.available else "unavailable", model_version="test/v1", threshold=0.75)

    def predict(self, text):
        if not self.available:
            return SemanticPrediction(False, None, None, ())
        return SemanticPrediction(
            True,
            self.probability,
            self.abusive,
            ({"ngram": "worth", "weight": 1.2, "contribution": 0.4},),
        )


class RaisingSemanticClassifier:
    name = "semantic"

    def readiness(self):
        raise RuntimeError("private readiness failure")

    def predict(self, text):
        raise RuntimeError("private inference failure")


class ServiceTests(unittest.TestCase):
    def test_semantic_exceptions_fall_back_to_rules_for_text_and_audio(self):
        text_service = HarmAnalysisService(semantic=RaisingSemanticClassifier())
        audio_service = HarmAnalysisService(
            asr=FakeASR((TranscriptSegment(100, 300, "You are useless", 0.8),)),
            semantic=RaisingSemanticClassifier(),
        )

        text = text_service.analyze_text("You are useless")
        audio = audio_service.analyze_audio(wav_bytes())

        for payload in (text, audio):
            self.assertEqual(payload["summary"]["primary_category"], "demeaning_insult")
            self.assertEqual(payload["incidents"][0]["signals"][0]["kind"], "lexicon")
            self.assertTrue(any("semantic model unavailable" in warning.lower() for warning in payload["warnings"]))
            self.assertNotIn("private", str(payload).lower())

    def test_semantic_insertion_preserves_serialized_incident_cap(self):
        service = HarmAnalysisService(semantic=FakeSemanticClassifier())

        payload = service.analyze_text("fuck " * MAX_INCIDENTS)

        self.assertEqual(len(payload["incidents"]), MAX_INCIDENTS)
        self.assertEqual(payload["incidents"][0]["signals"][0]["kind"], "semantic")
        self.assertEqual(payload["summary"]["incident_count"], MAX_INCIDENTS + 1)
        self.assertTrue(any("truncated" in warning.lower() for warning in payload["warnings"]))

    def test_semantic_signal_creates_moderate_incident_when_rules_have_no_harm(self):
        service = HarmAnalysisService(semantic=FakeSemanticClassifier())

        payload = service.analyze_text("Everyone would be better off without you")

        self.assertEqual(payload["summary"]["primary_category"], "demeaning_insult")
        self.assertEqual(payload["summary"]["score"], 60)
        self.assertTrue(payload["summary"]["harm_detected"])
        self.assertEqual(payload["incidents"][0]["signals"][0]["kind"], "semantic")
        self.assertEqual(payload["incidents"][0]["signals"][0]["details"]["probability"], "0.91")
        self.assertTrue(any("probability" in warning.lower() for warning in payload["warnings"]))

    def test_semantic_signal_supports_but_does_not_reclassify_explicit_rules(self):
        service = HarmAnalysisService(semantic=FakeSemanticClassifier())

        payload = service.analyze_text("I am going to kill you")

        self.assertEqual(payload["summary"]["primary_category"], "threat")
        self.assertEqual(payload["summary"]["score"], 95)
        self.assertEqual(payload["summary"]["incident_count"], 1)
        self.assertEqual([signal["kind"] for signal in payload["incidents"][0]["signals"]], ["context", "semantic"])

    def test_semantic_negative_or_unavailable_prediction_preserves_rule_result(self):
        benign = HarmAnalysisService(semantic=FakeSemanticClassifier(probability=0.2, abusive=False)).analyze_text("Hello there")
        unavailable = HarmAnalysisService(semantic=FakeSemanticClassifier(available=False)).analyze_text("You are useless")

        self.assertEqual(benign["summary"]["score"], 0)
        self.assertFalse(benign["incidents"])
        self.assertEqual(unavailable["summary"]["primary_category"], "demeaning_insult")
        self.assertEqual(unavailable["incidents"][0]["signals"][0]["kind"], "lexicon")
        self.assertTrue(any("unavailable" in warning.lower() for warning in unavailable["warnings"]))

    def test_audio_semantic_incident_receives_segment_timestamps(self):
        service = HarmAnalysisService(
            asr=FakeASR((TranscriptSegment(120, 480, "Everyone would be better off without you", 0.8),)),
            semantic=FakeSemanticClassifier(),
        )

        payload = service.analyze_audio(wav_bytes())

        self.assertEqual(payload["summary"]["primary_category"], "demeaning_insult")
        self.assertEqual(payload["incidents"][0]["segment_index"], 0)
        self.assertEqual(payload["incidents"][0]["start_ms"], 120)
        self.assertEqual(payload["incidents"][0]["end_ms"], 480)

    def test_lazy_asr_factory_constructs_one_provider_under_concurrency(self):
        provider = FakeASR()
        factory_calls = 0
        calls_lock = Lock()
        second_call_started = Event()

        def factory():
            nonlocal factory_calls
            with calls_lock:
                factory_calls += 1
                call_number = factory_calls
            if call_number == 1:
                second_call_started.wait(0.2)
            else:
                second_call_started.set()
            return provider

        service = HarmAnalysisService(asr_factory=factory)
        with ThreadPoolExecutor(max_workers=2) as executor:
            providers = list(executor.map(lambda _: service._get_asr(), range(2)))

        self.assertEqual(factory_calls, 1)
        self.assertEqual(providers, [provider, provider])

    def test_text_returns_the_common_self_contained_contract(self):
        payload = HarmAnalysisService().analyze_text("You are useless")

        self.assertEqual(payload["api_version"], "v1")
        self.assertIn("analysis_id", payload)
        self.assertEqual(payload["policy_version"], "demo-2026.1")
        self.assertEqual(payload["input"]["kind"], "text")
        self.assertEqual(payload["transcript"], [{"start_ms": None, "end_ms": None, "text": "You are useless", "confidence": None}])
        self.assertEqual(payload["incidents"][0]["start_ms"], None)
        self.assertIn("insights", payload)
        self.assertIn("warnings", payload)

    def test_empty_or_non_string_text_is_a_structured_422(self):
        service = HarmAnalysisService()
        for value in ("", "   ", None, ["bad"]):
            with self.subTest(value=value):
                with self.assertRaises(AnalysisError) as raised:
                    service.analyze_text(value)
                self.assertEqual(raised.exception.status_code, 422)

    def test_text_limit_is_enforced_before_rules_with_boundary_and_repeated_tokens(self):
        service = HarmAnalysisService()
        at_limit = ("fuck " * (MAX_TEXT_CHARACTERS // 5))[:MAX_TEXT_CHARACTERS]
        payload = service.analyze_text(at_limit)
        self.assertEqual(payload["input"]["text_length"], MAX_TEXT_CHARACTERS)
        self.assertEqual(len(payload["incidents"]), MAX_INCIDENTS)
        self.assertGreater(payload["summary"]["incident_count"], MAX_INCIDENTS)

        with patch("backend.service.analyze_rules_text") as analyze_rules:
            with self.assertRaises(AnalysisError) as raised:
                service.analyze_text(at_limit + "x")
            analyze_rules.assert_not_called()

        self.assertEqual(raised.exception.code, "text_too_large")
        self.assertEqual(raised.exception.status_code, 413)

    def test_audio_maps_incidents_to_asr_timestamps_and_only_modifies_existing_incidents(self):
        service = HarmAnalysisService(
            asr=FakeASR((TranscriptSegment(120, 480, "I am going to kill you", 0.8),))
        )

        payload = service.analyze_audio(wav_bytes(amplitude=32767))

        self.assertEqual(payload["input"]["kind"], "audio")
        self.assertEqual(payload["input"]["asr_provider"], "fake")
        self.assertEqual(payload["transcript"][0]["start_ms"], 120)
        self.assertEqual(payload["incidents"][0]["start_ms"], 120)
        self.assertEqual(payload["incidents"][0]["end_ms"], 480)
        self.assertTrue(payload["summary"]["abusive"])
        self.assertTrue(any(signal["kind"] == "prosody" for signal in payload["incidents"][0]["signals"]))

        safe = HarmAnalysisService(asr=FakeASR((TranscriptSegment(0, 250, "hello there"),))).analyze_audio(wav_bytes())
        self.assertFalse(safe["incidents"])
        self.assertFalse(safe["summary"]["harm_detected"])

    def test_audio_summary_preserves_text_summary_score_without_prosody(self):
        text = "You are fucking useless"
        service = HarmAnalysisService(asr=FakeASR((TranscriptSegment(0, 250, text),)))

        audio = service.analyze_audio(wav_bytes())
        direct = service.analyze_text(text)

        self.assertEqual(audio["summary"]["score"], direct["summary"]["score"])
        self.assertEqual(audio["summary"]["primary_category"], direct["summary"]["primary_category"])

    def test_audio_asr_variation_still_creates_timed_self_harm_incident(self):
        for transcript in (
            "Nobody would miss you if you're going",
            "Nobody would miss you if you are going",
        ):
            with self.subTest(transcript=transcript):
                service = HarmAnalysisService(
                    asr=FakeASR((TranscriptSegment(0, 3500, transcript, 0.8),))
                )

                payload = service.analyze_audio(wav_bytes(frames=56000))

                self.assertEqual(payload["summary"]["primary_category"], "self_harm_encouragement")
                self.assertEqual(payload["summary"]["score"], 100)
                self.assertEqual(payload["incidents"][0]["segment_index"], 0)
                self.assertEqual(payload["incidents"][0]["start_ms"], 0)
                self.assertEqual(payload["incidents"][0]["end_ms"], 3500)

    def test_prosody_is_scoped_to_each_transcript_window(self):
        first = [32767, -32767] * 2000
        second = [1000, -1000] * 2000
        service = HarmAnalysisService(asr=FakeASR((
            TranscriptSegment(0, 250, "You are useless"),
            TranscriptSegment(250, 500, "You are useless"),
        )))

        payload = service.analyze_audio(wav_from_samples(first + second))

        prosody_counts = [sum(signal["kind"] == "prosody" for signal in incident["signals"])
                          for incident in payload["incidents"]]
        self.assertEqual(prosody_counts, [1, 0])
        self.assertEqual(payload["summary"]["score"], 65)

    def test_no_speech_and_unavailable_asr_have_stable_errors(self):
        with self.assertRaises(AnalysisError) as no_speech:
            HarmAnalysisService(asr=FakeASR(())).analyze_audio(wav_bytes())
        self.assertEqual(no_speech.exception.code, "no_speech")
        self.assertEqual(no_speech.exception.status_code, 422)

        with self.assertRaises(AnalysisError) as unavailable:
            HarmAnalysisService(asr=UnavailableASR()).analyze_audio(wav_bytes())
        self.assertEqual(unavailable.exception.code, "asr_unavailable")
        self.assertEqual(unavailable.exception.status_code, 503)

    def test_oversized_asr_segment_is_a_structured_error(self):
        service = HarmAnalysisService(asr=FakeASR((
            TranscriptSegment(0, 250, "x" * (MAX_TEXT_CHARACTERS + 1)),
        )))

        with self.assertRaises(AnalysisError) as raised:
            service.analyze_audio(wav_bytes())

        self.assertEqual(raised.exception.code, "transcript_too_large")
        self.assertEqual(raised.exception.status_code, 422)

    def test_arbitrary_provider_failures_are_mapped_without_leaking_details(self):
        service = HarmAnalysisService(asr_factory=lambda: (_ for _ in ()).throw(RuntimeError("secret factory")))
        readiness = service.provider_readiness()
        self.assertFalse(readiness["available"])
        self.assertNotIn("secret", readiness["detail"])
        with self.assertRaises(AnalysisError) as factory:
            service.analyze_audio(wav_bytes())
        self.assertEqual((factory.exception.code, factory.exception.status_code), ("asr_unavailable", 503))

        class BrokenProvider:
            name = "broken"
            def readiness(self):
                raise RuntimeError("secret readiness")

        with self.assertRaises(AnalysisError) as readiness_error:
            HarmAnalysisService(asr=BrokenProvider()).analyze_audio(wav_bytes())
        self.assertEqual((readiness_error.exception.code, readiness_error.exception.status_code), ("asr_unavailable", 503))

        class BrokenTranscribe:
            name = "broken"
            def readiness(self):
                return type("Readiness", (), {"available": True, "detail": "ready"})()
            def transcribe(self, audio):
                raise RuntimeError("secret transcription")

        with self.assertRaises(AnalysisError) as processing:
            HarmAnalysisService(asr=BrokenTranscribe()).analyze_audio(wav_bytes())
        self.assertEqual((processing.exception.code, processing.exception.status_code), ("asr_processing_failed", 502))

    def test_asr_errors_keep_their_structured_mapping(self):
        class StructuredFailure:
            name = "structured"
            def readiness(self):
                return type("Readiness", (), {"available": True, "detail": "ready"})()
            def transcribe(self, audio):
                raise ASRProcessingError("known processing failure")

        with self.assertRaises(AnalysisError) as raised:
            HarmAnalysisService(asr=StructuredFailure()).analyze_audio(wav_bytes())
        self.assertEqual(raised.exception.message, "known processing failure")
        self.assertEqual(raised.exception.status_code, 502)
