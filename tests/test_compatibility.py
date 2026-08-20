import io
import struct
import unittest
import wave

import detect_abuse
from backend.app import create_app
from backend.asr import FakeASR, TranscriptSegment
from backend.semantic import SemanticPrediction, SemanticReadiness


def wav_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(struct.pack("<4000h", *([1000, -1000] * 2000)))
    return buffer.getvalue()


class CompatibilityTests(unittest.TestCase):
    def test_legacy_blank_text_stays_clean_with_positive_semantic_provider(self):
        class AlwaysPositiveSemantic:
            name = "semantic"
            def readiness(self):
                return SemanticReadiness(True, "ready", model_version="test/v1", threshold=0.0)
            def predict(self, text):
                return SemanticPrediction(True, 1.0, True, ({"ngram": "   ", "weight": 1.0, "contribution": 1.0},))

        client = create_app(semantic=AlwaysPositiveSemantic()).test_client()

        for body in ({}, {"text": ""}, {"text": "   "}):
            with self.subTest(body=body):
                response = client.post("/api/detect", json=body)
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.get_json()["abusive"])
                self.assertEqual(response.get_json()["analysis"]["incidents"], [])
    def test_legacy_detect_retains_frontend_and_python_result_keys(self):
        response = create_app().test_client().post("/api/detect", json={"text": "You are useless"})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue({"text", "abusive", "matched_labels", "all_scores", "max_score", "top_label", "analysis"}.issubset(data))
        self.assertTrue(data["abusive"])
        self.assertEqual(data["analysis"]["summary"]["abusive"], data["abusive"])

        direct = detect_abuse.detect_abuse("A literal * is ordinary punctuation.")
        self.assertFalse(direct["abusive"])
        self.assertNotIn("transformers", detect_abuse.__dict__)

    def test_legacy_audio_nests_canonical_result_and_keeps_analysis_abusive(self):
        app = create_app(asr=FakeASR((TranscriptSegment(0, 250, "You are useless"),)))
        response = app.test_client().post("/api/analyze-audio", data={"audio": (io.BytesIO(wav_bytes()), "voice.wav")})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("analysis", data)
        self.assertIn("abusive", data["analysis"])
        self.assertIn("result", data["analysis"])
        self.assertEqual(data["analysis"]["abusive"], data["analysis"]["result"]["summary"]["abusive"])

    def test_legacy_detect_treats_absent_and_blank_text_as_clean(self):
        client = create_app().test_client()
        for body in ({}, {"text": ""}, {"text": "   "}):
            with self.subTest(body=body):
                response = client.post("/api/detect", json=body)
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.get_json()["abusive"])

    def test_python_facade_calls_custom_detector_and_applies_threshold(self):
        calls = []
        def detector(batch):
            calls.append(batch)
            return [[
                {"label": "clean", "score": 0.05},
                {"label": "toxic", "score": 0.90 if text == "bad" else 0.70},
            ] for text in batch]

        results = detect_abuse.analyze_texts(detector, ["bad", "borderline"], threshold=0.8, batch_size=1)

        self.assertEqual(calls, [["bad"], ["borderline"]])
        self.assertTrue(results[0]["abusive"])
        self.assertFalse(results[1]["abusive"])
        self.assertEqual(results[0]["top_label"], "toxic")
        self.assertNotIn("analysis", results[0])

    def test_non_default_model_and_device_are_rejected_explicitly(self):
        with self.assertRaises(ValueError):
            detect_abuse.get_detector("unitary/toxic-bert")
        with self.assertRaises(ValueError):
            detect_abuse.get_detector(device=0)
