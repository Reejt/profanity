import io
import struct
import unittest
import wave

import detect_abuse
from backend.app import create_app
from backend.asr import FakeASR, TranscriptSegment


def wav_bytes():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(struct.pack("<4000h", *([1000, -1000] * 2000)))
    return buffer.getvalue()


class CompatibilityTests(unittest.TestCase):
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
