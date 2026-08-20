import io
import struct
import unittest
import wave

from backend.asr import ASRUnavailableError, FakeASR, TranscriptSegment
from backend.service import AnalysisError, HarmAnalysisService


def wav_bytes(frames=4000, amplitude=1000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(struct.pack("<{}h".format(frames), *([amplitude, -amplitude] * (frames // 2))))
    return buffer.getvalue()


class UnavailableASR:
    name = "unavailable"

    def readiness(self):
        return type("Readiness", (), {"available": False, "detail": "offline recognizer missing"})()

    def transcribe(self, audio):
        raise ASRUnavailableError("offline recognizer missing")


class ServiceTests(unittest.TestCase):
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

    def test_audio_maps_incidents_to_asr_timestamps_and_only_modifies_existing_incidents(self):
        service = HarmAnalysisService(
            asr=FakeASR((TranscriptSegment(120, 480, "I am going to kill you", 0.8),))
        )

        payload = service.analyze_audio(wav_bytes(amplitude=32767))

        self.assertEqual(payload["input"]["kind"], "audio")
        self.assertEqual(payload["transcript"][0]["start_ms"], 120)
        self.assertEqual(payload["incidents"][0]["start_ms"], 120)
        self.assertEqual(payload["incidents"][0]["end_ms"], 480)
        self.assertTrue(payload["summary"]["abusive"])
        self.assertTrue(any(signal["kind"] == "prosody" for signal in payload["incidents"][0]["signals"]))

        safe = HarmAnalysisService(asr=FakeASR((TranscriptSegment(0, 250, "hello there"),))).analyze_audio(wav_bytes())
        self.assertFalse(safe["incidents"])
        self.assertFalse(safe["summary"]["harm_detected"])

    def test_no_speech_and_unavailable_asr_have_stable_errors(self):
        with self.assertRaises(AnalysisError) as no_speech:
            HarmAnalysisService(asr=FakeASR(())).analyze_audio(wav_bytes())
        self.assertEqual(no_speech.exception.code, "no_speech")
        self.assertEqual(no_speech.exception.status_code, 422)

        with self.assertRaises(AnalysisError) as unavailable:
            HarmAnalysisService(asr=UnavailableASR()).analyze_audio(wav_bytes())
        self.assertEqual(unavailable.exception.code, "asr_unavailable")
        self.assertEqual(unavailable.exception.status_code, 503)
