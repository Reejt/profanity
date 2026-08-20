import io
import struct
import unittest
import wave

from backend.app import create_app
from backend.asr import FakeASR, TranscriptSegment


def wav_bytes(frames=4000, amplitude=1000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(struct.pack("<{}h".format(frames), *([amplitude, -amplitude] * (frames // 2))))
    return buffer.getvalue()


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(asr=FakeASR((TranscriptSegment(20, 240, "You are useless", 0.9),)))
        self.client = self.app.test_client()

    def test_health_and_text_success_use_versioned_contract(self):
        health = self.client.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)
        self.assertIn("asr", health.get_json())

        response = self.client.post("/api/v1/analyze-text", json={"text": "You are useless"})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["summary"]["abusive"], True)
        self.assertIn("analysis_id", data)

    def test_text_validation_and_audio_upload_errors_are_structured(self):
        for body, expected_code in (({}, "missing_text"), ({"text": ""}, "empty_text"), ({"text": ["bad"]}, "invalid_text")):
            response = self.client.post("/api/v1/analyze-text", json=body)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.get_json()["error"]["code"], expected_code)

        missing = self.client.post("/api/v1/analyze-audio", data={})
        self.assertEqual(missing.status_code, 400)
        self.assertEqual(missing.get_json()["error"]["code"], "missing_audio")

        wrong_field = self.client.post("/api/v1/analyze-audio", data={"clip": (io.BytesIO(wav_bytes()), "voice.wav")})
        self.assertEqual(wrong_field.status_code, 400)
        self.assertEqual(wrong_field.get_json()["error"]["code"], "missing_audio")

        malformed = self.client.post("/api/v1/analyze-audio", data={"audio": (io.BytesIO(b"nope"), "voice.wav")})
        self.assertEqual(malformed.status_code, 400)
        self.assertEqual(malformed.get_json()["error"]["code"], "malformed_wav")

        unsupported = bytearray(wav_bytes())
        unsupported[20:22] = b"\x03\x00"
        response = self.client.post("/api/v1/analyze-audio", data={"audio": (io.BytesIO(unsupported), "voice.wav")})
        self.assertEqual(response.status_code, 415)
        self.assertEqual(response.get_json()["error"]["code"], "unsupported_audio_format")

        silent = self.client.post("/api/v1/analyze-audio", data={"audio": (io.BytesIO(wav_bytes(amplitude=0)), "voice.wav")})
        self.assertEqual(silent.status_code, 422)
        self.assertEqual(silent.get_json()["error"]["code"], "silent_audio")

    def test_audio_multipart_reaches_injected_asr_and_request_limit_is_structured(self):
        response = self.client.post("/api/v1/analyze-audio", data={"audio": (io.BytesIO(wav_bytes()), "voice.wav")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["incidents"][0]["start_ms"], 20)

        limited = create_app({"MAX_CONTENT_LENGTH": 64}, asr=FakeASR())
        response = limited.test_client().post("/api/v1/analyze-audio", data={"audio": (io.BytesIO(wav_bytes()), "voice.wav")})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.get_json()["error"]["code"], "request_too_large")

    def test_module_import_and_factory_do_not_eagerly_load_asr_dependencies(self):
        import unittest.mock
        with unittest.mock.patch("backend.asr.importlib.import_module") as imported:
            app = create_app()
            self.assertIsNotNone(app)
            imported.assert_not_called()

    def test_provider_unavailable_is_a_structured_api_error(self):
        class UnavailableASR:
            name = "unavailable"
            def readiness(self):
                return type("Readiness", (), {"available": False, "detail": "recognizer missing"})()
        app = create_app(asr=UnavailableASR())
        response = app.test_client().post("/api/v1/analyze-audio", data={"audio": (io.BytesIO(wav_bytes()), "voice.wav")})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["error"]["code"], "asr_unavailable")
