import io
import os
import subprocess
import struct
import sys
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from backend.app import BASE_DIR, create_app
from backend.asr import FakeASR, TranscriptSegment
from backend.config import MAX_TEXT_CHARACTERS
from backend.semantic import SemanticPrediction, SemanticReadiness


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
        self.assertIn("semantic", health.get_json())

        response = self.client.post("/api/v1/analyze-text", json={"text": "You are useless"})
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["summary"]["abusive"], True)
        self.assertIn("analysis_id", data)

    def test_semantic_readiness_failure_keeps_health_generic_and_available(self):
        class BrokenSemantic:
            name = "semantic"
            def readiness(self):
                raise RuntimeError("private readiness failure")
            def predict(self, text):
                raise AssertionError("not used")

        response = create_app(asr=FakeASR(), semantic=BrokenSemantic()).test_client().get("/api/v1/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["semantic"], {
            "provider": "semantic",
            "available": False,
            "detail": "The local semantic model is unavailable.",
        })

    def test_configured_semantic_model_is_lazy_and_reaches_text_and_audio(self):
        class ConfiguredSemantic:
            name = "semantic"
            def readiness(self):
                return SemanticReadiness(True, "ready", model_version="test/v1", threshold=0.75)
            def predict(self, text):
                return SemanticPrediction(True, 0.9, True, ({"ngram": "bett", "weight": 1.0, "contribution": 0.4},))

        semantic = ConfiguredSemantic()
        with patch("backend.app.SemanticClassifier", return_value=semantic) as semantic_factory:
            app = create_app({"SEMANTIC_MODEL_PATH": "/tmp/semantic.joblib"}, asr=FakeASR((
                TranscriptSegment(0, 300, "Everyone would be better off without you", 0.9),
            )))
            semantic_factory.assert_not_called()

            health = app.test_client().get("/api/v1/health")
            text_response = app.test_client().post(
                "/api/v1/analyze-text",
                json={"text": "Everyone would be better off without you"},
            )
            audio_response = app.test_client().post(
                "/api/v1/analyze-audio",
                data={"audio": (io.BytesIO(wav_bytes()), "voice.wav")},
            )

        self.assertEqual(health.status_code, 200)
        semantic_factory.assert_called_once_with(Path("/tmp/semantic.joblib"))
        self.assertEqual(text_response.get_json()["summary"]["primary_category"], "demeaning_insult")
        self.assertEqual(audio_response.get_json()["incidents"][0]["segment_index"], 0)

    def test_dashboard_shell_and_assets_are_served(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        markup = page.get_data(as_text=True)
        self.assertIn('data-dashboard="harm-analysis"', markup)
        self.assertIn('id="textForm"', markup)
        self.assertIn('id="audioFile"', markup)
        self.assertIn('<h1>Harm analysis</h1>', markup)
        self.assertNotIn('id="serviceStatus"', markup)
        self.assertNotIn('PCM16 · mono or stereo', markup)
        self.assertNotIn('class="privacy-note"', markup)
        self.assertNotIn('<footer', markup)

        script = self.client.get("/app.js")
        self.assertEqual(script.status_code, 200)
        source = script.get_data(as_text=True)
        self.assertIn("/api/v1/analyze-text", source)
        self.assertIn("/api/v1/analyze-audio", source)

        stylesheet = self.client.get("/style.css")
        self.assertEqual(stylesheet.status_code, 200)
        self.assertIn(
            ".timeline-item.has-incident .timeline-text",
            stylesheet.get_data(as_text=True),
        )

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

    def test_malformed_json_and_non_object_json_are_rejected(self):
        malformed = self.client.post("/api/v1/analyze-text", data=b'{"text":', content_type="application/json")
        self.assertEqual(malformed.status_code, 400)
        self.assertEqual(malformed.get_json()["error"]["code"], "invalid_json")

        for body in ([], "text", 42, None):
            with self.subTest(body=body):
                response = self.client.post("/api/v1/analyze-text", json=body)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.get_json()["error"]["code"], "invalid_json")

    def test_text_over_limit_is_a_structured_413(self):
        response = self.client.post("/api/v1/analyze-text", json={"text": "x" * (MAX_TEXT_CHARACTERS + 1)})

        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.get_json()["error"]["code"], "text_too_large")

    def test_audio_multipart_reaches_injected_asr_and_request_limit_is_structured(self):
        response = self.client.post("/api/v1/analyze-audio", data={"audio": (io.BytesIO(wav_bytes()), "voice.wav")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["incidents"][0]["start_ms"], 20)

        limited = create_app({"MAX_CONTENT_LENGTH": 64}, asr=FakeASR())
        response = limited.test_client().post("/api/v1/analyze-audio", data={"audio": (io.BytesIO(wav_bytes()), "voice.wav")})
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.get_json()["error"]["code"], "request_too_large")

    def test_module_import_and_factory_do_not_eagerly_load_asr_dependencies(self):
        with patch("backend.asr.importlib.import_module") as imported:
            app = create_app()
            self.assertIsNotNone(app)
            imported.assert_not_called()

    def test_app_config_selects_the_requested_asr_provider_lazily(self):
        model_path = "/tmp/faster-whisper-small"
        with patch("backend.app.create_asr_provider", return_value=FakeASR()) as provider_factory:
            app = create_app({"ASR_PROVIDER": "faster_whisper", "ASR_MODEL_PATH": model_path})
            provider_factory.assert_not_called()

            response = app.test_client().get("/api/v1/health")

        self.assertEqual(response.status_code, 200)
        provider_factory.assert_called_once_with("faster_whisper", Path(model_path))

    def test_app_defaults_to_auto_with_the_provisioned_small_model_path(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "backend.app.create_asr_provider", return_value=FakeASR()
        ) as provider_factory:
            app = create_app()
            response = app.test_client().get("/api/v1/health")

        self.assertEqual(response.status_code, 200)
        provider_factory.assert_called_once_with(
            "auto", BASE_DIR / ".models" / "faster-whisper-small"
        )

    def test_fresh_module_import_does_not_import_optional_asr_dependencies(self):
        command = """
import builtins
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in {'pocketsphinx', 'faster_whisper', 'numpy'}:
        raise AssertionError('eager optional dependency import: ' + name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
import backend.app
print('import-ok')
"""
        completed = subprocess.run(
            [sys.executable, "-c", command], cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
            capture_output=True, text=True, timeout=10, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("import-ok", completed.stdout)

    def test_app_file_can_execute_directly_without_relative_import_failure(self):
        command = """
import runpy
from flask import Flask
Flask.run = lambda self, **kwargs: print('run-reached')
runpy.run_path('backend/app.py', run_name='__main__')
"""
        completed = subprocess.run(
            [sys.executable, "-c", command], cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
            capture_output=True, text=True, timeout=10, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("run-reached", completed.stdout)

    def test_provider_unavailable_is_a_structured_api_error(self):
        class UnavailableASR:
            name = "unavailable"
            def readiness(self):
                return type("Readiness", (), {"available": False, "detail": "recognizer missing"})()
        app = create_app(asr=UnavailableASR())
        response = app.test_client().post("/api/v1/analyze-audio", data={"audio": (io.BytesIO(wav_bytes()), "voice.wav")})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.get_json()["error"]["code"], "asr_unavailable")
