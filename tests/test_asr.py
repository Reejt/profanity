import unittest
from pathlib import Path
from unittest.mock import patch

from backend.asr import (
    ASRUnavailableError,
    FakeASR,
    PocketSphinxASR,
    TranscriptSegment,
    create_asr_provider,
)


class ASRTests(unittest.TestCase):
    def test_fake_asr_is_deterministic_and_returns_timestamped_segments(self):
        segments = (
            TranscriptSegment(start_ms=0, end_ms=300, text="hello", confidence=0.9),
        )
        provider = FakeASR(segments)

        self.assertEqual(provider.transcribe(object()), segments)
        self.assertEqual(provider.transcribe(object()), segments)
        self.assertTrue(provider.readiness().available)

    def test_pocketsphinx_is_not_imported_until_readiness_or_transcription(self):
        with patch("builtins.__import__") as imported:
            provider = PocketSphinxASR()

        imported.assert_not_called()
        self.assertEqual(provider.name, "pocketsphinx")

    def test_missing_pocketsphinx_becomes_a_clean_unavailable_error(self):
        provider = PocketSphinxASR()
        with patch("backend.asr.importlib.import_module", side_effect=ImportError("missing")):
            readiness = provider.readiness()
            self.assertFalse(readiness.available)
            self.assertIn("not installed", readiness.detail)
            with self.assertRaises(ASRUnavailableError) as raised:
                provider.transcribe(object())

        self.assertEqual(raised.exception.code, "asr_unavailable")
        self.assertEqual(raised.exception.status_code, 503)

    def test_factory_never_selects_faster_whisper_without_an_existing_local_path(self):
        with self.assertRaises(ASRUnavailableError) as raised:
            create_asr_provider("faster_whisper", model_path=Path("/definitely/missing-model"))

        self.assertEqual(raised.exception.code, "asr_unavailable")

    def test_auto_factory_falls_back_to_pocketsphinx_when_no_local_model_is_configured(self):
        provider = create_asr_provider("auto")

        self.assertIsInstance(provider, PocketSphinxASR)

