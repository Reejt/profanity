import unittest
import importlib
import importlib.util
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.asr import (
    ASRUnavailableError,
    FakeASR,
    FasterWhisperASR,
    PocketSphinxASR,
    TranscriptSegment,
    create_asr_provider,
)
from backend.audio import decode_wav

from tests.test_audio import tone_samples, wav_bytes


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

    def test_auto_factory_ignores_partial_model_directories(self):
        with tempfile.TemporaryDirectory() as model_path:
            path = Path(model_path)
            self.assertIsInstance(create_asr_provider("auto", path), PocketSphinxASR)

            (path / "config.json").write_text("{}", encoding="utf-8")
            (path / "model.bin").write_bytes(b"model")

            self.assertIsInstance(create_asr_provider("auto", path), PocketSphinxASR)

            (path / "tokenizer.json").write_text("{}", encoding="utf-8")

            self.assertIsInstance(create_asr_provider("auto", path), FasterWhisperASR)

    def test_faster_whisper_constructs_one_model_for_repeated_and_concurrent_requests(self):
        real_import = importlib.import_module
        model = Mock()
        model.transcribe.return_value = ((), None)
        whisper_model = Mock(return_value=model)
        faster_whisper = SimpleNamespace(WhisperModel=whisper_model)

        class Waveform:
            def astype(self, dtype):
                return self
            def __itruediv__(self, value):
                return self

        numpy = SimpleNamespace(
            dtype=lambda value: value,
            float32="float32",
            frombuffer=lambda *args, **kwargs: Waveform(),
        )

        def imported(name):
            if name == "faster_whisper":
                return faster_whisper
            if name == "numpy":
                return numpy
            return real_import(name)

        with tempfile.TemporaryDirectory() as model_path:
            path = Path(model_path)
            (path / "config.json").write_text("{}", encoding="utf-8")
            (path / "model.bin").write_bytes(b"model")
            (path / "tokenizer.json").write_text("{}", encoding="utf-8")
            provider = FasterWhisperASR(path)
            audio = decode_wav(wav_bytes(tone_samples(4000)))
            with patch("backend.asr.importlib.import_module", side_effect=imported):
                provider.transcribe(audio)
                with ThreadPoolExecutor(max_workers=4) as executor:
                    list(executor.map(provider.transcribe, [audio] * 8))

        whisper_model.assert_called_once()
        self.assertEqual(model.transcribe.call_count, 9)
        self.assertTrue(model.transcribe.call_args.kwargs["vad_filter"])

    @unittest.skipUnless(importlib.util.find_spec("pocketsphinx") is not None, "PocketSphinx is not installed")
    def test_installed_pocketsphinx_provider_smoke(self):
        provider = PocketSphinxASR()
        self.assertTrue(provider.readiness().available)

        transcript = provider.transcribe(decode_wav(wav_bytes(tone_samples(4000, amplitude=1000))))

        self.assertIsInstance(transcript, tuple)
