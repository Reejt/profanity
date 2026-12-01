import io
import struct
import unittest
import wave

from backend.audio import MAX_AUDIO_BYTES, AudioValidationError, decode_wav, segment_prosody


def wav_bytes(samples, sample_rate=16000, channels=1, sample_width=2):
    """Build an in-memory uncompressed WAV fixture."""
    payload = struct.pack("<{}h".format(len(samples)), *samples)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(sample_width)
        output.setframerate(sample_rate)
        output.writeframes(payload)
    return buffer.getvalue()


def tone_samples(frame_count, channels=1, amplitude=1000):
    return [amplitude if index % 2 else -amplitude for index in range(frame_count * channels)]


class DecodeWavTests(unittest.TestCase):
    def test_valid_mono_is_kept_at_sixteen_khz_with_bounded_evidence(self):
        source = wav_bytes(tone_samples(4000))

        decoded = decode_wav(source)

        self.assertEqual(decoded.sample_rate, 16000)
        self.assertEqual(decoded.channels, 1)
        self.assertEqual(decoded.sample_count, 4000)
        self.assertEqual(decoded.duration_ms, 250)
        self.assertEqual(len(decoded.pcm16), 8000)
        self.assertGreater(decoded.rms_dbfs, -40)
        self.assertLessEqual(decoded.rms_dbfs, 0)
        self.assertLessEqual(decoded.peak_dbfs, 0)
        self.assertFalse(decoded.clipping_detected)

    def test_stereo_is_downmixed_before_resampling(self):
        frames = []
        for _ in range(2000):
            frames.extend((1000, 3000))

        decoded = decode_wav(wav_bytes(frames, sample_rate=8000, channels=2))

        self.assertEqual(decoded.source_channels, 2)
        self.assertEqual(decoded.source_sample_rate, 8000)
        self.assertEqual(decoded.sample_rate, 16000)
        self.assertEqual(decoded.channels, 1)
        self.assertEqual(decoded.sample_count, 4000)
        self.assertEqual(struct.unpack_from("<h", decoded.pcm16)[0], 2000)

    def test_phase_cancelled_stereo_is_rejected_after_downmix(self):
        frames = []
        for _ in range(2000):
            frames.extend((12000, -12000))

        with self.assertRaises(AudioValidationError) as raised:
            decode_wav(wav_bytes(frames, sample_rate=8000, channels=2))

        self.assertEqual(raised.exception.code, "silent_audio")

    def test_non_sixteen_khz_audio_is_linearly_resampled(self):
        source = wav_bytes(tone_samples(12000), sample_rate=48000)

        decoded = decode_wav(source)

        self.assertEqual(decoded.sample_rate, 16000)
        self.assertEqual(decoded.sample_count, 4000)
        self.assertEqual(decoded.duration_ms, 250)

    def test_rejects_non_riff_bytes_and_truncated_headers(self):
        for payload in (b"not a wave", b"RIFF\x24\x00\x00\x00WAVEfmt "):
            with self.subTest(payload=payload):
                with self.assertRaises(AudioValidationError) as raised:
                    decode_wav(payload)
                self.assertEqual(raised.exception.code, "malformed_wav")
                self.assertEqual(raised.exception.status_code, 400)

    def test_rejects_declared_chunks_that_are_truncated(self):
        valid = wav_bytes(tone_samples(4000))
        with self.assertRaises(AudioValidationError) as raised:
            decode_wav(valid[:-8])

        self.assertEqual(raised.exception.code, "malformed_wav")

    def test_rejects_compressed_wav_from_its_format_chunk(self):
        # Format tag 3 is IEEE float, not PCM, regardless of the filename or MIME type.
        fmt = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 4, 32)
        data = b"\x00\x00\x00\x00"
        chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
        payload = b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks

        with self.assertRaises(AudioValidationError) as raised:
            decode_wav(payload)

        self.assertEqual(raised.exception.code, "unsupported_audio_format")
        self.assertEqual(raised.exception.status_code, 415)

    def test_rejects_pcm8_and_more_than_two_channels(self):
        pcm8 = io.BytesIO()
        with wave.open(pcm8, "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(1)
            output.setframerate(16000)
            output.writeframes(bytes([128, 160]) * 2000)

        for source in (pcm8.getvalue(), wav_bytes(tone_samples(4000, channels=3), channels=3)):
            with self.subTest(source_size=len(source)):
                with self.assertRaises(AudioValidationError) as raised:
                    decode_wav(source)
                self.assertEqual(raised.exception.code, "unsupported_audio_format")
                self.assertEqual(raised.exception.status_code, 415)

    def test_rejects_sample_rates_outside_bounds_and_inconsistent_format_fields(self):
        for sample_rate in (7999, 48001):
            payload = bytearray(wav_bytes(tone_samples(4000), sample_rate=16000))
            struct.pack_into("<I", payload, 24, sample_rate)
            struct.pack_into("<I", payload, 28, sample_rate * 2)
            with self.subTest(sample_rate=sample_rate):
                with self.assertRaises(AudioValidationError) as raised:
                    decode_wav(payload)
                self.assertEqual(raised.exception.code, "unsupported_audio_format")

        for offset, value in ((28, 1), (32, 4)):
            payload = bytearray(wav_bytes(tone_samples(4000)))
            struct.pack_into("<I" if offset == 28 else "<H", payload, offset, value)
            with self.subTest(offset=offset):
                with self.assertRaises(AudioValidationError) as raised:
                    decode_wav(payload)
                self.assertEqual(raised.exception.code, "malformed_wav")

    def test_rejects_audio_outside_duration_bounds(self):
        for frames in (3999, 16000 * 121):
            with self.subTest(frames=frames):
                with self.assertRaises(AudioValidationError) as raised:
                    decode_wav(wav_bytes(tone_samples(frames)))
                self.assertEqual(raised.exception.code, "invalid_audio_duration")
                self.assertEqual(raised.exception.status_code, 422)

    def test_rejects_silent_audio(self):
        with self.assertRaises(AudioValidationError) as raised:
            decode_wav(wav_bytes([0] * 4000))

        self.assertEqual(raised.exception.code, "silent_audio")
        self.assertEqual(raised.exception.status_code, 422)

    def test_rejects_oversized_bytes_before_any_format_assumption(self):
        with self.assertRaises(AudioValidationError) as raised:
            decode_wav(b"x" * (MAX_AUDIO_BYTES + 1))

        self.assertEqual(raised.exception.code, "audio_too_large")
        self.assertEqual(raised.exception.status_code, 413)

    def test_clipping_evidence_is_reported(self):
        decoded = decode_wav(wav_bytes(tone_samples(4000, amplitude=32767)))

        self.assertTrue(decoded.clipping_detected)
        self.assertGreater(decoded.clipping_ratio, 0.99)
        self.assertEqual(decoded.peak_dbfs, 0.0)

    def test_segment_prosody_requires_one_percent_clipping_in_its_own_window(self):
        samples = tone_samples(4000, amplitude=1000)
        samples[0] = 32767
        decoded = decode_wav(wav_bytes(samples))

        evidence = segment_prosody(decoded, 0, 250)

        self.assertFalse(evidence.clipping_detected)
        self.assertLess(evidence.clipping_ratio, 0.01)
        self.assertEqual(evidence.peak_dbfs, 0.0)

        samples[:40] = [32767] * 40
        elevated = segment_prosody(decode_wav(wav_bytes(samples)), 0, 250)
        self.assertTrue(elevated.clipping_detected)
        self.assertGreaterEqual(elevated.clipping_ratio, 0.01)
