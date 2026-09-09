"""The streaming WAV writer and its crash-recovery path.

The writer's whole reason to exist is that a recording survives a crash, so the
interesting tests are the ones that simulate one.
"""

from __future__ import annotations

import struct
import wave

import numpy as np
import pytest

from pushtotalk import wavio
from pushtotalk.wavio import StreamingWavWriter, WavWriteError

SR = 16000


def tone(seconds: float, sample_rate: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16)


class TestStreamingWavWriter:
    def test_writes_a_readable_wav(self, tmp_path):
        path = tmp_path / "out.wav"
        with StreamingWavWriter(path, SR) as writer:
            writer.append(tone(1.0))
            writer.flush()

        samples, rate = wavio.read_int16(path)
        assert rate == SR
        assert len(samples) == SR
        assert writer.frames_written == SR

    def test_file_is_valid_after_every_flush(self, tmp_path):
        """A crash between flushes must still leave a playable file."""
        path = tmp_path / "out.wav"
        writer = StreamingWavWriter(path, SR)
        writer.open()
        try:
            for index in range(4):
                writer.append(tone(0.5))
                writer.flush()
                with wave.open(str(path), "rb") as handle:
                    expected = int(SR * 0.5 * (index + 1))
                    assert handle.getnframes() == expected
        finally:
            writer.close()

    def test_appending_is_incremental_not_a_rewrite(self, tmp_path):
        """Duration must grow linearly, proving nothing is rewritten."""
        path = tmp_path / "out.wav"
        with StreamingWavWriter(path, SR) as writer:
            for _ in range(5):
                writer.append(tone(1.0))
            writer.flush()
            assert writer.duration_seconds == pytest.approx(5.0)
        assert wavio.duration_seconds(path) == pytest.approx(5.0)

    def test_empty_append_is_a_no_op(self, tmp_path):
        path = tmp_path / "out.wav"
        with StreamingWavWriter(path, SR) as writer:
            assert writer.append(np.empty(0, dtype=np.int16)) == 0

    def test_rejects_wrong_dtype(self, tmp_path):
        path = tmp_path / "out.wav"
        with (
            StreamingWavWriter(path, SR) as writer,
            pytest.raises(ValueError, match="int16"),
        ):
            writer.append(np.zeros(10, dtype=np.float32))

    def test_rejects_invalid_construction(self, tmp_path):
        with pytest.raises(ValueError, match="sample_rate"):
            StreamingWavWriter(tmp_path / "a.wav", 0)
        with pytest.raises(ValueError, match="channels"):
            StreamingWavWriter(tmp_path / "a.wav", SR, channels=0)
        with pytest.raises(ValueError, match="16-bit"):
            StreamingWavWriter(tmp_path / "a.wav", SR, sample_width=4)

    def test_double_open_is_refused(self, tmp_path):
        writer = StreamingWavWriter(tmp_path / "a.wav", SR)
        writer.open()
        try:
            with pytest.raises(RuntimeError, match="already open"):
                writer.open()
        finally:
            writer.close()

    def test_append_before_open_is_refused(self, tmp_path):
        writer = StreamingWavWriter(tmp_path / "a.wav", SR)
        with pytest.raises(RuntimeError, match="not open"):
            writer.append(tone(0.1))


class TestRepairHeader:
    def test_recovers_audio_an_interrupted_run_left_unadvertised(self, tmp_path):
        """The exact crash case: bytes on disk the header does not claim."""
        path = tmp_path / "out.wav"
        with StreamingWavWriter(path, SR) as writer:
            writer.append(tone(3.0))
            writer.flush()

        # Simulate dying between the data write and the header patch by
        # rewinding the header to claim only one second.
        with open(path, "r+b") as handle:
            handle.seek(40)
            handle.write(struct.pack("<I", SR * 2))
        assert wavio.duration_seconds(path) == pytest.approx(1.0)

        assert wavio.repair_header(path) is True
        assert wavio.duration_seconds(path) == pytest.approx(3.0)

    def test_consistent_file_is_left_alone(self, tmp_path):
        path = tmp_path / "out.wav"
        with StreamingWavWriter(path, SR) as writer:
            writer.append(tone(1.0))
            writer.flush()
        assert wavio.repair_header(path) is False

    def test_ignores_a_non_riff_file(self, tmp_path):
        path = tmp_path / "not-audio.wav"
        path.write_bytes(b"x" * 500)
        assert wavio.repair_header(path) is False

    def test_ignores_a_file_too_short_to_hold_a_header(self, tmp_path):
        path = tmp_path / "tiny.wav"
        path.write_bytes(b"RIFF")
        assert wavio.repair_header(path) is False

    def test_missing_file_raises_with_context(self, tmp_path):
        with pytest.raises(WavWriteError, match="Cannot stat"):
            wavio.repair_header(tmp_path / "nope.wav")


class TestReadInt16:
    def test_downmixes_stereo_to_mono(self, tmp_path):
        path = tmp_path / "stereo.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(SR)
            frames = np.stack([tone(0.5), tone(0.5)], axis=1)
            handle.writeframes(frames.tobytes())

        samples, rate = wavio.read_int16(path)
        assert rate == SR
        assert samples.ndim == 1
        assert len(samples) == int(SR * 0.5)

    def test_rejects_non_16_bit(self, tmp_path):
        path = tmp_path / "eight.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(1)
            handle.setframerate(SR)
            handle.writeframes(b"\x00" * 100)
        with pytest.raises(WavWriteError, match="8-bit"):
            wavio.read_int16(path)

    def test_missing_file_raises_with_context(self, tmp_path):
        with pytest.raises(WavWriteError, match="Cannot read"):
            wavio.read_int16(tmp_path / "nope.wav")

    def test_duration_of_unreadable_file_is_none(self, tmp_path):
        assert wavio.duration_seconds(tmp_path / "nope.wav") is None
