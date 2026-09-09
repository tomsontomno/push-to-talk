"""Transcribing while the recording is still running.

The property that matters is coverage: every sample of the recording must land
in exactly one chunk. A gap loses a sentence, an overlap repeats one, and both
are invisible in the finished text — so they are asserted directly rather than
inferred from a transcript that happens to read well.
"""

from __future__ import annotations

import sys
import threading
import types
from dataclasses import replace

import numpy as np
import pytest


def _stub_sounddevice() -> None:
    """Let ``app`` be imported without an audio server (see test_audio_integrity)."""
    if "sounddevice" in sys.modules:
        return
    try:
        import sounddevice  # noqa: F401
    except Exception:
        stub = types.ModuleType("sounddevice")
        stub.PortAudioError = type("PortAudioError", (Exception,), {})
        stub.InputStream = object
        stub.query_devices = lambda *a, **kw: []
        sys.modules["sounddevice"] = stub


_stub_sounddevice()

from pushtotalk import live, wavio
from pushtotalk.settings import Settings
from pushtotalk.wavio import StreamingWavWriter

RATE = 16000


@pytest.fixture
def settings(tmp_path):
    base = Settings()
    return replace(
        base,
        storage=replace(base.storage, recordings_dir=tmp_path),
        transcription=replace(
            base.transcription, chunk_max_seconds=2.0, max_concurrent_chunks=2
        ),
        speed=replace(base.speed, speed=1.0),
        silence=replace(base.silence, enabled=False),
    )


def growing_wav(path, seconds, rate=RATE):
    """A WAV written the way the recorder writes one: append, then patch."""
    writer = StreamingWavWriter(path, rate)
    writer.open()
    # Distinct values per frame so coverage can be checked exactly.
    total = int(seconds * rate)
    block = np.arange(total, dtype=np.int32).astype(np.int16)
    writer.append(block)
    writer.flush()
    return writer, block


class TestRangedRead:
    """The live pass reads slices of a file that is still being appended to."""

    def test_a_slice_matches_the_full_read(self, tmp_path):
        path = tmp_path / "recording_20260909_120000.wav"
        writer, _block = growing_wav(path, 3.0)
        writer.close()
        whole, _rate = wavio.read_int16(path)
        piece, _rate = wavio.read_range_int16(path, RATE, RATE)
        assert np.array_equal(piece, whole[RATE:2 * RATE])

    def test_reading_past_the_end_returns_nothing(self, tmp_path):
        path = tmp_path / "recording_20260909_120001.wav"
        writer, _block = growing_wav(path, 1.0)
        writer.close()
        piece, _rate = wavio.read_range_int16(path, 10 * RATE, RATE)
        assert piece.size == 0

    def test_it_never_returns_more_than_exists(self, tmp_path):
        path = tmp_path / "recording_20260909_120002.wav"
        writer, _block = growing_wav(path, 1.0)
        writer.close()
        piece, _rate = wavio.read_range_int16(path, 0, 99 * RATE)
        assert piece.size == RATE

    def test_a_negative_range_is_refused(self, tmp_path):
        path = tmp_path / "recording_20260909_120003.wav"
        writer, _block = growing_wav(path, 1.0)
        writer.close()
        with pytest.raises(ValueError):
            wavio.read_range_int16(path, -1, 10)


class TestChunkCoverage:
    """Every sample exactly once — the property a gap or an overlap breaks."""

    def _run(self, tmp_path, settings, seconds):
        path = tmp_path / "recording_20260909_130000.wav"
        writer, block = growing_wav(path, seconds)
        writer.close()

        seen: list[np.ndarray] = []
        lock = threading.Lock()
        transcriber = live.LiveTranscriber(path, settings)

        def capture(index, samples):
            with lock:
                seen.append(np.asarray(samples).copy())
            return ""

        transcriber._encode_and_call = capture
        chunk_frames = int(
            settings.transcription.chunk_max_seconds * settings.speed.speed * RATE
        )
        transcriber._dispatch_ready(chunk_frames)
        transcriber._dispatch_remainder()
        for _index, future in transcriber._futures:
            future.result()
        transcriber._pool.shutdown(wait=True)
        transcriber._cleanup()
        return block, seen

    def test_the_chunks_reassemble_into_the_original(self, tmp_path, settings):
        block, seen = self._run(tmp_path, settings, 7.0)
        assert seen, "nothing was dispatched at all"
        rebuilt = np.concatenate(seen)
        assert rebuilt.size == block.size, (
            f"{block.size - rebuilt.size} sample(s) lost or duplicated"
        )
        assert np.array_equal(rebuilt, block)

    def test_a_recording_shorter_than_one_chunk_still_arrives(
        self, tmp_path, settings
    ):
        block, seen = self._run(tmp_path, settings, 1.0)
        assert np.array_equal(np.concatenate(seen), block)

    def test_the_chunks_are_contiguous(self, tmp_path, settings):
        """Each chunk must begin exactly where the previous one ended.

        Checked against the original samples rather than their values: the
        generator wraps around int16, so values repeat and cannot identify a
        position on their own.
        """
        block, seen = self._run(tmp_path, settings, 9.0)
        assert len(seen) > 1, "expected several chunks"
        offset = 0
        for number, chunk in enumerate(seen):
            expected = block[offset:offset + chunk.size]
            assert np.array_equal(chunk, expected), (
                f"chunk {number} does not continue at sample {offset}"
            )
            offset += chunk.size
        assert offset == block.size, "the chunks do not reach the end"

    def test_nothing_is_dispatched_twice(self, tmp_path, settings):
        block, seen = self._run(tmp_path, settings, 7.0)
        starts = [int(chunk[0]) for chunk in seen]
        assert len(starts) == len(set(starts)), f"a chunk repeated: {starts}"
        assert np.concatenate(seen).size == block.size


class TestPartialResultsAreRefused:
    """A hole in the middle of a transcript is invisible; it must not ship.

    A failed chunk leaves text that reads perfectly on both sides of the gap,
    so there is nothing for the user to spot. The finished recording is still
    on disk, so the ordinary pipeline can produce a complete transcript — that
    costs seconds and cannot inherit the hole.
    """

    def test_a_result_with_a_failed_chunk_is_reported_as_incomplete(self):
        outcome = live.LiveResult(
            text="erster teil dritter teil", segments=3, prefetched=2,
            failed=["google: 503"],
        )
        assert outcome.complete is False

    def test_a_clean_result_is_complete(self):
        outcome = live.LiveResult(
            text="alles da", segments=2, prefetched=2, failed=[]
        )
        assert outcome.complete is True

    def test_the_app_falls_back_when_a_chunk_failed(self, monkeypatch):
        """_finish_live must return None so the caller redoes it properly."""
        from pathlib import Path

        from pushtotalk.app import ACTION_TRANSCRIBE, App, _Job

        application = App.__new__(App)
        application._settings = Settings()

        class Broken:
            def finish(self):
                return live.LiveResult(
                    text="anfang ende", segments=3, prefetched=2,
                    failed=["google: 503"],
                )

        job = _Job(path=Path("/tmp/recording_20260909_150000.wav"),
                   action=ACTION_TRANSCRIBE, started=0.0)
        assert application._finish_live(job, Broken()) is None

    def test_the_app_delivers_a_clean_result(self, monkeypatch):
        from pathlib import Path

        from pushtotalk import app as app_module
        from pushtotalk.app import ACTION_TRANSCRIBE, App, _Job

        application = App.__new__(App)
        application._settings = Settings()
        delivered = {}
        monkeypatch.setattr(App, "_copy", lambda self, text: True)
        monkeypatch.setattr(
            app_module.archive, "archive_transcript", lambda *a, **kw: None
        )
        monkeypatch.setattr(
            app_module.wavio, "duration_seconds", lambda p: 12.0
        )
        monkeypatch.setattr(
            app_module.GLib, "idle_add",
            lambda fn, *args: delivered.update(text=args[1]),
        )

        class Good:
            def finish(self):
                return live.LiveResult(
                    text="alles vollstaendig da", segments=2, prefetched=2,
                    failed=[],
                )

        job = _Job(path=Path("/tmp/recording_20260909_150001.wav"),
                   action=ACTION_TRANSCRIBE, started=0.0)
        assert application._finish_live(job, Good()) is True
        assert delivered["text"] == "alles vollstaendig da"
