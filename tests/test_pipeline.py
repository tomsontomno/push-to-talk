"""Chunking and preparation.

The property that matters for chunking is coverage: every sample must appear in
exactly one chunk, in order. A boundary bug here silently drops words.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from pushtotalk import pipeline, wavio
from pushtotalk.wavio import StreamingWavWriter

from .conftest import quiet, speech_like, to_int16

SR = 16000


class TestSplitPoints:
    def test_short_audio_is_one_chunk(self):
        audio = to_int16(speech_like(10.0))
        assert pipeline._split_points(audio, SR, max_source_seconds=60) == [
            (0, len(audio))
        ]

    @pytest.mark.parametrize("length,limit", [
        (100.0, 20.0), (61.0, 60.0), (300.0, 55.0), (17.5, 5.0),
    ])
    def test_chunks_cover_every_sample_exactly_once(self, length, limit):
        audio = to_int16(speech_like(length))
        ranges = pipeline._split_points(audio, SR, max_source_seconds=limit)

        assert ranges[0][0] == 0
        assert ranges[-1][1] == len(audio)
        for (_, end), (start, _) in pairwise(ranges):
            assert end == start  # contiguous, no gap and no overlap
        assert sum(end - start for start, end in ranges) == len(audio)

    def test_every_chunk_makes_forward_progress(self):
        audio = to_int16(speech_like(200.0))
        ranges = pipeline._split_points(audio, SR, max_source_seconds=30.0)
        assert all(end > start for start, end in ranges)

    def test_no_chunk_exceeds_the_limit(self):
        audio = to_int16(speech_like(200.0))
        limit = 30.0
        ranges = pipeline._split_points(audio, SR, max_source_seconds=limit)
        assert all((end - start) / SR <= limit + 1e-6 for start, end in ranges)

    def test_splits_land_in_quiet_places(self):
        """A boundary should prefer silence over the middle of a word."""
        block = np.concatenate([speech_like(9.0), quiet(1.5)])
        audio = to_int16(np.concatenate([block, block, block]))
        ranges = pipeline._split_points(audio, SR, max_source_seconds=10.5)

        assert len(ranges) >= 2
        # The energy right at the split should be well under the overall level.
        for _start, end in ranges[:-1]:
            window = audio[max(0, end - 800):end].astype(float)
            assert np.sqrt(np.mean(window ** 2)) < np.abs(audio).mean()


class TestPrepare:
    def _write(self, path, signal):
        with StreamingWavWriter(path, SR) as writer:
            writer.append(to_int16(signal))
            writer.flush()
        return path

    def test_prepares_a_normal_recording(self, tmp_path, settings):
        path = self._write(
            tmp_path / "recording_20260101_120000.wav",
            np.concatenate([quiet(1.0), speech_like(6.0), quiet(1.0)]),
        )
        prepared = pipeline.prepare(path, settings)
        try:
            assert prepared.segments
            assert prepared.source_seconds == pytest.approx(8.0, abs=0.2)
            # The source WAV is never modified.
            assert wavio.duration_seconds(path) == pytest.approx(8.0, abs=0.1)
        finally:
            prepared.cleanup()

    def test_silent_recording_is_refused(self, tmp_path, settings):
        path = self._write(
            tmp_path / "recording_20260101_120001.wav", quiet(6.0)
        )
        with pytest.raises(pipeline.SilentRecordingError):
            pipeline.prepare(path, settings)

    def test_silent_recording_is_kept_when_the_guard_is_off(
        self, tmp_path, settings
    ):
        path = self._write(
            tmp_path / "recording_20260101_120002.wav", quiet(6.0)
        )
        relaxed = replace(
            settings,
            silence=replace(settings.silence, discard_when_silent=False),
        )
        prepared = pipeline.prepare(path, relaxed)
        try:
            assert prepared.segments
        finally:
            prepared.cleanup()

    def test_empty_recording_raises(self, tmp_path, settings):
        path = tmp_path / "recording_20260101_120003.wav"
        with StreamingWavWriter(path, SR) as writer:
            writer.flush()
        with pytest.raises(ValueError, match="no audio"):
            pipeline.prepare(path, settings)

    def test_cleanup_removes_only_its_own_scratch_directory(
        self, tmp_path, settings
    ):
        path = self._write(
            tmp_path / "recording_20260101_120004.wav",
            np.concatenate([speech_like(5.0), quiet(0.5)]),
        )
        prepared = pipeline.prepare(path, settings)
        workdir = prepared.workdir
        assert workdir.is_dir()

        prepared.cleanup()
        assert not workdir.exists()
        assert path.is_file()  # the recording itself survives
        prepared.cleanup()  # idempotent

    def test_chunk_count_follows_the_configured_limit(self, tmp_path, settings):
        path = self._write(
            tmp_path / "recording_20260101_120005.wav", speech_like(120.0)
        )
        tight = replace(
            settings,
            transcription=replace(
                settings.transcription, chunk_max_seconds=10.0
            ),
            silence=replace(settings.silence, enabled=False),
        )
        prepared = pipeline.prepare(path, tight)
        try:
            # 120s at 2x is 60s of upload, in 10s chunks.
            assert len(prepared.segments) >= 5
        finally:
            prepared.cleanup()


class TestCleanupHelpers:
    def test_legacy_chunk_dirs_are_removed_but_recordings_are_not(
        self, tmp_path
    ):
        directory = tmp_path / "recordings"
        directory.mkdir()
        (directory / "recording_20260101_120000_chunks").mkdir()
        (directory / "recording_20260101_120000.wav").write_bytes(b"\0" * 100)
        (directory / "keepme.txt").write_bytes(b"x")

        removed = pipeline.cleanup_legacy_chunk_dirs(directory)

        assert removed == 1
        assert (directory / "recording_20260101_120000.wav").is_file()
        assert (directory / "keepme.txt").is_file()

    def test_missing_directory_is_not_an_error(self, tmp_path):
        assert pipeline.cleanup_legacy_chunk_dirs(tmp_path / "nope") == 0
        assert pipeline.cleanup_orphans() == 0
