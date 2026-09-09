"""Per-recording statistics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pushtotalk import stats
from pushtotalk.pipeline import PreparedRecording, Segment
from pushtotalk.transcriber import ChunkOutcome, TranscriptionResult
from pushtotalk.vad import SpeechReport

SR = 16000


def make_prepared(*, recorded=1011.8, trimmed=81.5, speed=2.001,
                  chunks=9) -> PreparedRecording:
    """A prepared recording standing in for the real thing."""
    kept = recorded - trimmed
    per_chunk = int(kept * SR / chunks)
    segments = [
        Segment(index=i, samples=np.zeros(per_chunk, dtype=np.int16),
                sample_rate=SR)
        for i in range(chunks)
    ]
    return PreparedRecording(
        source=Path("/tmp/recording_20260726_230231_439.wav"),
        segments=segments,
        speed=speed,
        speech=SpeechReport(
            confident=True, speech_seconds=kept, total_seconds=recorded,
            noise_floor_db=-60.0, speech_level_db=-17.4, reason="ok",
        ),
        trimmed_seconds=trimmed,
        workdir=Path("/tmp/pushtotalk-test-workdir"),
    )


def make_result(words=2171, chunks=9, seconds=13.7) -> TranscriptionResult:
    text = " ".join(["wort"] * words)
    outcomes = [
        ChunkOutcome(index=i, text="wort", provider="google", seconds=100.0)
        for i in range(chunks)
    ]
    return TranscriptionResult(
        text=text, outcomes=outcomes, elapsed_seconds=seconds
    )


class TestBuildStats:
    def test_matches_the_real_recording(self):
        """Reproduces the numbers from the 16-minute recording."""
        prepared = make_prepared()
        result = make_result()
        block = stats.build_stats(
            prepared, result, prepare_seconds=12.0, total_seconds=25.8
        )

        assert block["recorded_seconds"] == pytest.approx(1011.8)
        assert block["silence_removed_seconds"] == pytest.approx(81.5)
        assert block["speech_seconds"] == pytest.approx(930.3, abs=0.2)
        assert block["words"] == 2171
        assert block["chunks"] == 9
        assert block["providers"] == {"google": 9}
        assert block["words_per_minute_recorded"] == pytest.approx(128.7, abs=0.5)
        assert block["words_per_minute_speaking"] == pytest.approx(140.0, abs=0.5)
        assert block["realtime_factor"] == pytest.approx(39.2, abs=0.5)

    def test_billed_rounds_up_to_the_second(self):
        """Google v2 bills on a one-second grid — measured, not assumed."""
        prepared = make_prepared(recorded=200.5, trimmed=0.0, speed=2.0, chunks=1)
        block = stats.build_stats(
            prepared, make_result(words=10, chunks=1),
            prepare_seconds=1.0, total_seconds=5.0,
        )
        assert block["billed_seconds"] == math.ceil(block["uploaded_seconds"])

    def test_rates_are_none_rather_than_zero_when_undefined(self):
        prepared = make_prepared(recorded=10.0, trimmed=10.0, chunks=1)
        block = stats.build_stats(
            prepared, make_result(words=0, chunks=1),
            prepare_seconds=0.1, total_seconds=0.0,
        )
        assert block["words_per_minute_speaking"] is None
        assert block["realtime_factor"] is None
        assert block["characters_per_word"] is None

    def test_is_json_safe(self):
        import json

        block = stats.build_stats(
            make_prepared(), make_result(),
            prepare_seconds=12.0, total_seconds=25.8,
        )
        assert json.loads(json.dumps(block)) == block


class TestFormatLine:
    def test_reads_like_the_summary(self):
        line = stats.format_stats_line(stats.build_stats(
            make_prepared(recorded=63.1, trimmed=25.7, speed=2.0, chunks=1),
            make_result(words=96, chunks=1, seconds=4.0),
            prepare_seconds=1.6, total_seconds=5.77,
        ))
        assert "recorded 63.1s" in line
        assert "trimmed 37.4s" in line
        assert "96 words" in line
        assert "wpm" in line


class TestSummarise:
    def test_aggregates_across_recordings(self):
        block = stats.build_stats(
            make_prepared(), make_result(),
            prepare_seconds=12.0, total_seconds=25.8,
        )
        rolled = stats.summarise([{"stats": block}, {"stats": block}])

        assert rolled["recordings"] == 2
        assert rolled["words"] == 2171 * 2
        assert rolled["recorded_seconds"] == pytest.approx(2023.6, abs=0.5)
        assert rolled["words_per_minute_speaking"] == pytest.approx(140.0, abs=0.5)

    def test_counts_documents_without_stats_as_skipped(self):
        block = stats.build_stats(
            make_prepared(), make_result(),
            prepare_seconds=12.0, total_seconds=25.8,
        )
        rolled = stats.summarise([{"stats": block}, {"text": "old entry"}])
        assert rolled["recordings"] == 1
        assert rolled["skipped"] == 1

    def test_empty_history(self):
        rolled = stats.summarise([])
        assert rolled["recordings"] == 0
