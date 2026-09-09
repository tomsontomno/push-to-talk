"""
What each recording cost and how fast you were talking.

Every number here is already known by the time a transcript is finished — the
pipeline measured the durations to do its job and the transcriber counted the
chunks — so recording them costs nothing and turns the transcript archive into a
usable dataset. Words per minute, how much of your speech is silence, how much
audio you actually paid for: all of it falls out of numbers that were computed
anyway.

The archive is append-only and grep-able, so this is queryable with no tooling:

    jq -s 'map(.stats.words_per_minute_speaking) | add/length' \\
        ~/.pushtotalk/transcripts/*/*/*.json

Design contract:
- {P} ``prepared`` and ``result`` describe one finished recording.
- {Q} Returns a JSON-safe mapping. Every duration is in seconds rounded to two
  decimals, every rate is per minute. A rate whose denominator is zero is
  reported as None rather than as 0 or infinity, so an empty recording cannot
  quietly skew an average.
"""

from __future__ import annotations

import math
from typing import Any

from .pipeline import PreparedRecording
from .transcriber import TranscriptionResult


def _rate_per_minute(count: int, seconds: float) -> float | None:
    """Words per minute, or None when there is no time to divide by."""
    if seconds <= 0:
        return None
    return round(count / (seconds / 60.0), 1)


def build_stats(
    prepared: PreparedRecording,
    result: TranscriptionResult,
    *,
    prepare_seconds: float,
    total_seconds: float,
) -> dict[str, Any]:
    """Summarise one finished recording.

    Args:
        prepared: The prepared recording, carrying the durations and the plan.
        result: The transcription outcome.
        prepare_seconds: Wall-clock spent loading, trimming and splitting.
        total_seconds: Wall-clock from the hotkey release to the clipboard.

    Returns:
        A JSON-safe mapping suitable for storing in the transcript document.
    """
    recorded = prepared.speech.total_seconds
    trimmed = prepared.trimmed_seconds
    speech = max(0.0, recorded - trimmed)
    uploaded = prepared.upload_seconds
    words = result.word_count

    # Google Speech-to-Text v2 bills on a one-second grid, rounded up —
    # confirmed against the `total_billed_duration` it reports per request.
    billed = math.ceil(uploaded) if uploaded > 0 else 0.0

    return {
        "recorded_seconds": round(recorded, 2),
        "silence_removed_seconds": round(trimmed, 2),
        "silence_removed_fraction": (
            round(trimmed / recorded, 4) if recorded > 0 else None
        ),
        "speech_seconds": round(speech, 2),
        "uploaded_seconds": round(uploaded, 2),
        "billed_seconds": round(billed, 2),
        "speed": round(prepared.speed, 4),
        "chunks": len(prepared.segments),
        "providers": result.providers,
        "chunks_failed": len(result.failed),
        "words": words,
        "characters": len(result.text),
        "characters_per_word": (
            round(len(result.text) / words, 2) if words else None
        ),
        "words_per_minute_recorded": _rate_per_minute(words, recorded),
        "words_per_minute_speaking": _rate_per_minute(words, speech),
        "speech_snr_db": round(prepared.speech.snr_db, 1),
        "prepare_seconds": round(prepare_seconds, 2),
        "transcribe_seconds": round(result.elapsed_seconds, 2),
        "total_seconds": round(total_seconds, 2),
        # How much faster than real time the whole thing was.
        "realtime_factor": (
            round(recorded / total_seconds, 1) if total_seconds > 0 else None
        ),
    }


def format_stats_line(stats: dict[str, Any]) -> str:
    """Render stats as the one-line summary used in the log.

    Deliberately the same shape the app reports elsewhere, so a line copied out
    of the log needs no translation:

        recorded 63.1s -> trimmed 37.4s -> uploaded 18.7s -> 96 words in 5.8s
    """
    return (
        f"recorded {stats['recorded_seconds']:.1f}s"
        f" → trimmed {stats['speech_seconds']:.1f}s"
        f" → uploaded {stats['uploaded_seconds']:.1f}s"
        f" at {stats['speed']:.3f}x"
        f" → {stats['words']} words in {stats['total_seconds']:.1f}s"
        + (
            f" ({stats['words_per_minute_speaking']:.0f} wpm)"
            if stats.get("words_per_minute_speaking") else ""
        )
    )


def summarise(documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the stats blocks of many transcripts.

    Args:
        documents: Decoded transcript documents, some of which may predate
            stats collection and carry none.

    Returns:
        Totals and averages across the documents that do have stats, plus how
        many were skipped, so a partial history is never presented as complete.
    """
    blocks = [
        doc["stats"] for doc in documents
        if isinstance(doc.get("stats"), dict) and doc["stats"].get("words")
    ]
    if not blocks:
        return {"recordings": 0, "skipped": len(documents)}

    def total(key: str) -> float:
        return sum(float(block.get(key) or 0.0) for block in blocks)

    recorded = total("recorded_seconds")
    speech = total("speech_seconds")
    words = int(total("words"))

    # Older index entries predate this key. Silence removed is exactly the
    # audio that was recorded but not spoken, so it can be derived rather than
    # reported as zero — which is what made `pushtotalk stats` claim no silence
    # had ever been trimmed across the whole history.
    trimmed = sum(
        float(block["silence_removed_seconds"])
        if block.get("silence_removed_seconds") is not None
        else max(
            0.0,
            float(block.get("recorded_seconds") or 0.0)
            - float(block.get("speech_seconds") or 0.0),
        )
        for block in blocks
    )

    return {
        "recordings": len(blocks),
        "skipped": len(documents) - len(blocks),
        "recorded_seconds": round(recorded, 1),
        "speech_seconds": round(speech, 1),
        "uploaded_seconds": round(total("uploaded_seconds"), 1),
        "billed_seconds": round(total("billed_seconds"), 1),
        "silence_removed_seconds": round(trimmed, 1),
        "words": words,
        "words_per_minute_speaking": _rate_per_minute(words, speech),
        "words_per_minute_recorded": _rate_per_minute(words, recorded),
    }
