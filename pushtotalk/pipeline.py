"""
From a finished recording to finished text, with as little wall-clock as possible.

The old pipeline was a queue of barriers: stretch the whole file, then split it,
then encode every piece, then upload them. Nothing started until the step before
it had finished for *every* chunk, so a four-chunk recording paid four times the
stretch cost before the first byte was uploaded.

This one is a pipeline in the real sense. The recording is split first, and each
piece is encoded and uploaded by its own worker, so chunk 0 is already being
transcribed while chunk 3 is still being encoded. Total wall-clock becomes the
slowest single chunk rather than the sum of the slowest stage of each.

Order of operations, and why:

1. **Trim silence first.** Every later stage is priced in seconds of audio, so
   removing dead air before stretching, encoding and uploading makes all three
   cheaper. It also removes the "pressed the key, thought for four seconds,
   then spoke" lead-in that dominates short voice notes.
2. **Split before stretching.** Splitting first means N independent stretches
   that run concurrently instead of one long serial one. Boundaries are placed
   at the quietest point near the target, so no word is cut in half.
3. **Stretch and encode in one ffmpeg pass**, straight from memory to FLAC, so
   there is never a second copy of the user's audio on disk.

Scratch files live under the cache directory, never in the recordings folder —
the recordings folder holds nothing but recordings, so a stray chunk directory
can never be mistaken for one.

Design contract:
- {P} ``wav_path`` names a readable WAV written by this app.
- {Q} ``prepare()`` returns segments whose concatenation is a sub-selection of
  the recording in original order. ``PreparedRecording.cleanup()`` removes
  every scratch file it created and nothing else. The source recording is
  never modified or deleted here.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import paths, tempo, vad, wavio
from .settings import Settings
from .vad import SpeechReport

logger = logging.getLogger(__name__)

# Window searched backwards from a hard split point for a quiet place to cut.
_SPLIT_SEARCH_SECONDS = 1.5
# Granularity of that search.
_SPLIT_FRAME_SECONDS = 0.05


class SilentRecordingError(RuntimeError):
    """Raised when a recording contains no speech worth transcribing."""


@dataclass(frozen=True)
class Segment:
    """One piece of a recording, still as samples."""

    index: int
    samples: np.ndarray
    sample_rate: int

    @property
    def seconds(self) -> float:
        return len(self.samples) / float(self.sample_rate)


@dataclass
class PreparedRecording:
    """A recording split and ready to be encoded and uploaded."""

    source: Path
    segments: list[Segment]
    speed: float
    speech: SpeechReport
    trimmed_seconds: float
    workdir: Path
    _encoded: list[Path] = field(default_factory=list)

    @property
    def source_seconds(self) -> float:
        return self.speech.total_seconds

    @property
    def upload_seconds(self) -> float:
        """Audio duration the provider will actually receive."""
        return sum(segment.seconds for segment in self.segments) / self.speed

    def encode(self, segment: Segment, *, timeout: float = 120.0) -> Path:
        """Stretch and encode one segment to FLAC in the scratch directory.

        Args:
            segment: The segment to encode. Must belong to this recording.
            timeout: Seconds allowed for the external encoder.

        Returns:
            Path of the written FLAC file.

        Raises:
            tempo.TempoError: If no encoder backend could produce the file.
        """
        destination = self.workdir / f"chunk_{segment.index:03d}.flac"
        tempo.encode(
            segment.samples, segment.sample_rate, self.speed,
            destination, timeout=timeout,
        )
        self._encoded.append(destination)
        logger.debug(
            "Encoded chunk %d: %.1fs source -> %.1fs at %.2fx (%.0f KB)",
            segment.index, segment.seconds, segment.seconds / self.speed,
            self.speed, destination.stat().st_size / 1024,
        )
        return destination

    def cleanup(self) -> None:
        """Delete the scratch directory. Safe to call more than once."""
        if not self.workdir.exists():
            return
        try:
            shutil.rmtree(self.workdir)
        except OSError as exc:
            logger.warning("Could not remove scratch dir %s: %s", self.workdir, exc)
        else:
            logger.debug("Removed scratch dir %s", self.workdir)


def prepare(wav_path: Path, settings: Settings) -> PreparedRecording:
    """Load, trim, plan the tempo for, and split a recording.

    Args:
        wav_path: The recording to process. Read but never modified.
        settings: Live settings; silence and speed sections are consulted.

    Returns:
        A ``PreparedRecording`` whose segments are ready to encode.

    Raises:
        wavio.WavWriteError: If the recording cannot be read.
        SilentRecordingError: If the recording holds no speech and the settings
            say such recordings should be discarded.
        ValueError: If the recording is empty.
    """
    samples, sample_rate = wavio.read_int16(wav_path)
    if samples.size == 0:
        raise ValueError(f"{wav_path} contains no audio")

    original_seconds = len(samples) / float(sample_rate)

    # 1. Silence removal, biased hard towards keeping audio.
    if settings.silence.enabled:
        result = vad.trim(
            samples, sample_rate,
            min_silence_seconds=settings.silence.min_silence_seconds,
            keep_padding_seconds=settings.silence.keep_padding_seconds,
            max_trim_ratio=settings.silence.max_trim_ratio,
            min_snr_db=settings.silence.min_snr_db,
        )
        speech = result.report
        samples = result.samples
        trimmed = result.removed_seconds
    else:
        speech, _ = vad.analyse(
            samples, sample_rate, min_snr_db=settings.silence.min_snr_db
        )
        trimmed = 0.0

    # 2. A recording with no speech at all is worth neither the wait nor the
    #    spend. ``is_silent`` is deliberately narrow: audio that is merely hard
    #    to read is never discarded, only audio that is genuinely empty.
    if settings.silence.discard_when_silent and speech.is_silent:
        raise SilentRecordingError(
            f"no speech detected in {original_seconds:.1f}s of audio "
            f"({speech.reason})"
        )

    # 3. Tempo.
    remaining_seconds = len(samples) / float(sample_rate)
    speed = settings.speed.speed

    # 4. Split so each chunk stays under the API limit *after* stretching. The
    #    limit is not a performance preference: the synchronous recognize
    #    endpoint rejects audio over 60 seconds outright.
    max_source_seconds = settings.transcription.chunk_max_seconds * speed
    boundaries = _split_points(
        samples, sample_rate, max_source_seconds=max_source_seconds
    )
    segments = [
        Segment(index=i, samples=samples[begin:end], sample_rate=sample_rate)
        for i, (begin, end) in enumerate(boundaries)
    ]

    workdir = paths.ensure_dir(paths.cache_dir() / "chunks" / wav_path.stem)

    logger.info(
        "Prepared %s: %.1fs recorded, %.1fs after trimming, %.1fs to upload "
        "at %.2fx, %d chunk(s)",
        wav_path.name, original_seconds, remaining_seconds,
        remaining_seconds / speed, speed, len(segments),
    )

    return PreparedRecording(
        source=wav_path, segments=segments, speed=speed, speech=speech,
        trimmed_seconds=trimmed, workdir=workdir,
    )


def _split_points(
    samples: np.ndarray, sample_rate: int, *, max_source_seconds: float
) -> list[tuple[int, int]]:
    """Choose chunk boundaries, preferring quiet moments over hard cuts.

    Args:
        samples: One-dimensional ``int16`` audio.
        sample_rate: Samples per second, positive.
        max_source_seconds: Longest a chunk may be, measured on this
            (un-stretched) audio.

    Returns:
        Ordered, contiguous, non-overlapping ``(start, end)`` ranges covering
        every sample exactly once. A recording that already fits returns a
        single range.
    """
    total = len(samples)
    limit = max(1, int(max_source_seconds * sample_rate))
    if total <= limit:
        return [(0, total)]

    ranges: list[tuple[int, int]] = []
    position = 0
    while position < total:
        hard_end = position + limit
        if hard_end >= total:
            ranges.append((position, total))
            break
        split = _quietest_point(samples, sample_rate, hard_end, position)
        ranges.append((position, split))
        position = split
    return ranges


def _quietest_point(
    samples: np.ndarray, sample_rate: int, target: int, floor: int
) -> int:
    """Find the quietest frame just before ``target`` to split on.

    Args:
        samples: One-dimensional ``int16`` audio.
        sample_rate: Samples per second.
        target: Hard boundary the chunk must not exceed.
        floor: Earliest index the split may be placed at, so a chunk always
            makes forward progress.

    Returns:
        A split index in ``(floor, target]``. Falls back to ``target`` when the
        search window is too small to hold a frame.
    """
    frame = max(1, int(_SPLIT_FRAME_SECONDS * sample_rate))
    window = int(_SPLIT_SEARCH_SECONDS * sample_rate)
    start = max(floor + frame, target - window)
    if target - start < frame:
        return target

    region = samples[start:target].astype(np.float64)
    usable = (len(region) // frame) * frame
    if usable < frame:
        return target

    frames = region[:usable].reshape(-1, frame)
    energies = np.einsum("ij,ij->i", frames, frames)
    quietest = int(np.argmin(energies))
    # Split after the quiet frame so its silence ends the outgoing chunk.
    return start + (quietest + 1) * frame


def cleanup_orphans() -> int:
    """Remove scratch chunk directories left behind by a previous run.

    Only ever touches the app's own cache directory, and only entries that are
    directories. Returns the number removed.
    """
    root = paths.cache_dir() / "chunks"
    if not root.is_dir():
        return 0
    removed = 0
    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        try:
            shutil.rmtree(entry)
        except OSError as exc:
            logger.warning("Could not remove stale scratch dir %s: %s", entry, exc)
        else:
            removed += 1
    if removed:
        logger.info("Removed %d stale scratch directory/ies", removed)
    return removed


def cleanup_legacy_chunk_dirs(recordings_dir: Path) -> int:
    """Remove ``*_chunks`` directories an older version left in the recordings folder.

    Older builds wrote scratch chunks next to the recordings themselves. Those
    directories only ever held regenerable FLAC copies, never original audio,
    so removing them is safe — but the match is deliberately narrow and only
    directories are considered, so no recording can be caught by it.

    Returns:
        The number of directories removed.
    """
    if not recordings_dir.is_dir():
        return 0
    removed = 0
    for entry in recordings_dir.glob("*_chunks"):
        if not entry.is_dir():
            continue
        try:
            shutil.rmtree(entry)
        except OSError as exc:
            logger.warning("Could not remove legacy chunk dir %s: %s", entry, exc)
        else:
            removed += 1
    if removed:
        logger.info(
            "Removed %d leftover chunk director(ies) from the recordings folder",
            removed,
        )
    return removed
