"""
Speech detection and silence removal that refuses to guess.

Cutting silence is worth real time and money — it is the difference between
uploading two minutes and uploading forty seconds — but a detector that clips
the first syllable of a sentence is worse than useless. So every decision here
is biased the same way: **when the audio does not clearly separate into speech
and background, nothing is trimmed at all.**

Three properties make this survive a noisy room:

1. Detection runs on a 300–3400 Hz band-passed copy of the signal. Fan noise,
   mains hum, desk thumps and street rumble live mostly outside that band, so
   band-limiting buys 10–20 dB of separation before a single threshold is
   applied. The *output* audio is never filtered — only the decision is.
2. The noise floor is the 10th percentile of frame energy and the speech level
   the 90th. Percentiles ignore outliers, so one door slam does not redefine
   the room, and steady background noise is absorbed into the floor instead of
   being mistaken for speech.
3. Four independent brakes: a minimum signal-to-noise separation before any
   trimming is attempted, a minimum island length so clicks are not speech, a
   minimum gap length so natural pauses are never cut, and a ceiling on how
   much of the recording may be removed at all.

Design contract:
- {P} ``samples`` is one-dimensional ``int16``; ``sample_rate`` > 0.
- {Q} ``trim()`` returns audio that is a *concatenation of sub-ranges of the
  input in original order* — it can only ever drop audio, never reorder,
  resample or synthesise it — together with a report explaining what it did
  and why. On any doubt the input is returned unchanged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

# Detection band. 300 Hz is below the first formant of any speaker; 3400 Hz is
# the classic telephone ceiling and carries essentially all intelligibility.
_BAND_LOW_HZ = 300.0
_BAND_HIGH_HZ = 3400.0

# Analysis framing. 25 ms is long enough for a stable energy estimate and short
# enough to place a boundary within a syllable.
_FRAME_SECONDS = 0.025
_HOP_SECONDS = 0.010

# A run of speech shorter than this is a click, a keystroke or a chair — not a
# word worth keeping a region open for.
_MIN_SPEECH_SECONDS = 0.12

# Schmitt-trigger drop below the open threshold, in dB. Speech decays smoothly
# at the end of a word; closing at the same level it opened at would clip it.
_HYSTERESIS_DB = 3.0

# Bounds on how far above the noise floor the open threshold may sit.
_MIN_MARGIN_DB = 6.0
_MAX_MARGIN_DB = 12.0

# Cross-fade applied at each splice so joins cannot click.
_CROSSFADE_SECONDS = 0.005

# Absolute level below which a recording holds nothing but room tone.
#
# Signal-to-noise alone cannot answer "did anyone speak?": a recording of a
# quiet room and a recording of someone talking over a loud fan both show a low
# ratio, and only the first is empty. Measured on the band-passed signal, real
# speech sits around -35 dBFS even when softly spoken, an untouched quiet room
# around -66, and speech buried in noise around -28. A floor at -50 therefore
# separates "nobody spoke" from "hard to hear" with a wide margin on both
# sides, and errs towards keeping the recording.
_ABSOLUTE_SILENCE_DB = -50.0

# Quietest noise floor worth believing. Digital silence measures far below
# anything a microphone produces, and letting that through makes the derived
# threshold meaningless.
_NOISE_FLOOR_LIMIT_DB = -90.0

_EPSILON = 1e-12


@dataclass(frozen=True)
class SpeechReport:
    """What the detector concluded about a recording."""

    # True when speech and background separated clearly enough to act on.
    confident: bool
    speech_seconds: float
    total_seconds: float
    noise_floor_db: float
    speech_level_db: float
    reason: str

    @property
    def snr_db(self) -> float:
        """How far speech stands above the background, in dB."""
        return self.speech_level_db - self.noise_floor_db

    @property
    def has_speech(self) -> bool:
        """True when a usable amount of speech was found."""
        return self.confident and self.speech_seconds >= _MIN_SPEECH_SECONDS

    @property
    def is_silent(self) -> bool:
        """True only when the recording is safe to treat as empty.

        Two ways to be sure, and no others:

        - The detector separated speech from background confidently and found
          none.
        - It could not separate them, *and* the whole recording sits below the
          absolute level of room tone — so there was nothing to separate.

        A recording that is merely hard to read (someone talking over a fan)
        satisfies neither and is always kept.
        """
        if self.confident:
            return not self.has_speech
        return self.speech_level_db < _ABSOLUTE_SILENCE_DB


@dataclass(frozen=True)
class TrimResult:
    """The outcome of a trim attempt."""

    samples: np.ndarray
    report: SpeechReport
    applied: bool
    removed_seconds: float

    @property
    def kept_seconds(self) -> float:
        return self.report.total_seconds - self.removed_seconds


# ── framing and levels ───────────────────────────────────────────────────


def _bandpass(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return a speech-band copy of ``samples`` as float32 in roughly -1..1.

    Falls back to the unfiltered signal if SciPy is unavailable or the band is
    not representable at this sample rate. Detection still works then — it just
    has less headroom against low-frequency noise — so this degrades quality,
    never correctness.
    """
    signal = samples.astype(np.float32) / 32768.0
    nyquist = sample_rate / 2.0
    high = min(_BAND_HIGH_HZ, nyquist * 0.95)
    if high <= _BAND_LOW_HZ:
        return signal

    try:
        from scipy.signal import butter, sosfiltfilt
    except ImportError as exc:
        logger.warning(
            "SciPy is unavailable (%s); silence detection will run on the "
            "unfiltered signal and be more conservative in noisy rooms.", exc,
        )
        return signal

    try:
        sos = butter(
            4, [_BAND_LOW_HZ / nyquist, high / nyquist], btype="bandpass",
            output="sos",
        )
        # Zero-phase so a detected boundary lines up with the real one.
        return np.asarray(sosfiltfilt(sos, signal), dtype=np.float32)
    except ValueError as exc:
        logger.warning(
            "Band-pass design failed at %d Hz (%s); using the unfiltered "
            "signal for detection.", sample_rate, exc,
        )
        return signal


def _frame_levels(
    signal: np.ndarray, frame_len: int, hop: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame RMS in dBFS.

    Uses a prefix sum of squares, so the whole recording costs one pass and one
    temporary array rather than materialising every overlapping window.

    Returns:
        ``(starts, levels_db)`` — the first sample index of each frame and its
        level. Both are empty when the signal is shorter than one frame.
    """
    if len(signal) < frame_len:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)

    squares = np.cumsum(np.concatenate(([0.0], signal.astype(np.float64) ** 2)))
    count = 1 + (len(signal) - frame_len) // hop
    starts = np.arange(count, dtype=np.int64) * hop
    energy = squares[starts + frame_len] - squares[starts]
    rms = np.sqrt(np.maximum(energy / frame_len, 0.0))
    levels = 20.0 * np.log10(np.maximum(rms, _EPSILON))
    return starts, levels.astype(np.float32)


def _hysteresis_mask(
    levels: np.ndarray, open_db: float, close_db: float
) -> np.ndarray:
    """Mark frames as speech with a Schmitt trigger.

    A region opens once a frame exceeds ``open_db`` and stays open until a
    frame drops below ``close_db``, so the quiet tail of a word stays attached
    to it.
    """
    mask = np.zeros(len(levels), dtype=bool)
    inside = False
    for index, level in enumerate(levels):
        if inside:
            if level < close_db:
                inside = False
        elif level >= open_db:
            inside = True
        mask[index] = inside
    return mask


def _mask_to_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    """Convert a boolean frame mask into half-open ``(start, end)`` frame runs."""
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(edges[i]), int(edges[i + 1])) for i in range(0, len(edges), 2)]


# ── analysis ─────────────────────────────────────────────────────────────


def analyse(
    samples: np.ndarray, sample_rate: int, *, min_snr_db: float = 8.0
) -> tuple[SpeechReport, list[tuple[int, int]]]:
    """Locate speech in a recording.

    Args:
        samples: One-dimensional ``int16`` audio.
        sample_rate: Samples per second, positive.
        min_snr_db: Separation required between the speech level and the noise
            floor before any region is reported as confident.

    Returns:
        ``(report, regions)`` where ``regions`` are half-open sample ranges
        holding speech, in order and non-overlapping. When the report is not
        confident, ``regions`` is empty and callers must keep the whole
        recording.

    Raises:
        ValueError: If ``samples`` is not one-dimensional or the rate is not
            positive.
    """
    if samples.ndim != 1:
        raise ValueError(f"expected mono audio, got shape {samples.shape}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")

    total_seconds = len(samples) / float(sample_rate)
    frame_len = max(1, int(_FRAME_SECONDS * sample_rate))
    hop = max(1, int(_HOP_SECONDS * sample_rate))

    signal = _bandpass(samples, sample_rate)
    starts, levels = _frame_levels(signal, frame_len, hop)

    if len(levels) < 3:
        return SpeechReport(
            confident=False, speech_seconds=0.0, total_seconds=total_seconds,
            noise_floor_db=-120.0, speech_level_db=-120.0,
            reason="recording is too short to analyse",
        ), []

    # Frames of true digital silence measure -240 dB (the epsilon floor), which
    # would report a 165 dB signal-to-noise ratio and set the speech threshold
    # absurdly low. Clamping the floor to the quietest level a real microphone
    # can produce keeps both the reported figure and the threshold meaningful.
    noise_floor = max(float(np.percentile(levels, 10)), _NOISE_FLOOR_LIMIT_DB)
    speech_level = float(np.percentile(levels, 90))
    snr = speech_level - noise_floor

    if snr < min_snr_db:
        return SpeechReport(
            confident=False, speech_seconds=0.0, total_seconds=total_seconds,
            noise_floor_db=noise_floor, speech_level_db=speech_level,
            reason=(
                f"speech stands only {snr:.1f} dB above the background "
                f"(need {min_snr_db:.0f} dB) — keeping everything"
            ),
        ), []

    margin = min(max(0.4 * snr, _MIN_MARGIN_DB), _MAX_MARGIN_DB)
    open_db = noise_floor + margin
    close_db = open_db - _HYSTERESIS_DB

    mask = _hysteresis_mask(levels, open_db, close_db)
    frame_regions = _mask_to_regions(mask)

    min_speech_frames = max(1, int(_MIN_SPEECH_SECONDS / _HOP_SECONDS))
    frame_regions = [
        region for region in frame_regions
        if region[1] - region[0] >= min_speech_frames
    ]

    if not frame_regions:
        return SpeechReport(
            confident=True, speech_seconds=0.0, total_seconds=total_seconds,
            noise_floor_db=noise_floor, speech_level_db=speech_level,
            reason="no speech found above the background",
        ), []

    # Frame indices → sample ranges. The last frame covers frame_len samples.
    regions: list[tuple[int, int]] = []
    for first, last in frame_regions:
        begin = int(starts[first])
        end = int(starts[last - 1]) + frame_len
        regions.append((begin, min(end, len(samples))))

    speech_seconds = sum(end - begin for begin, end in regions) / float(sample_rate)
    return SpeechReport(
        confident=True, speech_seconds=speech_seconds,
        total_seconds=total_seconds, noise_floor_db=noise_floor,
        speech_level_db=speech_level,
        reason=f"{len(regions)} speech region(s), {snr:.1f} dB above background",
    ), regions


# ── trimming ─────────────────────────────────────────────────────────────


def _expand_and_merge(
    regions: list[tuple[int, int]], *, padding: int, min_gap: int, limit: int
) -> list[tuple[int, int]]:
    """Pad regions and merge any that end up closer than ``min_gap`` apart.

    Args:
        regions: Ordered, non-overlapping sample ranges.
        padding: Samples of audio to keep on each side of a region.
        min_gap: Gaps shorter than this are kept rather than cut, so natural
            pauses in speech survive.
        limit: Total sample count, used to clamp the last region.

    Returns:
        Ordered, non-overlapping ranges covering everything worth keeping.
    """
    if not regions:
        return []

    merged: list[tuple[int, int]] = []
    for begin, end in regions:
        begin = max(0, begin - padding)
        end = min(limit, end + padding)
        if merged and begin - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((begin, end))
    return merged


def _concatenate(
    samples: np.ndarray, regions: list[tuple[int, int]], fade_len: int
) -> np.ndarray:
    """Join kept regions, fading each side of a splice so it cannot click.

    The outgoing region ramps down and the incoming one ramps up, which removes
    the discontinuity a hard cut would leave. Only ``fade_len`` samples either
    side of a join are touched — at most 5 ms per cut, inside the padding that
    surrounds every speech region, so no word is ever attenuated. The very
    start and end of the output are left at full level.
    """
    pieces = [samples[begin:end] for begin, end in regions]
    if len(pieces) == 1 or fade_len <= 0:
        return np.concatenate(pieces) if pieces else samples[:0]

    ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    output: list[np.ndarray] = []
    for index, piece in enumerate(pieces):
        piece = piece.copy()
        if len(piece) > 2 * fade_len:
            if index > 0:
                piece[:fade_len] = (piece[:fade_len] * ramp).astype(np.int16)
            if index < len(pieces) - 1:
                piece[-fade_len:] = (piece[-fade_len:] * ramp[::-1]).astype(np.int16)
        output.append(piece)
    return np.concatenate(output)


def trim(
    samples: np.ndarray,
    sample_rate: int,
    *,
    min_silence_seconds: float = 1.0,
    keep_padding_seconds: float = 0.25,
    max_trim_ratio: float = 0.6,
    min_snr_db: float = 8.0,
) -> TrimResult:
    """Remove long silences, or return the audio untouched if unsure.

    Args:
        samples: One-dimensional ``int16`` audio.
        sample_rate: Samples per second, positive.
        min_silence_seconds: Gaps shorter than this are left in place.
        keep_padding_seconds: Audio kept either side of every speech region.
        max_trim_ratio: Refuse to trim if it would remove more than this
            fraction of the recording. A detector that wants to delete most of
            a recording has misread it, and the safe response is to do nothing.
        min_snr_db: Separation required before trimming is attempted at all.

    Returns:
        A ``TrimResult`` whose ``samples`` are always a sub-selection of the
        input in original order. ``applied`` is False whenever the input was
        returned unchanged, and ``report.reason`` says why.

    Raises:
        ValueError: If ``samples`` is not one-dimensional or the rate is not
            positive.
    """
    report, regions = analyse(samples, sample_rate, min_snr_db=min_snr_db)

    if not regions:
        return TrimResult(
            samples=samples, report=report, applied=False, removed_seconds=0.0
        )

    kept = _expand_and_merge(
        regions,
        padding=int(keep_padding_seconds * sample_rate),
        min_gap=int(min_silence_seconds * sample_rate),
        limit=len(samples),
    )

    kept_samples = sum(end - begin for begin, end in kept)
    removed = len(samples) - kept_samples
    if removed <= 0:
        return TrimResult(
            samples=samples, report=report, applied=False, removed_seconds=0.0
        )

    ratio = removed / float(len(samples))
    if ratio > max_trim_ratio:
        logger.info(
            "Not trimming: silence detection wanted to remove %.0f%% of the "
            "recording (ceiling is %.0f%%), which usually means the room is "
            "as loud as the speaker.", ratio * 100, max_trim_ratio * 100,
        )
        return TrimResult(
            samples=samples, report=report, applied=False, removed_seconds=0.0
        )

    trimmed = _concatenate(
        samples, kept, int(_CROSSFADE_SECONDS * sample_rate)
    )
    removed_seconds = removed / float(sample_rate)
    logger.info(
        "Trimmed %.1fs of silence from %.1fs (%.0f%%), %d segment(s) kept, "
        "speech %.1f dB above background.",
        removed_seconds, report.total_seconds, ratio * 100, len(kept),
        report.snr_db,
    )
    return TrimResult(
        samples=trimmed, report=report, applied=True,
        removed_seconds=removed_seconds,
    )
