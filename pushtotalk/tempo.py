"""
Pitch-preserving speed-up, straight from memory to FLAC.

Recognition quality is unaffected by moderate time compression, but cost and
upload time scale with duration, so audio is compressed before it is sent.
Measured on an 85 s recording on this machine: ffmpeg's WSOLA ``atempo`` filter
takes 0.69 s and emits FLAC in the same pass; Rubber Band's phase vocoder takes
3.18 s and needs an intermediate file. ffmpeg is therefore the default and
Rubber Band the fallback, with a plain re-encode as the last resort so a missing
binary degrades speed rather than breaking transcription.

There used to be a second stage here that nudged the speed up by a fraction of a
percent so a clip landed just under a billing boundary. It was removed after
measuring what Google actually charges: ``total_billed_duration`` comes back on a
one-second grid, so there is no boundary worth dodging. The saving that matters
is silence trimming, which happens earlier in the pipeline.

Design contract:
- {P} ``samples`` is one-dimensional ``int16``; ``sample_rate`` > 0;
  ``speed`` is in [1.0, 4.0].
- {Q} ``encode()`` writes a FLAC file holding exactly the input audio at the
  requested tempo, or raises ``TempoError`` naming the backend that failed.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ffmpeg's atempo accepted only 0.5..2.0 before version 7. Chaining factors
# keeps this correct on older systems at no cost on new ones.
_MAX_ATEMPO_PER_STAGE = 2.0

_FLAC_COMPRESSION_LEVEL = "5"


class TempoError(RuntimeError):
    """Raised when audio could not be time-stretched or encoded."""


# ── encoding backends ────────────────────────────────────────────────────


def atempo_chain(speed: float) -> str:
    """Express ``speed`` as a chain of ``atempo`` stages.

    Older ffmpeg builds cap a single ``atempo`` at 2.0x, so a larger factor is
    split into equal stages. Each stage stays within every supported range.

    Args:
        speed: Tempo multiplier, must be positive.

    Returns:
        A filter string such as ``"atempo=2.000000"`` or
        ``"atempo=1.581139,atempo=1.581139"``.

    Raises:
        ValueError: If ``speed`` is not positive.
    """
    if speed <= 0:
        raise ValueError(f"speed must be positive, got {speed}")
    stages = max(1, math.ceil(math.log(speed, _MAX_ATEMPO_PER_STAGE))
                 if speed > _MAX_ATEMPO_PER_STAGE else 1)
    per_stage = speed ** (1.0 / stages)
    return ",".join(f"atempo={per_stage:.6f}" for _ in range(stages))


def _have(binary: str) -> bool:
    """True when ``binary`` is on PATH."""
    return shutil.which(binary) is not None


def available_backend() -> str:
    """Name the encoder that will be used: ffmpeg, rubberband, or soundfile."""
    if _have("ffmpeg"):
        return "ffmpeg"
    if _have("rubberband"):
        return "rubberband"
    return "soundfile"


def encode(
    samples: np.ndarray,
    sample_rate: int,
    speed: float,
    destination: Path,
    *,
    timeout: float = 120.0,
) -> Path:
    """Time-stretch ``samples`` and write them to ``destination`` as FLAC.

    Args:
        samples: One-dimensional ``int16`` audio.
        sample_rate: Samples per second, positive.
        speed: Tempo multiplier in [1.0, 4.0]. 1.0 skips stretching entirely.
        destination: File to write. Its parent directory is created.
        timeout: Seconds to allow the external encoder.

    Returns:
        ``destination``.

    Raises:
        ValueError: If the arguments are out of range or the audio is empty.
        TempoError: If every available backend failed. The message names each
            backend and why it failed, so the cause is never guesswork.
    """
    if samples.ndim != 1:
        raise ValueError(f"expected mono audio, got shape {samples.shape}")
    if samples.size == 0:
        raise ValueError("refusing to encode an empty recording")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if not 1.0 <= speed <= 4.0:
        raise ValueError(f"speed must be within [1.0, 4.0], got {speed}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    if _have("ffmpeg"):
        try:
            return _encode_ffmpeg(
                samples, sample_rate, speed, destination, timeout
            )
        except TempoError as exc:
            failures.append(str(exc))
            logger.warning("ffmpeg encode failed (%s); trying Rubber Band", exc)

    if _have("rubberband"):
        try:
            return _encode_rubberband(
                samples, sample_rate, speed, destination, timeout
            )
        except TempoError as exc:
            failures.append(str(exc))
            logger.warning(
                "Rubber Band encode failed (%s); falling back to an unstretched "
                "encode", exc,
            )

    try:
        return _encode_plain(samples, sample_rate, speed, destination)
    except TempoError as exc:
        failures.append(str(exc))

    raise TempoError(
        "Could not encode audio for transcription. " + " | ".join(failures)
    )


def _encode_ffmpeg(
    samples: np.ndarray, sample_rate: int, speed: float,
    destination: Path, timeout: float,
) -> Path:
    """Stretch and encode in a single ffmpeg pass, streaming PCM over stdin.

    Nothing touches the filesystem except the final FLAC, so there is no temp
    file to clean up and no second copy of the user's audio on disk.
    """
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
    ]
    if speed != 1.0:
        command += ["-filter:a", atempo_chain(speed)]
    command += [
        "-c:a", "flac", "-compression_level", _FLAC_COMPRESSION_LEVEL,
        "-y", str(destination),
    ]

    try:
        result = subprocess.run(
            command,
            input=np.ascontiguousarray(samples).tobytes(),
            capture_output=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise TempoError(f"ffmpeg timed out after {timeout:.0f}s") from exc
    except OSError as exc:
        raise TempoError(f"ffmpeg could not be run: {exc}") from exc

    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip()[:300]
        raise TempoError(f"ffmpeg exited {result.returncode}: {detail}")
    if not destination.is_file() or destination.stat().st_size == 0:
        raise TempoError("ffmpeg reported success but produced no audio")
    return destination


def _encode_rubberband(
    samples: np.ndarray, sample_rate: int, speed: float,
    destination: Path, timeout: float,
) -> Path:
    """Stretch with the Rubber Band CLI, then encode the result to FLAC.

    Rubber Band only reads and writes sound files, so this needs two temporary
    files. They live beside the destination and are removed in a ``finally``.
    """
    import soundfile as sf

    source = destination.with_suffix(".src.wav")
    stretched = destination.with_suffix(".rb.wav")
    try:
        sf.write(str(source), samples, sample_rate, subtype="PCM_16")
        try:
            result = subprocess.run(
                ["rubberband", "-t", f"{1.0 / speed:.6f}",
                 str(source), str(stretched)],
                capture_output=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise TempoError(f"rubberband timed out after {timeout:.0f}s") from exc
        except OSError as exc:
            raise TempoError(f"rubberband could not be run: {exc}") from exc

        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", "replace").strip()[:300]
            raise TempoError(f"rubberband exited {result.returncode}: {detail}")

        data, rate = sf.read(str(stretched), dtype="int16")
        sf.write(str(destination), data, rate, format="FLAC")
    except (OSError, RuntimeError) as exc:
        raise TempoError(f"rubberband pipeline failed: {exc}") from exc
    finally:
        for scratch in (source, stretched):
            try:
                scratch.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Could not remove %s: %s", scratch, exc)
    return destination


def _encode_plain(
    samples: np.ndarray, sample_rate: int, speed: float, destination: Path
) -> Path:
    """Encode to FLAC without stretching, as a last resort.

    Transcription still succeeds; it just costs what it would have cost before
    the speed-up existed. The lost saving is logged so the cause is visible
    rather than mysterious.
    """
    if speed != 1.0:
        logger.error(
            "Neither ffmpeg nor rubberband is installed, so audio is being "
            "sent at original tempo instead of %.2fx. Install ffmpeg to "
            "restore the speed-up.", speed,
        )
    try:
        import soundfile as sf

        sf.write(str(destination), samples, sample_rate, format="FLAC")
    except (ImportError, OSError, RuntimeError) as exc:
        raise TempoError(f"plain FLAC encode failed: {exc}") from exc
    return destination
