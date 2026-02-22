"""
Audio processor: speeds up audio and chunks it for the transcription API.

Pipeline: WAV file -> speed up (pitch-preserved) -> encode FLAC -> chunk into <=55s segments.
"""

import logging
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyrubberband as pyrb
import soundfile as sf

from .config import get_config

logger = logging.getLogger(__name__)


def process_audio(wav_path: Path) -> List[Path]:
    """
    Full processing pipeline:
    1. Load WAV
    2. Speed up by configured multiplier (pitch-preserved)
    3. Chunk into segments ≤ max_chunk_seconds
    4. Encode each chunk as FLAC (lossless, good compression, API-supported)
    5. Return list of chunk file paths

    The input WAV file is never modified or deleted.
    """
    config = get_config()
    logger.info(
        f"Processing audio: {wav_path} (speed={config.speed}x)"
    )

    # 1. Load audio
    audio, sr = sf.read(wav_path, dtype="int16")
    original_duration = len(audio) / sr
    logger.info(f"Original: {original_duration:.1f}s @ {sr}Hz")

    if len(audio) == 0:
        logger.warning("Empty audio file, nothing to process")
        return []

    # 2. Speed up (pitch-preserved)
    if config.speed != 1.0:
        audio, sr = speed_up(audio, sr, config.speed)
        new_duration = len(audio) / sr
        logger.info(
            f"Sped up {config.speed}x: {original_duration:.1f}s to {new_duration:.1f}s"
        )

    # 3. Chunk
    chunks = chunk_audio(audio, sr, config.chunk_max_seconds)
    logger.info(f"Split into {len(chunks)} chunk(s)")

    # 4. Encode each chunk as FLAC
    chunk_dir = wav_path.parent / f"{wav_path.stem}_chunks"
    chunk_dir.mkdir(exist_ok=True)

    chunk_paths: List[Path] = []
    for i, (chunk_audio_data, chunk_sr) in enumerate(chunks):
        chunk_path = chunk_dir / f"chunk_{i:03d}.flac"
        sf.write(str(chunk_path), chunk_audio_data, chunk_sr, format="FLAC")
        chunk_duration = len(chunk_audio_data) / chunk_sr
        chunk_size_kb = chunk_path.stat().st_size / 1024
        logger.info(
            f"  Chunk {i}: {chunk_duration:.1f}s, {chunk_size_kb:.0f} KB"
        )
        chunk_paths.append(chunk_path)

    return chunk_paths


def speed_up(
    audio: np.ndarray, sample_rate: int, speed: float
) -> Tuple[np.ndarray, int]:
    """
    Speed up audio using Rubber Band time-stretching.

    This preserves pitch while changing tempo — the voice sounds natural
    at any speed. Uses the Rubber Band phase-vocoder algorithm.
    """
    if speed <= 0 or speed > 10:
        raise ValueError(f"Invalid speed: {speed}")

    if speed == 1.0:
        return audio, sample_rate

    # pyrubberband expects float64 audio
    audio_float = audio.astype(np.float64) / 32768.0

    # Time-stretch: rate > 1.0 = faster, pitch stays the same
    stretched = pyrb.time_stretch(audio_float, sample_rate, speed)

    # Convert back to int16
    stretched = np.clip(stretched * 32768.0, -32768, 32767).astype(np.int16)

    return stretched, sample_rate


def chunk_audio(
    audio: np.ndarray,
    sample_rate: int,
    max_seconds: float,
    overlap_seconds: float = 0.5,
) -> List[Tuple[np.ndarray, int]]:
    """
    Split audio into chunks of at most max_seconds.

    Tries to split at low-energy points (silence boundaries) to avoid
    cutting words in half. Falls back to hard split if no silence found.

    Args:
        audio: Audio samples (int16)
        sample_rate: Sample rate in Hz
        max_seconds: Maximum chunk duration in seconds
        overlap_seconds: Look-back window to find silence boundary

    Returns:
        List of (audio_chunk, sample_rate) tuples
    """
    total_samples = len(audio)
    max_samples = int(max_seconds * sample_rate)

    if total_samples <= max_samples:
        return [(audio, sample_rate)]

    chunks: List[Tuple[np.ndarray, int]] = []
    pos = 0

    while pos < total_samples:
        end = min(pos + max_samples, total_samples)

        if end >= total_samples:
            # Last chunk — take everything remaining
            chunks.append((audio[pos:end], sample_rate))
            break

        # Try to find a silence point near the end of this chunk
        split_point = _find_silence_boundary(
            audio, sample_rate, end, overlap_seconds
        )

        chunks.append((audio[pos:split_point], sample_rate))
        pos = split_point

    return chunks


def _find_silence_boundary(
    audio: np.ndarray,
    sample_rate: int,
    target_pos: int,
    window_seconds: float = 0.5,
) -> int:
    """
    Find a low-energy point near target_pos to split at.

    Looks backwards from target_pos within window_seconds to find the
    quietest 50ms frame. Falls back to target_pos if nothing found.
    """
    window_samples = int(window_seconds * sample_rate)
    frame_size = int(0.05 * sample_rate)  # 50ms frames

    search_start = max(0, target_pos - window_samples)
    search_end = target_pos

    if search_end - search_start < frame_size:
        return target_pos

    # Calculate RMS energy for each frame in the search window
    best_pos = target_pos
    best_energy = float("inf")

    for frame_start in range(search_start, search_end - frame_size, frame_size // 2):
        frame = audio[frame_start : frame_start + frame_size].astype(np.float64)
        energy = np.sqrt(np.mean(frame ** 2))

        if energy < best_energy:
            best_energy = energy
            best_pos = frame_start + frame_size  # Split after the quiet frame

    return best_pos


def cleanup_chunks(wav_path: Path) -> None:
    """Remove temporary chunk directory for a recording."""
    chunk_dir = wav_path.parent / f"{wav_path.stem}_chunks"
    if chunk_dir.is_dir():
        shutil.rmtree(chunk_dir, ignore_errors=True)
        logger.debug(f"Cleaned up chunks: {chunk_dir}")


def cleanup_orphaned_chunks(directory: Path) -> int:
    """
    Scan a directory for leftover *_chunks folders and delete them all.

    Called at startup to clean up anything left behind by a previous crash
    or unexpected shutdown.

    Returns:
        Number of chunk directories removed.
    """
    removed = 0
    if not directory.is_dir():
        return removed

    for chunk_dir in directory.glob("*_chunks"):
        if chunk_dir.is_dir():
            shutil.rmtree(chunk_dir, ignore_errors=True)
            logger.info(f"Removed orphaned chunk dir: {chunk_dir}")
            removed += 1

    if removed:
        logger.info(f"Startup cleanup: removed {removed} orphaned chunk dir(s)")
    return removed

