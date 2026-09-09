"""
Append-only WAV writing, built so a crash costs at most one flush interval.

The previous implementation kept the whole recording in memory and rewrote the
entire file on every flush — quadratic I/O that wrote gigabytes for a long
recording and lost everything if the process died between rewrites. This module
appends new frames to the end of the file and then patches the two size fields
in the 44-byte header, so:

- the file on disk is a valid, playable WAV after every flush;
- memory stays flat regardless of recording length;
- bytes are ``fsync``-ed before the header claims them, so a header can only
  ever *understate* what is on disk — never point past it.

That last property is what makes ``repair_header`` safe: a truncated header is
repaired from the real file size without ever inventing data.

Design contract:
- {P} The target directory exists and is writable; ``sample_rate`` > 0;
  frames are C-contiguous ``int16`` with the declared channel count.
- {Q} After ``flush()`` returns, every frame passed to ``write()`` is durably
  on disk and reachable through the header. After ``close()`` the file is a
  complete WAV. Any I/O failure propagates with the path in the message.
"""

from __future__ import annotations

import logging
import os
import struct
import wave
from pathlib import Path
from typing import BinaryIO

import numpy as np

logger = logging.getLogger(__name__)

# Canonical 44-byte PCM WAV header layout.
_HEADER_SIZE = 44
_RIFF_SIZE_OFFSET = 4      # uint32: 36 + data_bytes
_DATA_SIZE_OFFSET = 40     # uint32: data_bytes
_MAX_DATA_BYTES = 0xFFFFFFFF - (_HEADER_SIZE - 8)


class WavWriteError(OSError):
    """Raised when a recording cannot be written or finalised."""


def _build_header(sample_rate: int, channels: int, sample_width: int,
                  data_bytes: int) -> bytes:
    """Build a complete 44-byte PCM WAV header.

    Args:
        sample_rate: Frames per second, must be positive.
        channels: Channel count, must be positive.
        sample_width: Bytes per sample per channel (2 for 16-bit).
        data_bytes: Size of the audio payload that follows.

    Returns:
        Exactly 44 bytes.
    """
    byte_rate = sample_rate * channels * sample_width
    block_align = channels * sample_width
    return struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + data_bytes, b"WAVE",
        b"fmt ", 16, 1, channels, sample_rate, byte_rate,
        block_align, sample_width * 8,
        b"data", data_bytes,
    )


class StreamingWavWriter:
    """Writes a 16-bit PCM WAV incrementally, keeping it valid at all times.

    Not thread-safe by itself: the recorder owns one writer and only its flush
    thread calls into it, with the audio callback handing over buffers through
    a lock-free list swap.
    """

    def __init__(self, path: Path, sample_rate: int, *,
                 channels: int = 1, sample_width: int = 2) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")
        if sample_width != 2:
            raise ValueError(
                f"only 16-bit audio is supported, got sample_width={sample_width}"
            )
        self.path = path
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        self._handle: BinaryIO | None = None
        self._data_bytes = 0
        self._header_data_bytes = 0
        self._overflow_reported = False

    # ── lifecycle ────────────────────────────────────────────────────────

    def open(self) -> None:
        """Create the file and write an empty but valid header.

        Raises:
            WavWriteError: If the file cannot be created.
        """
        if self._handle is not None:
            raise RuntimeError(f"Writer for {self.path} is already open")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Deliberately not a context manager: the writer owns this
            # handle for the whole recording and closes it in close().
            handle = open(self.path, "w+b")  # noqa: SIM115
            handle.write(
                _build_header(self.sample_rate, self.channels,
                              self.sample_width, 0)
            )
            handle.flush()
            os.fsync(handle.fileno())
        except OSError as exc:
            raise WavWriteError(f"Cannot create recording {self.path}: {exc}") from exc
        self._handle = handle
        self._data_bytes = 0
        self._header_data_bytes = 0

    @property
    def is_open(self) -> bool:
        return self._handle is not None

    @property
    def frames_written(self) -> int:
        """Frames durably appended so far (excludes anything not yet written)."""
        return self._data_bytes // (self.channels * self.sample_width)

    @property
    def duration_seconds(self) -> float:
        """Duration of the audio written so far."""
        return self.frames_written / float(self.sample_rate)

    # ── writing ──────────────────────────────────────────────────────────

    def append(self, frames: np.ndarray) -> int:
        """Append audio frames and make them durable.

        Args:
            frames: ``int16`` samples, shape ``(n,)`` or ``(n, channels)``.
                Empty arrays are accepted and do nothing.

        Returns:
            Number of bytes appended.

        Raises:
            WavWriteError: On any write failure, or once the 4 GiB WAV limit is
                reached. The bytes written before the failure stay valid and
                reachable, because the header is patched only after a
                successful, fsync-ed data write.
            ValueError: If ``frames`` is not int16.
        """
        if self._handle is None:
            raise RuntimeError(f"Writer for {self.path} is not open")
        if frames.size == 0:
            return 0
        if frames.dtype != np.int16:
            raise ValueError(f"expected int16 frames, got {frames.dtype}")

        payload = np.ascontiguousarray(frames).tobytes()
        if self._data_bytes + len(payload) > _MAX_DATA_BYTES:
            if not self._overflow_reported:
                self._overflow_reported = True
                logger.critical(
                    "Recording %s reached the 4 GiB WAV limit; refusing further "
                    "writes. Everything captured so far is intact.", self.path,
                )
            raise WavWriteError(
                f"Recording {self.path} reached the maximum WAV size"
            )

        try:
            self._handle.seek(_HEADER_SIZE + self._data_bytes)
            self._handle.write(payload)
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except OSError as exc:
            raise WavWriteError(
                f"Cannot write audio to {self.path}: {exc}"
            ) from exc

        self._data_bytes += len(payload)
        return len(payload)

    def flush(self) -> None:
        """Publish appended bytes by patching the header, then fsync it.

        Cheap and idempotent: does nothing when the header already matches.

        Raises:
            WavWriteError: If the header could not be updated. The audio bytes
                remain on disk and ``repair_header`` can recover them.
        """
        if self._handle is None:
            raise RuntimeError(f"Writer for {self.path} is not open")
        if self._header_data_bytes == self._data_bytes:
            return
        try:
            self._handle.seek(_RIFF_SIZE_OFFSET)
            self._handle.write(struct.pack("<I", 36 + self._data_bytes))
            self._handle.seek(_DATA_SIZE_OFFSET)
            self._handle.write(struct.pack("<I", self._data_bytes))
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except OSError as exc:
            raise WavWriteError(
                f"Cannot update WAV header of {self.path}: {exc}"
            ) from exc
        self._header_data_bytes = self._data_bytes

    def close(self) -> Path:
        """Flush, close, and return the finished file.

        Always releases the file handle, even when the final flush fails — the
        failure is re-raised afterwards so the caller learns about it, but the
        descriptor is never leaked.

        Returns:
            The path to the finished WAV.

        Raises:
            WavWriteError: If the final header update failed.
        """
        if self._handle is None:
            return self.path
        try:
            self.flush()
        finally:
            try:
                self._handle.close()
            except OSError as exc:
                logger.error("Error closing %s: %s", self.path, exc)
            self._handle = None
        return self.path

    def __enter__(self) -> StreamingWavWriter:
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


# ── recovery and inspection ──────────────────────────────────────────────


def repair_header(path: Path) -> bool:
    """Rebuild a WAV header whose size fields understate the file.

    A recording interrupted between an audio write and its header patch keeps
    all of its audio but advertises less of it. This restores the advertised
    length to what the file actually holds.

    Args:
        path: WAV file to inspect. Files that are already consistent, too short
            to hold a header, or not RIFF/WAVE at all are left untouched.

    Returns:
        True if the header was rewritten, False if nothing needed doing.

    Raises:
        WavWriteError: If the file exists but cannot be read or written.
    """
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise WavWriteError(f"Cannot stat {path}: {exc}") from exc

    if size <= _HEADER_SIZE:
        return False

    actual_data = size - _HEADER_SIZE
    if actual_data > _MAX_DATA_BYTES:
        logger.error("%s is larger than a WAV can address; leaving it alone", path)
        return False

    try:
        with open(path, "r+b") as handle:
            head = handle.read(_HEADER_SIZE)
            if len(head) < _HEADER_SIZE:
                return False
            if head[0:4] != b"RIFF" or head[8:12] != b"WAVE":
                logger.warning("%s is not a RIFF/WAVE file; leaving it alone", path)
                return False
            # RIFF/WAVE alone is not enough to know that offset 40 is the data
            # size. A WAV written by anything else may carry LIST/INFO or an
            # extended fmt chunk before `data`, putting some other field there —
            # patching it blind corrupts a file this app never wrote. Only the
            # exact 44-byte layout StreamingWavWriter emits may be touched, and
            # the recordings folder is a user-settable path, so foreign files
            # really can turn up here.
            if (head[12:16] != b"fmt "
                    or struct.unpack_from("<I", head, 16)[0] != 16
                    or head[36:40] != b"data"):
                logger.warning(
                    "%s is a WAV this app did not write (unexpected chunk "
                    "layout); leaving it alone", path,
                )
                return False
            declared = struct.unpack_from("<I", head, _DATA_SIZE_OFFSET)[0]
            block_align = struct.unpack_from("<H", head, 32)[0] or 2
            # Only ever grow the declared size, and only to a whole frame.
            usable = (actual_data // block_align) * block_align
            if declared >= usable:
                return False
            handle.seek(_RIFF_SIZE_OFFSET)
            handle.write(struct.pack("<I", 36 + usable))
            handle.seek(_DATA_SIZE_OFFSET)
            handle.write(struct.pack("<I", usable))
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise WavWriteError(f"Cannot repair WAV header of {path}: {exc}") from exc

    logger.warning(
        "Repaired %s: header claimed %d bytes, file holds %d — recovered %.1fs "
        "of audio that an interrupted run had left unadvertised.",
        path.name, declared, usable, _bytes_to_seconds(head, usable - declared),
    )
    return True


def _bytes_to_seconds(header: bytes, data_bytes: int) -> float:
    """Convert a payload size to seconds using an already-read WAV header."""
    byte_rate = struct.unpack_from("<I", header, 28)[0]
    return data_bytes / float(byte_rate) if byte_rate else 0.0


def duration_seconds(path: Path) -> float | None:
    """Return a WAV's duration in seconds, or None if it cannot be read.

    Uses only the stdlib header parse — no decoding — so it is cheap enough to
    call from a worker thread on every recording.
    """
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            if rate <= 0:
                return None
            return handle.getnframes() / float(rate)
    except (wave.Error, OSError) as exc:
        logger.debug("Cannot read duration of %s: %s", path, exc)
        return None


def read_range_int16(
    path: Path, start_frame: int, frames: int
) -> tuple[np.ndarray, int]:
    """Load part of a WAV as mono ``int16``, without reading the whole file.

    Written for reading a recording that is still being appended to: the header
    is patched after every flush, so at any instant the file describes exactly
    the audio that is durably on disk, and a range inside that is safe to read.
    A 60-minute recording is 115 MB, so loading all of it every few seconds to
    look at the newest chunk is not an option.

    Args:
        path: WAV file to read. May still be growing.
        start_frame: First frame to return, counted from the start of the audio.
        frames: How many frames to return. Fewer are returned near the end.

    Returns:
        ``(samples, sample_rate)``, ``samples`` one-dimensional and possibly
        shorter than requested — empty when ``start_frame`` is at or past the
        end. Multi-channel input is averaged to mono, as in ``read_int16``.

    Raises:
        WavWriteError: If the file cannot be read or is not 16-bit PCM.
        ValueError: If ``start_frame`` or ``frames`` is negative.
    """
    if start_frame < 0 or frames < 0:
        raise ValueError("start_frame and frames must not be negative")
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            if width != 2:
                raise WavWriteError(
                    f"{path} is {width * 8}-bit; only 16-bit PCM is supported"
                )
            total = handle.getnframes()
            if start_frame >= total or frames == 0:
                return np.empty(0, dtype=np.int16), rate
            handle.setpos(start_frame)
            raw = handle.readframes(min(frames, total - start_frame))
    except (OSError, wave.Error) as exc:
        raise WavWriteError(f"Cannot read {path}: {exc}") from exc

    samples = np.frombuffer(raw, dtype="<i2")
    if channels > 1:
        usable = (len(samples) // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
        samples = samples.astype(np.int16)
    return np.ascontiguousarray(samples), rate


def read_int16(path: Path) -> tuple[np.ndarray, int]:
    """Load a WAV as mono ``int16`` samples.

    Args:
        path: WAV file to read.

    Returns:
        ``(samples, sample_rate)`` with ``samples`` one-dimensional. Multi-
        channel input is averaged down to mono, because every downstream stage
        (VAD, tempo, the speech APIs) works on a single channel.

    Raises:
        WavWriteError: If the file cannot be read or holds no usable audio.
    """
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except (wave.Error, OSError) as exc:
        raise WavWriteError(f"Cannot read {path}: {exc}") from exc

    if width != 2:
        raise WavWriteError(
            f"{path} is {width * 8}-bit; only 16-bit recordings are supported"
        )
    if rate <= 0:
        raise WavWriteError(f"{path} declares an invalid sample rate ({rate})")

    samples = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        usable = (len(samples) // channels) * channels
        samples = samples[:usable].reshape(-1, channels)
        samples = samples.mean(axis=1).astype(np.int16)
    return np.ascontiguousarray(samples), rate
