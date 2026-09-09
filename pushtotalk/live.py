"""
Transcribing a recording while it is still being spoken.

The pipeline used to start when the key was released, which means a 60-minute
dictation began 60 minutes of work at the moment the user was ready to read the
result. Nothing about that work needs the recording to be finished, though: a
chunk that is complete is complete, whether or not more speech follows it.

So this watches the growing WAV and sends each chunk off as soon as it exists.
By the time the key is released, everything but the tail has usually been
transcribed already, and the wait collapses to the last chunk.

**It never touches capture.** The recorder writes; this only ever reads, and
reads only the part the writer has already flushed and advertised in the header.
If anything here fails, it gives up and says so, and the caller falls back to
transcribing the finished file the ordinary way — losing time, never words.

Cut points are exact. Each chunk covers ``[consumed, split)`` and ``consumed``
then becomes ``split``, so the chunks plus the final remainder cover every
sample exactly once: no gap, no overlap, no duplicated sentence.

Design contract:
- {P} ``path`` names a WAV this app is currently writing, or has finished
  writing; ``settings`` is the live configuration.
- {Q} ``finish()`` returns the transcript of the whole recording in order, or
  raises. ``segments_done`` counts what was transcribed before the stop, purely
  for reporting. No method modifies the recording.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths, tempo, transcriber, vad, wavio
from .settings import Settings

logger = logging.getLogger(__name__)

# How often the growing file is checked for a complete chunk. Well below the
# time it takes to speak one, so a finished chunk never waits long to be sent.
_POLL_SECONDS = 1.0


@dataclass
class LiveResult:
    """What the live pass produced."""

    text: str
    segments: int
    prefetched: int
    failed: list[str]

    @property
    def complete(self) -> bool:
        return not self.failed


class LiveTranscriber:
    """Sends finished chunks off while the recording continues."""

    def __init__(self, path: Path, settings: Settings) -> None:
        """
        Args:
            path: The WAV being written. Read only, never modified.
            settings: Live configuration, for chunk size, speed and providers.
        """
        self._path = path
        self._settings = settings
        # The recorder falls back through sample rates when the device
        # refuses the preferred one, so the file is the only authority on what
        # its own rate is. Settings are the starting guess until it is read.
        self._rate = settings.audio.sample_rate
        self._rate_confirmed = False
        self._consumed = 0
        self._index = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._futures: list[tuple[int, Future]] = []
        self._workdir = paths.ensure_dir(
            paths.cache_dir() / "live" / path.stem
        )
        self._pool = ThreadPoolExecutor(
            max_workers=settings.transcription.max_concurrent_chunks,
            thread_name_prefix="ptt-live",
        )
        self._watcher: threading.Thread | None = None
        self._failed = False

    @property
    def segments_done(self) -> int:
        """Chunks submitted so far. For reporting, not for control flow."""
        with self._lock:
            return self._index

    # ── lifecycle ────────────────────────────────────────────────────────

    def start(self) -> None:
        """Begin watching. Returns immediately."""
        self._watcher = threading.Thread(
            target=self._watch, name="ptt-live-watch", daemon=True
        )
        self._watcher.start()

    def abandon(self) -> None:
        """Give up without collecting anything — the recording was discarded."""
        self._stop.set()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._cleanup()

    # ── the watcher ──────────────────────────────────────────────────────

    def _watch(self) -> None:
        """Poll the growing file and dispatch every complete chunk."""
        chunk_frames = int(
            self._settings.transcription.chunk_max_seconds
            * self._settings.speed.speed
            * self._rate
        )
        while not self._stop.wait(_POLL_SECONDS):
            try:
                self._dispatch_ready(chunk_frames)
            except Exception as exc:
                # Best effort by design: the finished file is still there and
                # the ordinary path can transcribe all of it.
                logger.warning(
                    "Live transcription stopped early (%s); the recording will "
                    "be transcribed in full when it ends", exc,
                )
                self._failed = True
                return

    def _dispatch_ready(self, chunk_frames: int) -> None:
        """Submit every whole chunk that has appeared since the last check."""
        available = self._available_frames()
        while available - self._consumed >= chunk_frames:
            samples, rate = wavio.read_range_int16(
                self._path, self._consumed, chunk_frames
            )
            if samples.size == 0:
                return
            self._rate = rate
            # Cut at the quietest moment near the end, exactly as the offline
            # splitter does, so a chunk never ends inside a word.
            split = _quiet_split(samples, rate)
            if split <= 0:
                # Cannot happen with the current splitter, but a zero here
                # would spin this loop forever without consuming anything.
                split = samples.size
            self._submit(samples[:split])
            self._consumed += split
            available = self._available_frames()

    def _available_frames(self) -> int:
        """Frames the writer has flushed and advertised, or 0 if unreadable."""
        if not self._rate_confirmed:
            try:
                _empty, rate = wavio.read_range_int16(self._path, 0, 0)
            except wavio.WavWriteError:
                return 0
            self._rate = rate
            self._rate_confirmed = True
        seconds = wavio.duration_seconds(self._path)
        if seconds is None:
            return 0
        return int(seconds * self._rate)

    def _submit(self, samples: np.ndarray) -> None:
        """Encode and transcribe one chunk in the background."""
        with self._lock:
            index = self._index
            self._index += 1
            future = self._pool.submit(self._encode_and_call, index, samples)
            # Appended under the same lock: the watcher thread adds while
            # finish() reads, and an unsynchronised list would drop a chunk.
            self._futures.append((index, future))

    def _encode_and_call(self, index: int, samples: np.ndarray) -> str:
        """Trim, encode and transcribe one chunk. Runs on a pool thread."""
        trimmed = self._trim(samples)
        if trimmed.size == 0:
            return ""
        destination = self._workdir / f"live_{index:04d}.flac"
        tempo.encode(
            trimmed, self._rate, self._settings.speed.speed, destination,
            timeout=self._settings.transcription.api_timeout_seconds,
        )
        text, _provider = transcriber._transcribe_file(destination, self._settings)
        return text

    def _trim(self, samples: np.ndarray) -> np.ndarray:
        """Drop silence inside one chunk, with the same brakes as the offline pass.

        The noise floor is measured from this chunk alone. Over a chunk this
        long that is plenty of material for a stable percentile, and it adapts
        to a room that changes during a long dictation.
        """
        silence = self._settings.silence
        if not silence.enabled:
            return samples
        try:
            return vad.trim(
                samples, self._rate,
                min_silence_seconds=silence.min_silence_seconds,
                keep_padding_seconds=silence.keep_padding_seconds,
                max_trim_ratio=silence.max_trim_ratio,
                min_snr_db=silence.min_snr_db,
            ).samples
        except Exception as exc:
            # Keeping a chunk of untrimmed audio costs a fraction of a cent.
            # Dropping it would cost the words in it.
            logger.warning("Could not trim live chunk: %s — keeping it whole", exc)
            return samples

    # ── collecting ───────────────────────────────────────────────────────

    def finish(self) -> LiveResult:
        """Transcribe whatever is left, then assemble everything in order.

        Returns:
            The whole recording's transcript. Chunks that failed are reported
            in ``failed`` and left out of the text, exactly as the offline path
            does — a partial transcript beats none.

        Raises:
            RuntimeError: If the live pass had already given up, so the caller
                falls back to the ordinary pipeline rather than accepting a
                transcript that is missing its middle.
        """
        self._stop.set()
        if self._watcher is not None:
            self._watcher.join(timeout=5.0)
        if self._failed:
            self._cleanup()
            raise RuntimeError("live transcription gave up; use the full pipeline")

        prefetched = self.segments_done
        try:
            self._dispatch_remainder()
        except Exception as exc:
            self._cleanup()
            raise RuntimeError(f"could not read the recording's tail: {exc}") from exc

        with self._lock:
            pending = list(self._futures)
        parts: list[tuple[int, str]] = []
        failed: list[str] = []
        for index, future in pending:
            try:
                parts.append((index, future.result()))
            except Exception as exc:
                logger.error("Live chunk %d failed: %s", index, exc)
                failed.append(str(exc))
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._cleanup()

        parts.sort(key=lambda item: item[0])
        text = " ".join(part.strip() for _i, part in parts if part.strip())
        return LiveResult(
            text=text, segments=len(pending),
            prefetched=prefetched, failed=failed,
        )

    def _dispatch_remainder(self) -> None:
        """Send everything after the last cut point, however short."""
        available = self._available_frames()
        remaining = available - self._consumed
        if remaining <= 0:
            return
        samples, rate = wavio.read_range_int16(
            self._path, self._consumed, remaining
        )
        if samples.size == 0:
            return
        self._rate = rate
        self._submit(samples)
        self._consumed += samples.size

    def _cleanup(self) -> None:
        """Remove the scratch directory. Safe to call more than once."""
        import shutil

        if not self._workdir.exists():
            return
        try:
            shutil.rmtree(self._workdir)
        except OSError as exc:
            logger.warning("Could not remove %s: %s", self._workdir, exc)


def _quiet_split(samples: np.ndarray, rate: int) -> int:
    """Index to cut at: the quietest frame near the end of the chunk.

    Delegates to the offline splitter rather than reimplementing it, so a live
    chunk ends exactly where an offline one would — in a pause, not inside a
    word.

    Args:
        samples: The candidate chunk, one-dimensional ``int16``.
        rate: Samples per second, positive.

    Returns:
        A cut index in ``(0, len(samples)]``. Falls back to the full length when
        the chunk is too short to search.
    """
    from .pipeline import _quietest_point

    return _quietest_point(samples, rate, len(samples), 0)
