"""
Microphone capture that treats the user's audio as irreplaceable.

Audio arrives on PortAudio's real-time callback thread, is handed to a flush
thread through a lock-free list swap, and is appended to disk by
``wavio.StreamingWavWriter``. The callback never allocates a file handle, never
takes a lock, and never raises — three ways an audio thread can stall or die,
each of which would silently drop the recording in progress.

Guarantees:
- At most ``flush_seconds`` of audio can be lost to a crash or power cut.
- Memory use is flat in recording length.
- The WAV on disk is playable at every instant, not only after ``stop()``.

Design contract:
- {P} ``start()`` is called when not already recording, with a writable
  recordings directory.
- {Q} ``start()`` returns the path being written to and capture is running.
  ``stop()`` returns a complete WAV containing everything captured.
  ``discard()`` leaves no file behind. All three are safe to call from the GTK
  main thread; none of them block on the audio device for more than the
  PortAudio close.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd

from . import paths, wavio
from .settings import Settings
from .wavio import StreamingWavWriter, WavWriteError

logger = logging.getLogger(__name__)

# Peak amplitude (of int16 full scale) below which a block counts as digital
# silence. A live microphone in a quiet room sits well above this; only a muted
# or dead input sits below, so this detects broken capture, not "not speaking".
_SILENCE_PEAK_THRESHOLD = 30

# Sample rates to fall back to, in order, when the device rejects the
# configured one. Downstream stages read the real rate from the WAV header, so
# recording at a different rate is a non-event.
_FALLBACK_SAMPLE_RATES = (48000, 44100, 16000)


class RecorderError(RuntimeError):
    """Raised when capture cannot be started or finished cleanly."""


@dataclass(frozen=True)
class Recording:
    """A finished capture."""

    path: Path
    duration_seconds: float
    sample_rate: int
    # True when the input never rose above the digital-silence floor.
    was_silent: bool


class Recorder:
    """Captures the default (or configured) microphone to a WAV file."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()

        self._recording = False
        self._stream: sd.InputStream | None = None
        self._writer: StreamingWavWriter | None = None
        self._start_time = 0.0
        self._sample_rate = settings.audio.sample_rate

        # Handed from the audio callback to the flush thread by swapping the
        # list object. ``list.append`` and ``list.clear`` are individually
        # atomic under the GIL, so neither side needs a lock.
        self._pending: list[np.ndarray] = []

        self._flush_thread: threading.Thread | None = None
        self._flush_stop = threading.Event()

        # Written by the audio thread, read by the UI thread. Plain float and
        # int assignments are atomic under the GIL; neither needs a lock and
        # the callback must stay lock-free.
        self._last_sound_time = 0.0
        self._level = 0.0
        self._heard_sound = False
        self._callback_errors = 0
        self._last_reported_callback_errors = 0
        # Guards writes to the WAV. Held only around a drain, never around the
        # audio callback, so a slow disk can never stall capture.
        self._writer_lock = threading.Lock()
        # A stream created in advance but not started. Creating one costs
        # 24 ms idle and up to 150 ms under load; starting one costs nothing.
        # Since that creation happens between the key press and the first
        # captured sample, doing it ahead of time is the difference between
        # catching the first word and losing it.
        self._armed: tuple[sd.InputStream, int, str] | None = None
        self._write_failure: str | None = None

    def update_settings(self, settings: Settings) -> None:
        """Adopt new settings for the *next* recording.

        A capture already in flight keeps the settings it started with, so
        changing the device or flush interval mid-recording can never split a
        file across two configurations.
        """
        self._settings = settings
        if self._recording:
            logger.info(
                "Settings changed during a recording; they take effect on the "
                "next one."
            )

    # ── observable state ─────────────────────────────────────────────────

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def duration(self) -> float:
        """Seconds since capture started, or 0.0 when idle."""
        if not self._recording:
            return 0.0
        return time.monotonic() - self._start_time

    @property
    def seconds_since_sound(self) -> float:
        """Seconds since the input last carried signal above the silence floor.

        Grows without bound only while the input is digitally silent, which
        means a muted or dead microphone. Any real signal resets it to ~0.
        """
        if not self._recording:
            return 0.0
        return time.monotonic() - self._last_sound_time

    @property
    def level(self) -> float:
        """Most recent input level in 0.0..1.0, for a live meter."""
        return self._level

    @property
    def write_failure(self) -> str | None:
        """Description of the disk error that stopped writing, if any."""
        return self._write_failure

    # ── lifecycle ────────────────────────────────────────────────────────

    def start(self) -> Path:
        """Open the microphone and begin writing a new recording.

        Returns:
            Path of the WAV now being written.

        Raises:
            RecorderError: If the device or the file cannot be opened. No
                partial file is left behind in that case.
        """
        with self._lock:
            if self._recording:
                raise RecorderError("Already recording")

            audio = self._settings.audio

            # Order matters more than it looks here. The microphone is deaf
            # until stream.start() runs, so everything done before it is speech
            # the user has already said and this app will never have. Creating
            # the directory and the WAV is disk work — measured at 27 ms idle
            # but 124 ms under load — and none of it is needed yet: the
            # callback buffers into memory and the first flush is seconds away.
            # So the stream goes first and the file is created behind it.
            stream, rate, device = self._take_armed(audio)
            self._pending = []
            self._sample_rate = rate
            self._level = 0.0
            try:
                stream.start()
            except sd.PortAudioError as exc:
                stream.close()
                raise RecorderError(
                    f"Could not start the microphone stream: {exc}"
                ) from exc

            # From here the microphone is live, so every failure has to put it
            # back. A full disk, a read-only home or an unmounted recordings
            # drive surfaces as a plain OSError; left bare it would escape
            # start() against this method's documented contract, and the caller
            # — which catches RecorderError — would report nothing at all.
            try:
                directory = paths.ensure_dir(self._settings.storage.recordings_dir)
            except OSError as exc:
                _stop_stream_quietly(stream)
                raise RecorderError(
                    f"Cannot use the recordings folder "
                    f"{self._settings.storage.recordings_dir}: {exc}"
                ) from exc
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            path = directory / f"recording_{stamp}.wav"

            writer = StreamingWavWriter(path, rate)
            try:
                writer.open()
            except WavWriteError as exc:
                _stop_stream_quietly(stream)
                raise RecorderError(f"Cannot open {path.name}: {exc}") from exc

            self._stream = stream
            self._writer = writer
            self._write_failure = None
            self._callback_errors = 0
            self._last_reported_callback_errors = 0
            self._heard_sound = False
            self._start_time = time.monotonic()
            self._last_sound_time = self._start_time
            self._recording = True

            self._flush_stop.clear()
            self._flush_thread = threading.Thread(
                target=self._flush_loop, name="ptt-audio-flush", daemon=True
            )
            self._flush_thread.start()


        logger.info(
            "Recording to %s (%d Hz, device=%s)",
            path.name, rate, device if device is not None else "system default",
        )
        return path

    def stop(self) -> Recording:
        """Finish the recording and return it.

        Returns:
            The finished ``Recording``. Everything captured before this call is
            on disk, including audio still buffered when it was made.

        Raises:
            RecorderError: If no recording was running.
        """
        writer, path = self._teardown()
        if writer is None:
            raise RecorderError("Not recording")

        duration = writer.duration_seconds
        try:
            writer.close()
        except WavWriteError as exc:
            # The audio bytes are already on disk; only the header update
            # failed. Repair it so nothing is lost, and report if that fails.
            logger.error("Final header update failed for %s: %s", path, exc)
            try:
                wavio.repair_header(path)
            except WavWriteError as repair_exc:
                raise RecorderError(
                    f"Recording {path} could not be finalised: {repair_exc}"
                ) from repair_exc
            duration = wavio.duration_seconds(path) or duration

        logger.info("Recording finished: %s (%.1fs)", path.name, duration)
        return Recording(
            path=path,
            duration_seconds=duration,
            sample_rate=self._sample_rate,
            was_silent=not self._heard_sound,
        )

    def discard(self) -> Path | None:
        """Stop capture and delete the file, as if the recording never happened.

        Used for the misclick guard. Only ever removes the file this recorder
        just created, never an arbitrary path.

        Returns:
            The path that was removed, or None when nothing was recording.
        """
        writer, path = self._teardown()
        if writer is None:
            return None
        try:
            writer.close()
        except WavWriteError as exc:
            logger.warning("Ignoring header error on a discarded recording: %s", exc)
        _unlink_quietly(path)
        logger.info("Discarded recording %s", path.name)
        return path

    # ── internals ────────────────────────────────────────────────────────

    def _teardown(self) -> tuple[StreamingWavWriter | None, Path | None]:
        """Stop the stream and flush thread, returning the writer and its path.

        Leaves the writer *open* so the caller decides whether to finalise or
        discard it. Idempotent: returns ``(None, None)`` when already stopped.
        """
        with self._lock:
            if not self._recording:
                return None, None
            self._recording = False
            stream, self._stream = self._stream, None
            writer, self._writer = self._writer, None

        self._flush_stop.set()
        if self._flush_thread is not None:
            self._flush_thread.join(timeout=5.0)
            if self._flush_thread.is_alive():
                logger.critical(
                    "Audio flush thread did not stop within 5s; continuing "
                    "anyway — buffered audio may be incomplete. The final "
                    "drain is serialised against it, so what is written stays "
                    "valid, but the tail of this recording may be missing."
                )
            self._flush_thread = None

        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except sd.PortAudioError as exc:
                logger.error("Error closing the audio stream: %s", exc)

        # Drain whatever the callback produced after the flush thread's last
        # pass, so the tail of the recording is never lost.
        if writer is not None:
            self._drain_to(writer)

        self._level = 0.0
        return writer, (writer.path if writer is not None else None)

    def prearm(self) -> bool:
        """Create the next recording's stream ahead of the key press.

        Safe to call at any time and as often as needed: it does nothing while
        a recording is running or when a matching stream is already waiting.
        The stream is created but never started, so the microphone stays idle
        until an actual recording begins.

        Returns:
            True when a stream is ready, False when one could not be created —
            which is not fatal, since ``start()`` falls back to creating one.
        """
        with self._lock:
            if self._recording:
                return self._armed is not None
            audio = self._settings.audio
            if self._armed is not None and self._armed[2] == audio.input_device:
                return True
            self._discard_armed()
            try:
                device = _resolve_input_device(audio.input_device)
                stream, rate = self._open_stream(device, audio.sample_rate)
            except RecorderError as exc:
                logger.debug("Could not pre-arm the microphone: %s", exc)
                return False
            self._armed = (stream, rate, audio.input_device)
            return True

    def _take_armed(self, audio) -> tuple[sd.InputStream, int, int | None]:
        """Hand over the pre-armed stream, or build one now. Caller holds the lock."""
        if self._armed is not None and self._armed[2] == audio.input_device:
            stream, rate, _name = self._armed
            self._armed = None
            return stream, rate, _resolve_input_device(audio.input_device)
        self._discard_armed()
        device = _resolve_input_device(audio.input_device)
        stream, rate = self._open_stream(device, audio.sample_rate)
        return stream, rate, device

    def _discard_armed(self) -> None:
        """Throw away a pre-armed stream. Caller holds the lock."""
        if self._armed is None:
            return
        stream, _rate, _name = self._armed
        self._armed = None
        try:
            stream.close()
        except sd.PortAudioError as exc:
            logger.debug("Could not close the pre-armed stream: %s", exc)

    def _open_stream(
        self, device: int | None, preferred_rate: int
    ) -> tuple[sd.InputStream, int]:
        """Open an input stream, falling back through known-good sample rates.

        Returns:
            ``(stream, sample_rate)`` for a stream that is created but not yet
            started.

        Raises:
            RecorderError: If no rate worked. The message lists what was tried.
        """
        attempts: list[int] = [preferred_rate]
        attempts += [r for r in _FALLBACK_SAMPLE_RATES if r != preferred_rate]

        failures: list[str] = []
        for rate in attempts:
            try:
                stream = sd.InputStream(
                    samplerate=rate,
                    channels=1,
                    dtype="int16",
                    device=device,
                    blocksize=int(rate * 0.05),  # 50 ms blocks
                    callback=self._audio_callback,
                )
            except (sd.PortAudioError, ValueError) as exc:
                failures.append(f"{rate} Hz: {exc}")
                continue
            if rate != preferred_rate:
                logger.warning(
                    "Microphone rejected %d Hz; recording at %d Hz instead.",
                    preferred_rate, rate,
                )
            return stream, rate

        raise RecorderError(
            "Could not open the microphone. Tried "
            + "; ".join(failures)
        )

    def _audio_callback(self, indata: np.ndarray, frames: int,
                        time_info, status: sd.CallbackFlags) -> None:
        """PortAudio callback. Must never raise and must never block.

        Anything that goes wrong here is counted and reported by the flush
        thread, because logging from a real-time audio callback can stall the
        device and drop blocks.
        """
        try:
            if status:
                self._callback_errors += 1

            block = indata.copy()
            self._pending.append(block)

            if block.size:
                # abs() overflows at int16 minimum, so derive the peak from
                # min/max promoted to Python ints.
                peak = max(int(block.max()), -int(block.min()))
                self._level = min(1.0, peak / 32768.0)
                if peak > _SILENCE_PEAK_THRESHOLD:
                    self._last_sound_time = time.monotonic()
                    self._heard_sound = True
        except Exception:
            self._callback_errors += 1

    def _flush_loop(self) -> None:
        """Append buffered audio to disk every ``flush_seconds``."""
        interval = self._settings.audio.flush_seconds
        while not self._flush_stop.wait(timeout=interval):
            writer = self._writer
            if writer is None:
                continue
            self._drain_to(writer)
            self._report_callback_errors()

    def _drain_to(self, writer: StreamingWavWriter) -> None:
        """Move everything the callback has produced into the WAV.

        Serialised against itself. When the flush thread overruns the 5 s join,
        ``_teardown`` drains the same writer from another thread; both would
        take a slice of the same pending buffer and seek to the same offset, so
        one payload overwrites the other and the header ends up describing more
        audio than the file holds. That is unreadable audio which
        ``repair_header`` cannot rescue, because by design it only ever *grows*
        the declared size. ``StreamingWavWriter`` documents itself as not
        thread-safe, so the exclusion belongs here.

        A write failure is recorded and reported once rather than raised: the
        flush thread has no caller to propagate to, and the app surfaces
        ``write_failure`` to the user. Audio already written stays valid.
        """
        with self._writer_lock:
            self._drain_locked(writer)

    def _drain_locked(self, writer: StreamingWavWriter) -> None:
        """The body of ``_drain_to``. Caller must hold ``_writer_lock``."""
        pending, self._pending = self._pending, []
        if not pending:
            return
        try:
            block = np.concatenate(pending, axis=0).reshape(-1)
            writer.append(block)
            writer.flush()
        except (WavWriteError, ValueError) as exc:
            if self._write_failure is None:
                self._write_failure = str(exc)
                logger.critical(
                    "Cannot write recording %s: %s. Capture continues, but "
                    "audio from this point on is not being saved.",
                    writer.path, exc,
                )

    def _report_callback_errors(self) -> None:
        """Log new audio-callback problems from a thread where logging is safe."""
        seen = self._callback_errors
        if seen > self._last_reported_callback_errors:
            logger.warning(
                "Audio input reported %d problem(s) (overflow or device glitch) "
                "during this recording.",
                seen - self._last_reported_callback_errors,
            )
            self._last_reported_callback_errors = seen


# ── helpers ──────────────────────────────────────────────────────────────


def _unlink_quietly(path: Path | None) -> None:
    """Remove a file we created ourselves, logging rather than raising."""
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not remove %s: %s", path, exc)


def _stop_stream_quietly(stream: sd.InputStream) -> None:
    """Stop and close a stream that was started before setup finished.

    Used on the failure paths after the microphone is already live: the caller
    is about to raise, and a stream left open would hold the device for the
    rest of the session.
    """
    for action in (stream.stop, stream.close):
        try:
            action()
        except sd.PortAudioError as exc:
            logger.warning("Could not unwind the audio stream: %s", exc)


def _resolve_input_device(name_fragment: str) -> int | None:
    """Map a device-name fragment to a PortAudio input index.

    Args:
        name_fragment: Case-insensitive substring of the device name. Empty
            means "use the system default".

    Returns:
        The device index, or None for the system default. An unmatched
        fragment logs a warning and falls back to the default rather than
        failing the recording — a renamed microphone must not cost the user
        their audio.
    """
    if not name_fragment:
        return None
    needle = name_fragment.lower()
    try:
        devices = sd.query_devices()
    except sd.PortAudioError as exc:
        logger.error("Cannot enumerate audio devices (%s); using the default", exc)
        return None

    for index, device in enumerate(devices):
        if device.get("max_input_channels", 0) <= 0:
            continue
        if needle in str(device.get("name", "")).lower():
            return index

    logger.warning(
        "No input device matches %r; using the system default instead.",
        name_fragment,
    )
    return None


def list_input_devices() -> list[tuple[int, str]]:
    """Return ``(index, name)`` for every device that can capture audio.

    Returns an empty list when PortAudio cannot be queried, so the settings
    window degrades to "system default" instead of failing to open.
    """
    try:
        devices = sd.query_devices()
    except sd.PortAudioError as exc:
        logger.error("Cannot enumerate audio devices: %s", exc)
        return []
    return [
        (index, str(device.get("name", f"device {index}")))
        for index, device in enumerate(devices)
        if device.get("max_input_channels", 0) > 0
    ]


# A PulseAudio monitor source records the *output* — what the speakers are
# playing — not the microphone. Offering one as an input invites silently
# recording system audio instead of the user, so they are left out.
_MONITOR_MARKERS = (".monitor", " monitor")

# Longest device label shown in the settings window. Names like
# "alsa_input.usb-Dialog_Semiconductor__UK__Ltd_MateView_GT_e7e1cf1615-01
# .analog-stereo" run to 84 characters, and a combo box asks for the width of
# its longest entry — which crushed every description beside it.
_LABEL_LIMIT = 30


def describe_input_devices() -> list[tuple[str, str]]:
    """Return ``(value, label)`` for the microphones worth offering.

    Returns:
        Pairs of the name to store in settings and a short label to show.
        Monitor sources are excluded, duplicates are collapsed, and long names
        are shortened for display while the stored value stays exact — matching
        is done on the stored value, so shortening cannot break device
        selection.
    """
    seen: set[str] = set()
    described: list[tuple[str, str]] = []

    for _index, name in list_input_devices():
        lowered = name.lower()
        if any(marker in lowered for marker in _MONITOR_MARKERS):
            continue
        if name in seen:
            continue
        seen.add(name)

        label = name
        if len(label) > _LABEL_LIMIT:
            label = label[:_LABEL_LIMIT - 1].rstrip(" ._-") + "…"
        described.append((name, label))

    return described
