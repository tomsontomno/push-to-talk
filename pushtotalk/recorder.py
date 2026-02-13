"""
Audio recorder with continuous disk-save for resilience.

Records 16kHz mono 16-bit PCM. Flushes to disk every N seconds so audio
is never lost, even on crash. The WAV on disk is always valid and playable.
"""

import io
import logging
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from .config import get_config

logger = logging.getLogger(__name__)


class Recorder:
    """Resilient audio recorder with continuous disk-save."""

    def __init__(self, on_duration_update: Optional[Callable[[float], None]] = None):
        """
        Args:
            on_duration_update: Callback fired roughly every second with the
                                current recording duration in seconds.
        """
        self._on_duration_update = on_duration_update

        # State
        self._recording = False
        self._lock = threading.Lock()
        self._audio_chunks: list[np.ndarray] = []
        self._start_time: float = 0.0
        self._stream: Optional[sd.InputStream] = None

        # Disk save
        self._save_path: Optional[Path] = None
        self._backup_path: Optional[Path] = None
        self._flush_thread: Optional[threading.Thread] = None
        self._flush_stop = threading.Event()
        self._flushed_samples: int = 0

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def duration(self) -> float:
        """Current recording duration in seconds."""
        if not self._recording:
            return 0.0
        return time.monotonic() - self._start_time

    def start(self) -> Path:
        """
        Start recording. Returns the path where audio will be saved.
        Raises RuntimeError if already recording.
        """
        with self._lock:
            if self._recording:
                raise RuntimeError("Already recording")

            config = get_config()

            # Prepare file paths
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._save_path = config.recordings_dir / f"recording_{timestamp}.wav"
            self._backup_path = config.recordings_dir / "current_recording.wav"

            # Ensure directory exists
            config.recordings_dir.mkdir(parents=True, exist_ok=True)

            # Reset state
            self._audio_chunks = []
            self._flushed_samples = 0
            self._flush_stop.clear()

            # Write initial WAV header (will be updated on each flush)
            self._write_wav_header(self._save_path, 0)
            self._write_wav_header(self._backup_path, 0)

            # Start audio stream
            self._stream = sd.InputStream(
                samplerate=config.sample_rate,
                channels=config.channels,
                dtype="int16",
                blocksize=int(config.sample_rate * 0.1),  # 100ms blocks
                callback=self._audio_callback,
            )
            self._stream.start()
            self._start_time = time.monotonic()
            self._recording = True

            # Start flush thread
            self._flush_thread = threading.Thread(
                target=self._flush_loop, daemon=True, name="audio-flush"
            )
            self._flush_thread.start()

            logger.info(f"Recording started: {self._save_path}")
            return self._save_path

    def stop(self) -> Path:
        """
        Stop recording. Returns the path to the final WAV file.
        Raises RuntimeError if not recording.
        """
        with self._lock:
            if not self._recording:
                raise RuntimeError("Not recording")

            # Capture duration BEFORE clearing the recording flag
            final_duration = time.monotonic() - self._start_time
            self._recording = False

            # Stop stream
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
                self._stream = None

            # Stop flush thread
            self._flush_stop.set()

        # Wait for flush thread outside lock (it also needs lock)
        if self._flush_thread is not None:
            self._flush_thread.join(timeout=5.0)
            self._flush_thread = None

        # Final flush — write all remaining data
        self._flush_to_disk(final=True)

        logger.info(
            f"Recording stopped. Duration: {final_duration:.1f}s, saved to {self._save_path}"
        )
        return self._save_path

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: dict,
        status: sd.CallbackFlags,
    ) -> None:
        """Called by sounddevice for each audio block."""
        if status:
            logger.warning(f"Audio status: {status}")

        # Copy and store the chunk
        chunk = indata.copy()
        self._audio_chunks.append(chunk)

        # Duration update callback (throttled to ~1/sec via overlay)
        if self._on_duration_update is not None:
            elapsed = time.monotonic() - self._start_time
            try:
                self._on_duration_update(elapsed)
            except Exception:
                pass  # Never let callback errors kill the audio stream

    def _flush_loop(self) -> None:
        """Background thread that flushes audio to disk periodically."""
        config = get_config()
        while not self._flush_stop.wait(timeout=config.flush_interval):
            try:
                self._flush_to_disk(final=False)
            except Exception as e:
                logger.error(f"Flush error (non-fatal): {e}")

    def _flush_to_disk(self, final: bool = False) -> None:
        """Write all buffered audio to disk as a valid WAV file."""
        if not self._audio_chunks:
            return

        config = get_config()

        # Grab all chunks atomically
        chunks = self._audio_chunks.copy()

        # Concatenate all audio data (including previously flushed)
        all_audio = np.concatenate(chunks, axis=0)
        total_samples = len(all_audio)

        if total_samples == 0:
            return

        try:
            # Write complete WAV file (header + all data)
            # This ensures the file is always valid
            self._write_complete_wav(self._save_path, all_audio, config.sample_rate)

            # Also write to backup path
            self._write_complete_wav(self._backup_path, all_audio, config.sample_rate)

            if final:
                logger.info(
                    f"Final flush: {total_samples} samples "
                    f"({total_samples / config.sample_rate:.1f}s)"
                )
            else:
                logger.debug(
                    f"Flushed: {total_samples} samples "
                    f"({total_samples / config.sample_rate:.1f}s)"
                )

        except Exception as e:
            logger.error(f"Failed to flush audio to disk: {e}")
            # On error, try writing to an emergency file
            try:
                emergency = config.recordings_dir / "EMERGENCY_RECOVERY.wav"
                self._write_complete_wav(emergency, all_audio, config.sample_rate)
                logger.info(f"Emergency save succeeded: {emergency}")
            except Exception as e2:
                logger.critical(f"EMERGENCY SAVE ALSO FAILED: {e2}")

    @staticmethod
    def _write_complete_wav(
        path: Path, audio_data: np.ndarray, sample_rate: int
    ) -> None:
        """Write a complete, valid WAV file atomically.

        Writes to a temporary file first, then renames to prevent corruption.
        """
        tmp_path = path.with_suffix(".wav.tmp")
        try:
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(sample_rate)
                wf.writeframes(audio_data.tobytes())

            # Atomic rename (on same filesystem)
            tmp_path.replace(path)
        except Exception:
            # Clean up temp file on error
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    @staticmethod
    def _write_wav_header(path: Path, num_samples: int) -> None:
        """Write a minimal valid WAV header (used for initial file creation)."""
        config = get_config()
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(config.sample_rate)
            wf.writeframes(b"")
