"""
Application controller that orchestrates all components.

State machine supports concurrent recording + transcription:
- is_recording: bool, currently recording audio
- transcription_active: bool, a transcription is in-flight

Hotkey behavior:
  IDLE → start recording
  RECORDING → stop recording, start transcription
  TRANSCRIBING (no recording) → start new recording (stacked overlays)
  TRANSCRIBING + RECORDING → stop recording, queue second transcription
"""

import enum
import logging
import threading
import time
from pathlib import Path
from typing import Optional

import gi

gi.require_version("Gtk", "3.0")

from gi.repository import GLib, Gtk  # noqa: E402

from .audio_processor import cleanup_chunks, process_audio
from .clipboard import copy_to_clipboard
from .config import get_config
from .hotkey import HotkeyListener
from .overlay import Overlay
from .prefs import get_pref, load_prefs
from .recorder import Recorder
from .retry_manager import RetryManager
from .settings_window import SettingsWindow
from .transcriber import transcribe_chunks
from .tray import TrayIcon

logger = logging.getLogger(__name__)

# Maximum API retries per transcription attempt
_MAX_RETRIES = 3
_RETRY_BACKOFF = [2, 5, 10]  # seconds


class App:
    """
    Main application controller.

    Uses independent flags instead of a single state enum to support
    concurrent recording and transcription.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._is_recording = False
        self._transcription_active = False

        self._recording_start_time: float = 0.0
        self._current_wav_path: Optional[Path] = None
        self._duration_timer: Optional[int] = None

        # Components
        self._overlay: Optional[Overlay] = None
        self._recorder: Optional[Recorder] = None
        self._tray: Optional[TrayIcon] = None
        self._settings: Optional[SettingsWindow] = None
        self._hotkey: Optional[HotkeyListener] = None
        self._retry_manager: Optional[RetryManager] = None

    def initialize(self) -> None:
        """Initialize all components. Must be called from GTK main thread."""
        logger.info("Initializing PushToTalk application...")

        config = get_config()
        errors = config.validate()
        if errors:
            for err in errors:
                logger.error(f"Config error: {err}")
            raise RuntimeError(
                "Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors)
            )

        # Create components
        logger.debug("Creating overlay...")
        self._overlay = Overlay()
        self._overlay.initialize()
        logger.debug("Overlay created OK")

        logger.debug("Creating recorder...")
        self._recorder = Recorder(on_duration_update=self._on_duration_update)
        logger.debug("Recorder created OK")

        logger.debug("Creating retry manager...")
        self._retry_manager = RetryManager()
        logger.debug("Retry manager OK")

        logger.debug("Creating settings window...")
        self._settings = SettingsWindow()
        self._settings.set_on_position_changed(self._on_overlay_position_changed)
        logger.debug("Settings window created OK")

        logger.debug("Creating tray icon...")
        self._tray = TrayIcon(
            on_settings_click=self._on_settings_click,
            on_quit_click=self._on_quit_click,
            on_overlay_toggle=self._on_overlay_toggle,
        )
        tray_ok = self._tray.initialize()
        if not tray_ok:
            logger.warning("System tray not available, running without tray icon")
        logger.debug("Tray icon created OK")

        # Load user preferences
        load_prefs()

        logger.debug("Starting hotkey listener...")
        self._hotkey = HotkeyListener(on_trigger=self._on_hotkey_trigger)
        self._hotkey.start()
        logger.debug("Hotkey listener started OK")

        self._tray.set_idle()
        logger.info("PushToTalk ready! Press hotkey to start recording.")

    # ──── Hotkey handling ────

    def _on_hotkey_trigger(self) -> None:
        """Called from hotkey thread — routes to GTK main thread."""
        GLib.idle_add(self._handle_hotkey)

    def _handle_hotkey(self) -> bool:
        """Handle hotkey press on the GTK main thread."""
        with self._lock:
            recording = self._is_recording
            transcribing = self._transcription_active

        if recording:
            # Currently recording → stop and transcribe
            self._stop_recording()
        elif transcribing:
            # Transcription in-flight, no recording → start new recording
            # (stacked overlays: transcription on top, recording on bottom)
            logger.info("Starting recording while transcription is in-flight")
            self._start_recording()
        else:
            # Idle → start recording
            self._start_recording()

        return False

    # ──── Recording ────

    def _start_recording(self) -> None:
        """Start recording audio."""
        try:
            wav_path = self._recorder.start()
            self._current_wav_path = wav_path
            self._recording_start_time = time.monotonic()

            with self._lock:
                self._is_recording = True

            # Update UI
            if self._tray.show_overlay:
                self._overlay.show_recording(0.0)
            self._tray.set_recording("00:00")

            # Start duration update timer
            self._duration_timer = GLib.timeout_add(1000, self._update_duration)

            logger.info("Recording started")

        except Exception as e:
            logger.error(f"Failed to start recording: {e}")
            self._overlay.show_error(f"Failed to start: {e}")

    def _stop_recording(self) -> None:
        """Stop recording and start transcription."""
        # Grace period check
        elapsed = time.monotonic() - self._recording_start_time
        config = get_config()
        if elapsed < config.min_recording_seconds:
            logger.info(
                f"Ignoring stop — only {elapsed:.1f}s elapsed "
                f"(min {config.min_recording_seconds}s)"
            )
            return

        # Cancel duration timer
        if self._duration_timer is not None:
            GLib.source_remove(self._duration_timer)
            self._duration_timer = None

        try:
            wav_path = self._recorder.stop()

            with self._lock:
                self._is_recording = False
                self._transcription_active = True

            # Show processing — newest event replaces overlay
            if self._tray.show_overlay:
                self._overlay.show_processing()

            self._tray.set_processing()

            # Process in background
            thread = threading.Thread(
                target=self._process_and_transcribe,
                args=(wav_path,),
                daemon=True,
                name="transcribe",
            )
            thread.start()

            logger.info("Recording stopped, processing started")

        except Exception as e:
            logger.error(f"Failed to stop recording: {e}")
            self._overlay.show_error(f"Stop failed: {e}")
            with self._lock:
                self._is_recording = False
            self._tray.set_idle()

    # ──── Transcription pipeline ────

    def _process_and_transcribe(self, wav_path: Path) -> None:
        """
        Background thread: process audio, call API with retries, copy to clipboard.
        """
        try:
            # 1. Process audio (speed up + chunk)
            logger.info(f"Processing audio: {wav_path}")
            chunk_paths = process_audio(wav_path)

            if not chunk_paths:
                GLib.idle_add(
                    self._on_transcription_done, None,
                    "No audio to transcribe", wav_path,
                )
                return

            # 2. Transcribe with retries
            logger.info(f"Transcribing {len(chunk_paths)} chunks...")
            text = None
            last_error = None

            for attempt in range(_MAX_RETRIES):
                try:
                    text = transcribe_chunks(chunk_paths)
                    if text and text.strip():
                        break  # Success
                    last_error = "Empty transcription result"
                except Exception as e:
                    last_error = str(e)
                    logger.warning(
                        f"Transcription attempt {attempt + 1}/{_MAX_RETRIES} "
                        f"failed: {e}"
                    )
                    if attempt < _MAX_RETRIES - 1:
                        time.sleep(_RETRY_BACKOFF[attempt])

            if not text or not text.strip():
                # All retries failed
                if self._retry_manager:
                    self._retry_manager.add_failure(wav_path, last_error or "Unknown")
                GLib.idle_add(
                    self._on_transcription_done, None,
                    f"Transcription failed: {last_error}", wav_path,
                )
                return

            # 3. Copy to clipboard
            success = copy_to_clipboard(text)

            if success:
                GLib.idle_add(
                    self._on_transcription_done, text, None, wav_path,
                )
            else:
                logger.warning("Clipboard failed but transcription succeeded")
                GLib.idle_add(
                    self._on_transcription_done, text,
                    "Transcribed but clipboard copy failed", wav_path,
                )

            # 4. Cleanup chunks
            cleanup_chunks(wav_path)

        except Exception as e:
            logger.error(f"Transcription pipeline error: {e}", exc_info=True)
            if self._retry_manager:
                self._retry_manager.add_failure(wav_path, str(e))
            GLib.idle_add(
                self._on_transcription_done, None,
                f"Error: {str(e)[:100]}", wav_path,
            )

    def _on_transcription_done(
        self, text: Optional[str], error: Optional[str],
        wav_path: Path,
    ) -> bool:
        """Called on GTK main thread when transcription finishes."""
        with self._lock:
            self._transcription_active = False
            still_recording = self._is_recording

        if text and not error:
            # Success — newest event replaces overlay
            word_count = len(text.split())
            msg = f"Copied to clipboard! ({word_count} words)"

            if self._tray.show_overlay:
                self._overlay.show_success(msg)

            if not still_recording:
                self._tray.set_idle()

            self._settings.update_status(
                f'<span foreground="#5ac47d">Ready  ·  '
                f"Last: {word_count} words</span>"
            )
            logger.info(f"Transcription complete: {word_count} words")

            if self._retry_manager:
                self._retry_manager.remove_job(str(wav_path))

        elif text and error:
            # Partial success (transcribe ok, clipboard failed)
            if self._tray.show_overlay:
                self._overlay.show_error(error)

            if not still_recording:
                self._tray.set_idle()

        else:
            # Failure
            if self._tray.show_overlay:
                self._overlay.show_error(error or "Failed")

            if not still_recording:
                self._tray.set_idle()

            self._settings.update_status(
                f'<span foreground="#e05555">{error}</span>'
            )
            logger.error(f"Transcription failed: {error}")

        return False

    # ──── Duration updates ────

    def _on_duration_update(self, duration: float) -> None:
        """Called from recorder's audio thread."""
        pass  # Handled by GLib timer instead

    def _update_duration(self) -> bool:
        """GLib timeout callback — update duration display every second.

        RUNS ON MAIN THREAD (GLib.timeout_add callback).
        Uses direct_ calls for overlay and settings to bypass GLib.idle_add
        priority starvation that was causing visual freezes.
        """
        with self._lock:
            if not self._is_recording:
                return False

        elapsed = time.monotonic() - self._recording_start_time
        minutes = int(elapsed) // 60
        seconds = int(elapsed) % 60
        duration_str = f"{minutes:02d}:{seconds:02d}"

        # Direct calls — no GLib.idle_add, immediate rendering
        if self._tray.show_overlay:
            self._overlay.direct_show_recording(elapsed)

        # Tray uses D-Bus (AppIndicator) — always works, idle_add is fine
        self._tray.set_recording(duration_str)

        # Direct call — bypasses idle_add starvation
        self._settings.direct_update_status(
            f'<span foreground="#e05555">Recording  ·  {duration_str}</span>'
        )

        return True  # Keep timer running

    # ──── Overlay toggle ────

    def _on_overlay_toggle(self, enabled: bool) -> None:
        """Called when user toggles 'Show Overlay' in tray menu."""
        if not enabled:
            self._overlay.hide()
        logger.info(f"Overlay toggled: {'on' if enabled else 'off'}")

    # ──── Retry ────

    def retry_failed(self, wav_path: str) -> None:
        """Retry a failed transcription from the settings window."""
        path = Path(wav_path)
        if not path.exists():
            self._overlay.show_error("Recording file no longer exists")
            return

        with self._lock:
            self._transcription_active = True

        self._overlay.show_processing()
        self._tray.set_processing()

        thread = threading.Thread(
            target=self._process_and_transcribe,
            args=(path, False),
            daemon=True,
            name="retry-transcribe",
        )
        thread.start()

    # ──── Overlay position ────

    def _on_overlay_position_changed(self, x: int, y: int) -> None:
        """Called from settings window when user picks a new overlay position."""
        self._overlay.set_position(x, y)
        logger.info(f"Overlay position set to ({x}, {y})")

    # ──── Menu callbacks ────

    def _on_settings_click(self) -> None:
        self._settings.toggle()

    def _on_quit_click(self) -> None:
        logger.info("Quit requested")
        self.shutdown()

    # ──── Shutdown ────

    def shutdown(self) -> None:
        """Gracefully shut down all components."""
        logger.info("Shutting down PushToTalk...")

        if self._hotkey:
            self._hotkey.stop()

        with self._lock:
            if self._is_recording:
                try:
                    self._recorder.stop()
                    logger.info("Stopped active recording during shutdown")
                except Exception as e:
                    logger.error(f"Error stopping recording: {e}")

        if self._duration_timer is not None:
            GLib.source_remove(self._duration_timer)

        if self._overlay:
            self._overlay.destroy()
        if self._settings:
            self._settings.destroy()
        if self._tray:
            self._tray.destroy()

        Gtk.main_quit()
        logger.info("PushToTalk shut down.")
