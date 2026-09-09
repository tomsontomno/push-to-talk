"""
The controller: what happens between pressing a key and reading the result.

There are two shortcuts and one pipeline. Dictation puts the transcript on the
clipboard; Ask sends the same transcript to a model and puts the answer there
instead. Everything before that last step — capture, silence trimming,
speed-up, chunking, transcription — is shared, which is why adding Ask cost one
module rather than a second audio stack.

State is deliberately two independent facts rather than one enum: whether a
recording is running, and how many jobs are in flight. They overlap on purpose
— you can start dictating again while the previous transcription is still
being processed, and the interface only returns to idle when the last job
finishes.

The misclick guard is the one place the app deletes something. A recording
stopped inside the configured window is discarded outright, as if it never
happened: no file, no upload, no entry in the archive. It only ever removes the
file this app created moments earlier.

Threading rule: everything that touches GTK runs on the main thread, and every
worker hands back through ``GLib.idle_add``. The recorder's audio callback
touches neither.

Design contract:
- {P} ``initialize()`` ran and the GTK main loop is running.
- {Q} Every hotkey press leaves the app in a consistent state, and every
  recording either produces a result, is deliberately discarded, or leaves its
  audio on disk for a retry. Nothing is ever silently dropped.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from datetime import datetime
import time
from dataclasses import dataclass, replace
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")

from gi.repository import GLib, Gtk

from . import (
    archive, ask, clipboard, hotkey, overlay as overlay_module, paths,
    live, pipeline, recorder as recorder_module, result_window, router, storage,
    theme, transcriber, warmup, wavio,
)
from .stats import build_stats, format_stats_line
from . import settings as settings_module
from .text_cleanup import collapse_repetitions
from .settings import Settings
from .settings_window import SettingsWindow
from .tray import TrayIcon

logger = logging.getLogger(__name__)

ACTION_TRANSCRIBE = "transcribe"
ACTION_ASK = "ask"
# Not a hotkey action: set when an existing recording is run through the
# pipeline again, so the archive can tell a re-transcription from the original.
ACTION_RETRY = "retry"

# The overlay clock and level meter refresh at this rate; the tray label only
# changes when the displayed second does.
_TICK_MS = 100


# Longest error text put in front of the user. The overlay wraps and the tray
# label is short, so a provider's full diagnostic belongs in the log, not on
# screen.
_MESSAGE_LIMIT = 90


def _when_short(raw: object) -> str:
    """Format an archive timestamp for a status line, or say it is unknown."""
    if not isinstance(raw, str):
        return "an earlier recording"
    try:
        stamp = datetime.fromisoformat(raw)
    except ValueError:
        return "an earlier recording"
    today = datetime.now().date()
    if stamp.date() == today:
        return f"{stamp:%H:%M}"
    return f"{stamp:%d.%m. %H:%M}"


def _short(message: str) -> str:
    """Trim a message to something that fits the overlay."""
    flat = " ".join(str(message).split())
    if len(flat) <= _MESSAGE_LIMIT:
        return flat
    return flat[:_MESSAGE_LIMIT - 1].rstrip() + "…"


def _clock(seconds: float) -> str:
    """Format elapsed seconds as MM:SS, the way both indicators show it."""
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


@dataclass
class _Job:
    """One recording being turned into a result."""

    path: Path
    action: str
    started: float


class App:
    """Owns every component and the state machine that drives them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recording_action: str | None = None
        self._active_jobs = 0
        self._in_flight: set[str] = set()

        self._started_at = 0.0
        # True once the double-press window has been used for this recording,
        # so a third press stops rather than toggling the mode again.
        self._double_press_used = False
        self._current_path: Path | None = None
        self._last_recording: Path | None = None
        self._tick_source: int | None = None
        self._last_clock = ""

        self._settings = settings_module.get()

        self._recorder: recorder_module.Recorder | None = None
        self._overlay: overlay_module.Overlay | None = None
        self._tray: TrayIcon | None = None
        self._settings_window: SettingsWindow | None = None
        # True between the stop key and the end of the tail, so a second press
        # in that window cannot schedule a second stop.
        self._stop_pending = False
        # Transcription running alongside the current recording, when enabled.
        self._live: live.LiveTranscriber | None = None
        self._answers: result_window.ResultWindow | None = None
        self._history: result_window.HistoryWindow | None = None
        self._hotkeys: hotkey.HotkeyListener | None = None

    # ── startup ──────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Bring up every component.

        Raises:
            RuntimeError: Only for failures that make the app pointless — no
                microphone, or no readable keyboard. Everything optional (tray,
                overlay) degrades with a warning instead.
        """
        logger.info("Starting %s", paths.APP_NAME)
        warmup.start()
        theme.install()

        self._settings, notes = settings_module.load()
        for note in notes:
            logger.warning("Settings: %s", note)

        self._recover_previous_run()

        self._recorder = recorder_module.Recorder(self._settings)

        try:
            self._overlay = overlay_module.Overlay()
            self._overlay.initialize()
            self._overlay.set_position(self._settings.interface.overlay_position)
            self._overlay.set_scale(self._settings.interface.overlay_scale)
        except Exception as exc:
            # The overlay is a convenience; dictation must work without it.
            self._overlay = None
            logger.error("Overlay unavailable, continuing without it: %s", exc)

        self._settings_window = SettingsWindow(
            on_changed=self._on_settings_changed,
            on_retranscribe=self.retranscribe_last,
        )
        self._answers = result_window.ResultWindow(
            on_copy=self._copy,
            on_ask=self._on_typed_follow_up,
            on_conversation=self._persist_conversation,
        )
        self._history = result_window.HistoryWindow(on_copy=self._copy)

        self._tray = TrayIcon(
            on_dictate=lambda: self._trigger(ACTION_TRANSCRIBE),
            on_ask=lambda: self._trigger(ACTION_ASK),
            on_retranscribe=self.retranscribe_last,
            on_copy_last=self.copy_last_transcript,
            on_settings=self._show_settings,
            on_history=self._show_history,
            on_restart=self.restart,
            on_quit=self.shutdown,
            on_overlay_toggle=self._on_overlay_toggle,
            overlay_enabled=self._settings.interface.show_overlay,
        )
        if not self._tray.initialize():
            logger.warning("Running without a tray icon")

        self._start_hotkeys()

        threading.Thread(
            target=transcriber.prewarm, args=(self._settings,),
            name="ptt-prewarm", daemon=True,
        ).start()

        if self._tray is not None:
            self._tray.set_idle()
        self._refresh_provider_mode()
        # The fallback window expires on a timer rather than an event, so the
        # resting icon needs a periodic nudge to switch back.
        GLib.timeout_add_seconds(30, self._on_provider_timer)
        GLib.idle_add(self._prearm_microphone)
        logger.info("Ready — press the dictation shortcut to start")

    def _recover_previous_run(self) -> None:
        """Repair and tidy anything a previous run left behind.

        Runs before the first recording so a crash costs nothing: interrupted
        WAV headers are repaired in place, scratch directories are removed, and
        any retention policy the user enabled is applied once.
        """
        pipeline.cleanup_orphans()
        pipeline.cleanup_legacy_chunk_dirs(self._settings.storage.recordings_dir)

        directory = self._settings.storage.recordings_dir
        if directory.is_dir():
            repaired = 0
            try:
                candidates = sorted(
                    directory.glob("recording_*.wav"),
                    key=lambda p: p.stat().st_mtime, reverse=True,
                )[:20]
            except OSError as exc:
                logger.warning("Could not scan recordings: %s", exc)
                candidates = []
            for path in candidates:
                try:
                    if wavio.repair_header(path):
                        repaired += 1
                except wavio.WavWriteError as exc:
                    logger.warning("Could not check %s: %s", path.name, exc)
            if repaired:
                logger.warning(
                    "Repaired %d recording(s) left incomplete by a previous run",
                    repaired,
                )

        try:
            result = storage.run_if_enabled(self._settings)
        except Exception as exc:
            logger.error("Retention sweep failed: %s", exc, exc_info=True)
            return
        if result is not None and result.removed:
            logger.info(
                "Startup retention removed %d recording(s), freeing %s",
                result.removed, storage.format_bytes(result.freed_bytes),
            )

    def _start_hotkeys(self) -> None:
        """Resolve and register both shortcuts.

        Raises:
            RuntimeError: If no keyboard can be read, since without one the app
                has no way to be triggered.
        """
        bindings = []
        for action, spec in (
            (ACTION_TRANSCRIBE, self._settings.hotkeys.transcribe),
            (ACTION_ASK, self._settings.hotkeys.ask),
        ):
            if action == ACTION_ASK and not (spec and self._settings.ask.enabled):
                # No separate Ask key by default — a double press of the
                # dictate key does it instead.
                continue
            try:
                bindings.append(hotkey.parse(spec, action))
            except hotkey.HotkeyError as exc:
                logger.error("Ignoring the %s shortcut: %s", action, exc)

        if not bindings:
            raise RuntimeError(
                "No usable shortcut is configured. Fix it in Settings, or "
                f"edit {paths.settings_file()}."
            )

        self._hotkeys = hotkey.HotkeyListener(on_trigger=self._on_hotkey)
        try:
            self._hotkeys.start(bindings)
        except hotkey.HotkeyError as exc:
            self._hotkeys = None
            raise RuntimeError(str(exc)) from exc

    # ── hotkey handling ──────────────────────────────────────────────────

    def _on_hotkey(self, action: str) -> None:
        """Called on the listener thread; hand straight to the main thread."""
        GLib.idle_add(self._trigger, action)

    def _trigger(self, action: str) -> bool:
        """Start, promote, or stop a recording. Runs on the GTK main thread."""
        with self._lock:
            active = self._recording_action

        if active is None:
            self._start_recording(action)
            return False

        # A second press very soon after the start means "make this a
        # question", not "stop". The recording is not interrupted — only its
        # destination changes — so the words spoken during the switch are kept.
        if self._within_double_press() and active == ACTION_TRANSCRIBE:
            self._promote_to_ask()
            return False

        if action != active:
            logger.info(
                "Stopping the %s recording (the %s shortcut was pressed)",
                active, action,
            )
        self._begin_stop()
        return False

    def _begin_stop(self) -> None:
        """React to the stop key at once, but keep the microphone open a moment.

        The key is released after the last word, not on it, and the press then
        travels through evdev and the GTK loop before it arrives here — so
        cutting the audio the instant it lands clips the end of the sentence.

        The tail must not be visible, though. Delaying the whole stop made the
        overlay sit on the running clock for half a second after the press,
        which reads as a lag the app just introduced. So the display switches
        immediately and the microphone keeps running behind it: the user sees
        an instant reaction and still gets the last word.

        Further presses during the tail are ignored: the recording is already
        on its way out, and re-entering here would schedule a second stop.
        """
        if self._stop_pending:
            return
        tail_ms = int(self._settings.audio.tail_seconds * 1000)
        if tail_ms <= 0:
            self._stop_recording()
            return
        self._stop_pending = True
        self._show_stopping()
        GLib.timeout_add(tail_ms, self._finish_stop)

    def _show_stopping(self) -> None:
        """Show that the recording is over, while it quietly continues.

        Only the indicators change here. Nothing touches the recorder, the
        job or ``_recording_action`` — the tail is still being captured and the
        real stop has not run yet.
        """
        self._stop_tick()
        if self._overlay is not None:
            self._overlay.set_alarm(False)
            if self._show_overlay():
                self._overlay.show_processing(
                    "Thinking" if self._pending_action() == ACTION_ASK
                    else "Transcribing"
                )
        if self._tray is not None:
            self._tray.set_working()

    def _pending_action(self) -> str | None:
        """The action of the recording currently stopping, if any."""
        with self._lock:
            return self._recording_action

    def _finish_stop(self) -> bool:
        """Run the real stop once the tail has elapsed. Returns False (one-shot)."""
        self._stop_pending = False
        self._stop_recording()
        # Get the next stream ready now, while nobody is waiting for it.
        GLib.idle_add(self._prearm_microphone)
        return False

    def _prearm_microphone(self) -> bool:
        """Have a microphone stream waiting before the next key press.

        Returns:
            False, so ``GLib.idle_add`` runs this once.
        """
        if self._recorder is not None:
            self._recorder.prearm()
        return False

    def _within_double_press(self) -> bool:
        """True while a second press should be read as a double press.

        The window is measured from when the recording started, and closes for
        good once it has been used, so a third press always stops.
        """
        window_ms = self._settings.hotkeys.ask_double_press_ms
        if window_ms <= 0 or self._double_press_used:
            return False
        return (time.monotonic() - self._started_at) * 1000.0 <= window_ms

    def _promote_to_ask(self) -> None:
        """Turn the running dictation into a question."""
        self._double_press_used = True

        if not ask.is_configured():
            logger.warning(
                "Double press ignored: Ask mode needs GEMINI_API_KEY"
            )
            self._set_status(
                "Ask mode needs GEMINI_API_KEY — still dictating", theme.WORKING
            )
            return

        with self._lock:
            self._recording_action = ACTION_ASK
        logger.info("Double press — this recording becomes a question")

        elapsed = time.monotonic() - self._started_at
        if self._tray is not None:
            self._tray.set_recording(_clock(elapsed), ask=True)
        if self._overlay is not None and self._show_overlay():
            self._overlay.show_recording(
                elapsed, self._recorder.level if self._recorder else 0.0, ask=True
            )
        self._last_clock = ""

    # ── recording ────────────────────────────────────────────────────────

    def _start_recording(self, action: str) -> None:
        """Begin capturing for ``action``."""
        if action == ACTION_ASK and not ask.is_configured():
            self._report_error(
                "Ask mode needs GEMINI_API_KEY — see Settings ▸ Ask"
            )
            return
        if self._recorder is None:
            self._report_error("The recorder is not available")
            return

        try:
            path = self._recorder.start()
        except recorder_module.RecorderError as exc:
            logger.error("Could not start recording: %s", exc)
            self._report_error(str(exc))
            return

        self._live = None
        if self._settings.transcription.live_transcription:
            try:
                self._live = live.LiveTranscriber(path, self._settings)
                self._live.start()
            except Exception as exc:
                # Never let the head start cost the recording itself.
                logger.warning(
                    "Could not start live transcription (%s); the recording "
                    "will be transcribed after it ends", exc,
                )
                self._live = None

        with self._lock:
            self._recording_action = action
            self._current_path = path
        self._started_at = time.monotonic()
        self._last_clock = ""
        self._double_press_used = False

        if self._tray is not None:
            self._tray.set_recording("00:00", ask=action == ACTION_ASK)
        if self._overlay is not None and self._show_overlay():
            self._overlay.show_recording(0.0, 0.0, ask=action == ACTION_ASK)

        if self._tick_source is None:
            self._tick_source = GLib.timeout_add(_TICK_MS, self._tick)

        logger.info("Recording started (%s) → %s", action, path.name)

    def _stop_recording(self) -> None:
        """Stop capturing and either discard or process the result."""
        with self._lock:
            action = self._recording_action
            self._recording_action = None
        if action is None or self._recorder is None:
            return

        self._stop_pending = False
        self._stop_tick()
        if self._overlay is not None:
            self._overlay.set_alarm(False)

        elapsed = self._recorder.duration
        threshold = self._settings.audio.misclick_seconds

        if elapsed < threshold:
            # The misclick guard: treat it as if it never happened.
            if self._live is not None:
                self._live.abandon()
                self._live = None
            path = self._recorder.discard()
            logger.info(
                "Discarded a %.1fs recording (under the %.1fs misclick "
                "threshold)%s", elapsed, threshold,
                f": {path.name}" if path else "",
            )
            self._reset_ui()
            return

        try:
            recording = self._recorder.stop()
        except recorder_module.RecorderError as exc:
            logger.error("Could not finish the recording: %s", exc)
            self._report_error(str(exc))
            self._reset_ui()
            return

        self._last_recording = recording.path

        if recording.was_silent:
            logger.warning(
                "%s captured no sound at all; keeping the file but not "
                "uploading it.", recording.path.name,
            )
            self._report_error("The microphone captured nothing")
            self._reset_ui()
            return

        failure = self._recorder.write_failure
        if failure:
            self._report_error(f"Recording was not fully saved: {failure}")

        self._begin_job(recording.path, action)

    def _tick(self) -> bool:
        """Refresh the clock, the level meter and the dead-air alarm."""
        with self._lock:
            action = self._recording_action
        if action is None or self._recorder is None:
            self._tick_source = None
            return False

        elapsed = time.monotonic() - self._started_at
        limit = self._settings.audio.max_recording_minutes * 60.0
        if elapsed >= limit:
            logger.warning(
                "Reached the %.0f minute limit; stopping the recording.",
                self._settings.audio.max_recording_minutes,
            )
            self._stop_recording()
            return False

        silence = self._recorder.seconds_since_sound
        alarming = silence >= self._settings.audio.dead_mic_alarm_seconds
        if self._overlay is not None:
            self._overlay.set_alarm(alarming)
            if self._show_overlay() or alarming:
                self._overlay.show_recording(
                    elapsed, self._recorder.level, ask=action == ACTION_ASK
                )

        clock = _clock(elapsed)
        if clock != self._last_clock:
            self._last_clock = clock
            if self._tray is not None:
                self._tray.set_recording(clock, ask=action == ACTION_ASK)
            if self._settings_window is not None:
                self._settings_window.set_status(
                    f'<span foreground="{theme.hex_of(theme.RECORDING)}">'
                    f'{"Asking" if action == ACTION_ASK else "Recording"}'
                    f'  ·  {clock}</span>'
                )
        return True

    def _stop_tick(self) -> None:
        if self._tick_source is not None:
            GLib.source_remove(self._tick_source)
            self._tick_source = None

    # ── the pipeline ─────────────────────────────────────────────────────

    def _begin_job(self, path: Path, action: str) -> bool:
        """Reserve bookkeeping and start the worker.

        Returns:
            True when the worker started. A failed start rolls the reservation
            back, so the interface cannot get stuck out of idle and the
            recording stays eligible for a retry.
        """
        key = str(path)
        if key in self._in_flight:
            logger.info("%s is already being processed", path.name)
            return False

        self._in_flight.add(key)
        with self._lock:
            self._active_jobs += 1

        if self._tray is not None:
            self._tray.set_working(
                "Thinking" if action == ACTION_ASK else "Transcribing"
            )
        if self._overlay is not None and self._show_overlay():
            self._overlay.show_processing(
                "Thinking" if action == ACTION_ASK else "Transcribing"
            )

        job = _Job(path=path, action=action, started=time.monotonic())
        try:
            threading.Thread(
                target=self._run_job, args=(job,),
                name=f"ptt-{action}", daemon=True,
            ).start()
        except RuntimeError as exc:
            logger.error("Could not start the worker thread: %s", exc)
            self._in_flight.discard(key)
            with self._lock:
                self._active_jobs = max(0, self._active_jobs - 1)
            self._report_error("Could not start processing")
            self._reset_ui()
            return False
        return True

    def _run_job(self, job: _Job) -> None:
        """Worker thread: audio in, clipboard out."""
        prepared = None
        live_run, self._live = self._live, None
        try:
            if live_run is not None:
                result = self._finish_live(job, live_run)
                if result is not None:
                    return
            prepared = pipeline.prepare(job.path, self._settings)
            prepare_seconds = time.monotonic() - job.started
            result = transcriber.transcribe(prepared, self._settings)
            text = result.text

            stats = build_stats(
                prepared, result,
                prepare_seconds=prepare_seconds,
                total_seconds=time.monotonic() - job.started,
            )
            archive.archive_transcript(
                text, job.path, self._settings,
                is_retry=job.action == ACTION_RETRY, stats=stats,
            )
            logger.info("Stats: %s", format_stats_line(stats))

            if job.action == ACTION_ASK:
                self._finish_ask(job, text, stats)
                return

            copied = self._copy(text)
            elapsed = time.monotonic() - job.started
            GLib.idle_add(
                self._on_done, job, text, result.word_count, elapsed,
                None if copied else "Transcribed, but the clipboard refused it",
            )

        except transcriber.NoSpeechDetected:
            # Every provider answered and none heard words. That is not a
            # failure worth a paragraph — it means nobody spoke.
            logger.info("Nothing said in %s", job.path.name)
            GLib.idle_add(self._on_done, job, "", 0, 0.0, "Nothing said")
        except pipeline.SilentRecordingError:
            logger.info("Nothing said in %s (no speech detected locally)",
                        job.path.name)
            GLib.idle_add(self._on_done, job, "", 0, 0.0, "Nothing said")
        except Exception as exc:
            logger.error(
                "Processing %s failed: %s", job.path.name, exc, exc_info=True
            )
            GLib.idle_add(self._on_done, job, "", 0, 0.0, _short(str(exc)))
        finally:
            if prepared is not None:
                prepared.cleanup()
            GLib.idle_add(self._refresh_provider_mode)

    def _finish_live(self, job: _Job, live_run) -> bool | None:
        """Collect a live transcription and deliver it. Runs on the worker.

        Args:
            job: The finished recording.
            live_run: The ``LiveTranscriber`` that ran alongside it.

        Returns:
            True when the result was delivered, so the caller stops. None when
            the live pass could not produce one, so the caller falls back to the
            ordinary pipeline — slower, but it reads the whole file again and
            therefore cannot inherit a gap.
        """
        try:
            outcome = live_run.finish()
        except Exception as exc:
            logger.warning(
                "Live transcription unusable (%s); transcribing the full "
                "recording instead", exc,
            )
            return None

        if outcome.failed:
            # A failed chunk is a hole in the middle of the transcript, and the
            # text around it still reads perfectly — so there is nothing for the
            # user to notice. The finished file is right there; transcribing it
            # again costs seconds and cannot inherit the gap.
            logger.warning(
                "%d live chunk(s) failed; transcribing the full recording "
                "instead so nothing is missing: %s",
                len(outcome.failed), "; ".join(outcome.failed)[:160],
            )
            return None

        text = collapse_repetitions(outcome.text)
        if not text.strip():
            logger.info("Live transcription heard nothing in %s", job.path.name)
            return None

        elapsed = time.monotonic() - job.started
        logger.info(
            "Live: %d chunk(s), %d already done before the key was released, "
            "%d word(s) in %.1fs",
            outcome.segments, outcome.prefetched, len(text.split()), elapsed,
        )

        stats = {
            "recorded_seconds": round(wavio.duration_seconds(job.path) or 0.0, 2),
            "words": len(text.split()),
            "chunks": outcome.segments,
            "chunks_prefetched": outcome.prefetched,
            "chunks_failed": len(outcome.failed),
            "speed": round(self._settings.speed.speed, 4),
            "total_seconds": round(elapsed, 2),
            "live": True,
        }
        archive.archive_transcript(
            text, job.path, self._settings,
            is_retry=job.action == ACTION_RETRY, stats=stats,
        )

        if job.action == ACTION_ASK:
            self._finish_ask(job, text, stats)
            return True

        copied = self._copy(text)
        GLib.idle_add(
            self._on_done, job, text, len(text.split()), elapsed,
            None if copied else "Transcribed, but the clipboard refused it",
        )
        return True

    def _finish_ask(self, job: _Job, question: str,
                    stats: dict | None = None) -> None:
        """Hand a transcribed question to the answer window. Runs on the worker.

        The decision of whether this continues an open conversation belongs on
        the GTK thread, because that is where the window's turns live and the
        only place they can be read without racing a typed follow-up. So the
        worker hands over here and the request is started from there.
        """
        GLib.idle_add(self._start_spoken_ask, job, question, stats)

    def _start_spoken_ask(self, job: _Job, question: str,
                          stats: dict | None) -> bool:
        """Show the question, then send it. Runs on the GTK main thread."""
        window = self._answers if self._settings.ask.show_window else None
        follow_up = window is not None and window.is_warm()
        history = window.turns if (window is not None and follow_up) else []
        token = 0
        if window is not None:
            token = window.begin_pending(
                question, follow_up=follow_up, source=job.path.name
            )

        self._dispatch_ask(question, history, job=job, stats=stats, token=token)
        return False

    def _on_typed_follow_up(
        self, question: str, history: list[result_window.Turn], token: int
    ) -> None:
        """Send a follow-up typed into the answer window.

        The window has already shown the question as pending and disabled its
        input, so this only has to start the request. There is no recording
        behind it and no job slot to reserve — the conversation document is what
        records it.

        Args:
            question: The typed question.
            history: The turns before it.
            token: Identifies the turn the window is already showing as pending;
                handed straight back so the reply lands on that turn and no
                other.
        """
        self._dispatch_ask(question, history, job=None, stats=None, token=token)

    def _dispatch_ask(
        self,
        question: str,
        history: list[result_window.Turn],
        *,
        job: _Job | None,
        stats: dict | None,
        token: int,
    ) -> None:
        """Start one Gemini request on a worker thread.

        Args:
            question: The question to send. Non-empty.
            history: Earlier turns of the conversation, oldest first.
            job: The recording this came from, or None for a typed follow-up.
                Only a spoken question has a recording to archive against and a
                job slot to release.
            stats: Pipeline measurements for a spoken question.
            token: Identifies the window turn this reply belongs to. Requests
                are not serialised, so the reply must say which question it is
                answering rather than assume it is the most recent one.
        """
        turns = [
            ask.Turn(question=turn.question, answer=turn.answer)
            for turn in history
        ]
        try:
            threading.Thread(
                target=self._ask_worker,
                args=(question, turns, job, stats, token),
                name="ptt-ask", daemon=True,
            ).start()
        except RuntimeError as exc:
            logger.error("Could not start the Ask thread: %s", exc)
            self._on_answer(
                job, None, 0.0, "Could not start the request", token
            )

    def _ask_worker(
        self,
        question: str,
        history: list[ask.Turn],
        job: _Job | None,
        stats: dict | None,
        token: int,
    ) -> None:
        """Ask Gemini and deliver the answer. Runs on a worker thread.

        Every exit path posts exactly one ``_on_answer``, whatever went wrong.
        That is the invariant the rest of the flow depends on: it is what
        releases the job slot and what takes the window out of its pending
        state, so a worker that died quietly would leak a slot and leave the
        window waiting for an answer that is never coming.
        """
        started = job.started if job is not None else time.monotonic()
        answer: ask.Answer | None = None
        error: str | None = None
        try:
            answer = ask.ask(question, self._settings.ask, history=history)
            if job is not None:
                answer_stats = dict(stats or {})
                answer_stats["answer"] = {
                    "model": answer.model,
                    "seconds": round(answer.elapsed_seconds, 2),
                    "input_tokens": answer.input_tokens,
                    "output_tokens": answer.output_tokens,
                    "words": answer.word_count,
                    "truncated": answer.truncated,
                    "history_turns": len(history),
                }
                archive.archive_transcript(
                    answer.text, job.path, self._settings, kind="answer",
                    extra={"question": question}, stats=answer_stats,
                )
            if not self._copy(answer.text):
                error = "Answered, but the clipboard refused it"
        except ask.AskError as exc:
            logger.error("Ask failed: %s", exc)
            error = _short(str(exc))
        except Exception as exc:
            logger.error("Ask failed unexpectedly: %s", exc, exc_info=True)
            error = _short(str(exc))

        GLib.idle_add(
            self._on_answer, job, answer, time.monotonic() - started, error,
            token,
        )

    def _on_done(self, job: _Job, text: str, words: int,
                 elapsed: float, error: str | None) -> bool:
        """Finish a dictation job. Runs on the GTK main thread."""
        self._release(job)
        idle = self._is_idle()

        if error and not text:
            if idle and self._tray is not None:
                self._tray.set_error(error[:60])
            if idle and self._overlay is not None and self._show_overlay():
                self._overlay.show_error(error)
            self._set_status(error, theme.RECORDING)
            self._notify_failure(error)
            return False

        if idle and self._tray is not None:
            self._tray.set_success(words)
        if idle and self._overlay is not None and self._show_overlay():
            self._overlay.flash_success(
                int(self._settings.interface.success_flash_seconds * 1000)
            )
        self._set_status(
            f"Ready  ·  {words} words in {elapsed:.1f}s"
            + (f"  ·  {error}" if error else ""),
            theme.SUCCESS if not error else theme.WORKING,
        )
        logger.info("Done: %d words in %.1fs", words, elapsed)
        return False

    def _on_answer(self, job: _Job | None, answer: ask.Answer | None,
                   elapsed: float, error: str | None, token: int) -> bool:
        """Finish an Ask request. Runs on the GTK main thread.

        Args:
            job: The recording the question came from, or None for a follow-up
                typed into the window — which reserved no job slot and has no
                recording to report against.
            answer: The reply, or None when the request failed.
            elapsed: Wall-clock seconds for the whole request.
            error: The failure reason when ``answer`` is None, otherwise a
                warning to show alongside a successful answer.
            token: Identifies the window turn this reply belongs to.

        Returns:
            False, so ``GLib.idle_add`` runs this once.
        """
        if job is not None:
            self._release(job)
        idle = self._is_idle()
        window = self._answers if self._settings.ask.show_window else None

        if answer is None:
            message = error or "Ask failed"
            if window is not None:
                window.fail_pending(token, message)
            if idle and self._tray is not None:
                self._tray.set_error(message[:60])
            if idle and self._overlay is not None and self._show_overlay():
                self._overlay.show_error(message)
            self._set_status(message, theme.RECORDING)
            self._notify_failure(message)
            return False

        if idle and self._tray is not None:
            self._tray.set_success(answer.word_count)
        # Only for a spoken question: the overlay reports on recordings, and
        # flashing it for something typed would signal an event that never
        # happened.
        if (job is not None and idle and self._overlay is not None
                and self._show_overlay()):
            self._overlay.flash_success(
                int(self._settings.interface.success_flash_seconds * 1000)
            )

        if window is not None:
            window.resolve_pending(
                token, answer.text,
                footnote=(
                    f"{answer.model}  ·  {elapsed:.1f}s  ·  "
                    f"{answer.input_tokens} in / {answer.output_tokens} out"
                ),
            )
        self._set_status(
            f"Answered  ·  {answer.word_count} words in {elapsed:.1f}s"
            + (f"  ·  {error}" if error else ""),
            theme.SUCCESS,
        )
        return False

    def _persist_conversation(
        self, conversation_id: str, turns: list[result_window.Turn],
        started: datetime,
    ) -> None:
        """Write a multi-turn conversation to its own archive document.

        Called from the answer window once an exchange has a second turn, and
        again after every turn after that, so the document on disk is always the
        whole conversation. The write is handed to a thread because it fsyncs,
        and the GTK thread is drawing the answer the user is reading.
        """
        pairs = [(turn.question, turn.answer) for turn in turns]
        sources = [turn.source for turn in turns if turn.source]

        def write() -> None:
            archive.archive_conversation(
                conversation_id, pairs, self._settings,
                started=started, model=self._settings.ask.model,
                sources=sources,
            )

        try:
            threading.Thread(
                target=write, name="ptt-conversation", daemon=True
            ).start()
        except RuntimeError as exc:
            # Fall back to writing inline rather than losing the record.
            logger.warning(
                "Could not start the conversation-archive thread (%s); "
                "writing inline", exc,
            )
            write()

    def _release(self, job: _Job) -> None:
        """Drop a job's reservation."""
        self._in_flight.discard(str(job.path))
        with self._lock:
            self._active_jobs = max(0, self._active_jobs - 1)

    def _is_idle(self) -> bool:
        with self._lock:
            return self._recording_action is None and self._active_jobs == 0

    # ── re-transcribe ────────────────────────────────────────────────────

    def retranscribe_last(self) -> bool:
        """Run the most recent recording through the pipeline again.

        Returns:
            True when a job started. False when a recording is in progress,
            none exists, or that recording is already being processed.
        """
        with self._lock:
            busy = self._recording_action is not None
        if busy:
            self._set_status(
                "Stop the recording first, then re-transcribe", theme.WORKING
            )
            return False

        path = self._resolve_last()
        if path is None:
            self._set_status("No recording to re-transcribe", theme.RECORDING)
            return False
        if str(path) in self._in_flight:
            self._set_status("That recording is already running", theme.WORKING)
            return False

        self._set_status(f"Re-transcribing {path.name}", theme.WORKING)
        return self._begin_job(path, ACTION_RETRY)

    def copy_last_transcript(self) -> bool:
        """Put the most recent transcript back on the clipboard.

        Re-transcribing to recover a result costs a request, several seconds and
        a slightly different transcript every time. The text is already in the
        archive, so copying it back is the honest way to undo "I copied
        something else by accident".

        Returns:
            True when text reached the clipboard. False when there is nothing
            archived or the clipboard refused it; either way the status line
            says which.
        """
        entry = archive.last_transcript(self._settings)
        if entry is None:
            self._set_status(
                "Nothing archived yet — nothing to copy", theme.WORKING
            )
            return False

        text = str(entry.get("text", ""))
        if not self._copy(text):
            self._set_status("The clipboard refused it", theme.RECORDING)
            return False

        words = int(entry.get("word_count") or len(text.split()))
        when = _when_short(entry.get("timestamp"))
        self._set_status(f"Copied {words} words from {when}", theme.SUCCESS)
        logger.info("Copied the last transcript again (%d words)", words)
        if self._overlay is not None and self._show_overlay():
            self._overlay.flash_success(
                int(self._settings.interface.success_flash_seconds * 1000)
            )
        return True

    def _resolve_last(self) -> Path | None:
        """The recording to retry: this session's, else the newest on disk."""
        if self._last_recording is not None and self._last_recording.is_file():
            return self._last_recording
        directory = self._settings.storage.recordings_dir
        if not directory.is_dir():
            return None
        try:
            candidates = sorted(
                directory.glob("recording_*.wav"),
                key=lambda p: p.stat().st_mtime, reverse=True,
            )
        except OSError as exc:
            logger.warning("Could not scan %s: %s", directory, exc)
            return None
        return candidates[0] if candidates else None

    # ── interface plumbing ───────────────────────────────────────────────

    def _copy(self, text: str) -> bool:
        """Put text on the clipboard, turning a missing tool into False."""
        try:
            return clipboard.copy(text)
        except clipboard.ClipboardError as exc:
            logger.error("%s", exc)
            return False

    def _show_overlay(self) -> bool:
        return self._overlay is not None and self._settings.interface.show_overlay

    def _reset_ui(self) -> None:
        """Return the indicator and status line to idle."""
        if self._tray is not None:
            self._tray.set_idle()
        if self._overlay is not None:
            self._overlay.hide()
        self._set_status("Ready", theme.SUCCESS)

    def _set_status(self, text: str, colour: tuple[float, float, float]) -> None:
        if self._settings_window is not None:
            self._settings_window.set_status(
                f'<span foreground="{theme.hex_of(colour)}">'
                f'{GLib.markup_escape_text(text)}</span>'
            )

    def _report_error(self, message: str) -> None:
        """Surface a failure everywhere the user might be looking."""
        logger.error("%s", message)
        self._set_status(message, theme.RECORDING)
        if self._tray is not None:
            self._tray.set_error(message[:60])
        if self._overlay is not None and self._show_overlay():
            self._overlay.show_error(message)
        self._notify_failure(message)

    def _notify_failure(self, message: str) -> None:
        """Post a desktop notification, if the user asked for them."""
        if not self._settings.interface.notify_on_error:
            return
        try:
            subprocess.Popen(
                ["notify-send", "--app-name", paths.APP_NAME,
                 "--icon", "audio-input-microphone", paths.APP_NAME, message],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            logger.debug("Could not post a notification: %s", exc)

    def _refresh_provider_mode(self) -> bool:
        """Show which speech provider is primary in the tray."""
        if self._tray is not None:
            current = router.state()
            self._tray.set_provider_mode(
                fallback=current.in_fallback, detail=router.describe()
            )
        return False

    def _on_provider_timer(self) -> bool:
        """Periodic check so an expired fallback window updates the icon."""
        self._refresh_provider_mode()
        return True

    def _show_settings(self) -> None:
        if self._settings_window is not None:
            self._settings_window.toggle()

    def _show_history(self) -> None:
        if self._history is not None:
            self._history.show(self._settings)

    def _on_overlay_toggle(self, enabled: bool) -> None:
        """Persist the overlay preference from the tray checkbox."""
        try:
            updated = settings_module.update(
                interface=replace(
                    self._settings.interface, show_overlay=enabled
                )
            )
        except OSError as exc:
            logger.error("Could not save the overlay preference: %s", exc)
            return
        self._settings = updated
        if not enabled and self._overlay is not None:
            self._overlay.hide()

    def _on_settings_changed(self, updated: Settings) -> None:
        """Adopt settings edited in the settings window."""
        previous = self._settings
        self._settings = updated

        if self._recorder is not None:
            self._recorder.update_settings(updated)
        if self._overlay is not None:
            self._overlay.set_position(updated.interface.overlay_position)
            self._overlay.set_scale(updated.interface.overlay_scale)
        if self._tray is not None:
            self._tray.set_overlay_enabled(updated.interface.show_overlay)
        if updated.transcription.region != previous.transcription.region:
            transcriber.reset_client()

        if (updated.hotkeys != previous.hotkeys
                or updated.ask.enabled != previous.ask.enabled):
            self._restart_hotkeys()

    def _restart_hotkeys(self) -> None:
        """Re-register shortcuts after they were edited."""
        if self._hotkeys is not None:
            self._hotkeys.stop()
            self._hotkeys = None
        try:
            self._start_hotkeys()
        except RuntimeError as exc:
            logger.error("Could not re-register the shortcuts: %s", exc)
            self._set_status(f"Shortcut problem: {exc}", theme.RECORDING)

    # ── shutdown ─────────────────────────────────────────────────────────

    def shutdown(self) -> None:
        """Stop everything and quit the main loop."""
        logger.info("Shutting down")
        self._teardown()
        Gtk.main_quit()

    def restart(self) -> None:
        """Replace this process with a fresh one."""
        logger.info("Restarting")
        self._teardown()
        Gtk.main_quit()
        try:
            os.execv(sys.executable, [sys.executable, "-m", "pushtotalk"])
        except OSError as exc:
            logger.critical("Could not restart: %s", exc)
            raise SystemExit(1) from exc

    def _teardown(self) -> None:
        """Release every resource, saving an in-flight recording first."""
        self._stop_tick()

        if self._hotkeys is not None:
            self._hotkeys.stop()
            self._hotkeys = None

        with self._lock:
            recording = self._recording_action is not None
            self._recording_action = None
        if recording and self._recorder is not None:
            try:
                finished = self._recorder.stop()
                logger.info(
                    "Saved the recording that was running: %s (%.1fs)",
                    finished.path.name, finished.duration_seconds,
                )
            except recorder_module.RecorderError as exc:
                logger.error("Could not save the running recording: %s", exc)

        for component in (
            self._overlay, self._settings_window, self._answers,
            self._history, self._tray,
        ):
            if component is None:
                continue
            try:
                component.destroy()
            except Exception as exc:
                logger.warning(
                    "Error tearing down %s: %s", type(component).__name__, exc
                )
