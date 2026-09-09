"""
Every setting, in one window, organised by what you are trying to change.

Changes apply the moment you make them and are written to disk debounced —
there is no OK button to forget and no way to lose an edit by closing the
window. Anything that cannot be undone (deleting recordings) is the exception
and asks first, with the exact count and size in the question.

The layout is six pages rather than one long column, because the settings fall
into genuinely separate concerns and a flat list of thirty controls is a list
nobody reads. Each control carries a one-line explanation of what it changes,
so the page is self-documenting and the README does not have to be the manual.

Design contract:
- {P} GTK is initialised; the caller is on the GTK main thread.
- {Q} Every visible control reflects the persisted settings, and every edit is
  validated, clamped, persisted, and pushed to the running app through
  ``on_changed``. A failed save is reported in the window rather than lost.
"""

from __future__ import annotations

import logging
import subprocess
import threading
from dataclasses import replace
from collections.abc import Callable
from typing import Any

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")

from gi.repository import Gdk, GLib, Gtk, Pango

from . import (
    ask, credentials, paths, recorder, router, storage, theme,
)
from . import settings as settings_module
from .hotkey import HotkeyError, detect_layout, find_keyboards, parse
from .settings import ASK_MODELS, OVERLAY_POSITIONS, Settings

logger = logging.getLogger(__name__)

# Delay before an edit is written to disk, so dragging a slider does not
# produce one file write per pixel.
_SAVE_DEBOUNCE_MS = 400

_REGIONS = ("eu", "us", "global", "asia-southeast1")

# The two columns of every settings row, in pixels.
#
# Without a floor on the text column, a control claims its full natural width
# first and the description is squeezed into whatever is left — which for a
# wrapping label is the width of its longest single word. A combo listing ALSA
# device names has a natural width of several hundred pixels, so the explanation
# beside it collapsed to one word per line. The control column is therefore
# fixed and the text column has a minimum it cannot be pushed below.
_TEXT_COLUMN_MIN = 400
_CONTROL_COLUMN = 190


class SettingsWindow:
    """The full settings panel."""

    def __init__(
        self,
        *,
        on_changed: Callable[[Settings], None],
        on_retranscribe: Callable[[], None],
    ) -> None:
        """
        Args:
            on_changed: Receives the new settings after every successful save.
            on_retranscribe: Re-runs the last recording through the pipeline.
        """
        self._on_changed = on_changed
        self._on_retranscribe = on_retranscribe

        self._window: Gtk.Window | None = None
        self._status: Gtk.Label | None = None
        self._save_timer: int | None = None
        # Section name -> field updates waiting for the debounce to expire.
        self._pending_edits: dict[str, dict[str, Any]] = {}
        # Free-text combos with a keystroke debounce in flight, keyed by widget.
        self._choice_timers: dict[Gtk.Widget, int] = {}
        # True only while the pages are being constructed. Setting a widget's
        # initial value emits the same signal a user edit does, so without this
        # every control would "change" once during _build and save its own
        # default straight back to disk.
        self._loading = False

        # Controls that need refreshing when the window is reopened.
        self._usage_label: Gtk.Label | None = None
        self._cleanup_label: Gtk.Label | None = None
        self._provider_label: Gtk.Label | None = None
        self._hotkey_status: dict[str, Gtk.Label] = {}
        self._cost_label: Gtk.Label | None = None

    # ── window ───────────────────────────────────────────────────────────

    def toggle(self) -> None:
        """Show the window, or hide it if it is already up."""
        if self._window is not None and self._window.get_visible():
            self._window.hide()
        else:
            self.show()

    def show(self) -> None:
        """Build (once) and present the window."""
        if self._window is None:
            self._loading = True
            try:
                self._build()
            finally:
                self._loading = False
        self._refresh_dynamic()
        if self._window is not None:
            self._window.show_all()
            self._window.present()

    def destroy(self) -> None:
        """Flush any pending save and destroy the window.

        The flush has to happen *before* the timer is dropped, or quitting
        within 400 ms of an edit throws that edit away — which is exactly what
        happens when the app is restarted to apply one.
        """
        if self._save_timer is not None:
            GLib.source_remove(self._save_timer)
            self._save_timer = None
        self._commit_pending()
        if self._window is not None:
            self._window.destroy()
            self._window = None

    def set_status(self, markup: str) -> None:
        """Update the status line. Safe from any thread."""
        GLib.idle_add(self._set_status, markup)

    def _set_status(self, markup: str) -> bool:
        if self._status is not None:
            self._status.set_markup(markup)
        return False

    def _build(self) -> None:
        window = Gtk.Window(title=f"{paths.APP_NAME} Settings")
        window.set_name(theme.SETTINGS_WINDOW)
        window.set_default_size(
            _TEXT_COLUMN_MIN + _CONTROL_COLUMN + 110, 760
        )
        window.set_position(Gtk.WindowPosition.CENTER)
        window.connect("delete-event", self._on_delete)
        window.connect("key-press-event", self._on_key)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)

        header = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
        header.set_margin_top(20)
        header.set_margin_start(26)
        header.set_margin_end(26)
        header.set_margin_bottom(14)
        header.pack_start(theme.label(paths.APP_NAME, "title"), False, False, 0)
        self._status = theme.label("Ready", "subtitle", markup=True)
        header.pack_start(self._status, False, False, 0)
        outer.pack_start(header, False, False, 0)

        notebook = Gtk.Notebook()
        notebook.set_scrollable(True)
        for title, builder in (
            ("Audio", self._page_audio),
            ("Hotkeys", self._page_hotkeys),
            ("Transcription", self._page_transcription),
            ("Ask", self._page_ask),
            ("Storage", self._page_storage),
            ("About", self._page_about),
        ):
            notebook.append_page(self._scrolled(builder()), Gtk.Label(label=title))
        outer.pack_start(notebook, True, True, 0)

        window.add(outer)
        self._window = window

    @staticmethod
    def _scrolled(content: Gtk.Widget) -> Gtk.ScrolledWindow:
        """Wrap a page so a small screen can still reach every control."""
        scroller = Gtk.ScrolledWindow()
        scroller.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroller.add(content)
        return scroller

    # ── layout helpers ───────────────────────────────────────────────────

    @staticmethod
    def _page() -> Gtk.Box:
        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        page.set_margin_top(22)
        page.set_margin_bottom(26)
        page.set_margin_start(26)
        page.set_margin_end(26)
        return page

    @staticmethod
    def _section(page: Gtk.Box, title: str) -> None:
        label = theme.label(title, "section")
        label.set_margin_top(10)
        label.set_margin_bottom(2)
        page.pack_start(label, False, False, 0)

    @staticmethod
    def _row(page: Gtk.Box, title: str, hint: str,
             control: Gtk.Widget | None = None) -> Gtk.Box:
        """A labelled row: title and explanation left, control right."""
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=20)

        text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=3)
        text.set_hexpand(True)
        text.set_size_request(_TEXT_COLUMN_MIN, -1)
        text.pack_start(theme.label(title), False, False, 0)
        if hint:
            text.pack_start(theme.label(hint, "hint"), False, False, 0)
        row.pack_start(text, True, True, 0)

        if control is not None:
            # The control sits in a fixed-width slot rather than being resized
            # to it: forcing the width onto the widget itself stretched a switch
            # into a 190px pill. The slot pins the column, the control keeps its
            # natural size, and everything lines up on the right edge.
            slot = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
            slot.set_size_request(_CONTROL_COLUMN, -1)
            slot.set_hexpand(False)
            slot.set_valign(Gtk.Align.CENTER)
            control.set_valign(Gtk.Align.CENTER)
            control.set_halign(Gtk.Align.END)
            control.set_hexpand(False)
            slot.pack_end(control, False, False, 0)
            row.pack_end(slot, False, False, 0)

        row.set_margin_top(4)
        row.set_margin_bottom(4)
        page.pack_start(row, False, False, 0)
        return row

    def _switch(self, value: bool, handler: Callable[[bool], None]) -> Gtk.Switch:
        widget = Gtk.Switch()
        widget.set_active(value)

        def on_toggle(switch: Gtk.Switch, _state: bool) -> bool:
            if not self._loading:
                handler(switch.get_active())
            return False

        widget.connect("state-set", on_toggle)
        return widget

    def _spin(self, value: float, low: float, high: float, step: float,
              digits: int, handler: Callable[[float], None]) -> Gtk.SpinButton:
        adjustment = Gtk.Adjustment(
            value=value, lower=low, upper=high,
            step_increment=step, page_increment=step * 5,
        )
        widget = Gtk.SpinButton(adjustment=adjustment, digits=digits)
        widget.set_numeric(True)
        widget.set_width_chars(4)
        widget.set_max_width_chars(6)
        widget.connect(
            "value-changed",
            lambda w: None if self._loading else handler(w.get_value()),
        )
        return widget

    def _combo(self, options: list[str], active: str,
               handler: Callable[[str], None], *,
               editable: bool = False) -> Gtk.ComboBoxText:
        widget = (
            Gtk.ComboBoxText.new_with_entry() if editable else Gtk.ComboBoxText()
        )
        for option in options:
            widget.append_text(option)
        if active in options:
            widget.set_active(options.index(active))
        elif editable:
            entry = widget.get_child()
            if isinstance(entry, Gtk.Entry):
                entry.set_text(active)

        def on_changed(combo: Gtk.ComboBoxText) -> None:
            if self._loading:
                return
            text = combo.get_active_text()
            if not text:
                return
            if editable:
                # Typing into the entry emits `changed` per character, so
                # saving here would persist every partial value on the way to
                # the real one. Picking from the list still lands immediately,
                # because that fires once with a complete value.
                self._debounce_choice(combo, handler, text.strip())
            else:
                handler(text.strip())

        widget.connect("changed", on_changed)

        # Device names run to 80 characters. Without ellipsising, the combo's
        # natural width is that whole string and it crowds out everything else.
        for cell in widget.get_cells():
            cell.set_property("ellipsize", Pango.EllipsizeMode.END)
            cell.set_property("width-chars", 18)
        return widget

    @staticmethod
    def _button(label: str, handler: Callable[[], None],
                *classes: str) -> Gtk.Button:
        button = Gtk.Button(label=label)
        button.connect("clicked", lambda _b: handler())
        return theme.style(button, *classes)

    # ── persistence ──────────────────────────────────────────────────────

    def _apply(self, **sections) -> None:
        """Persist section changes and push them to the running app.

        Writes are debounced so dragging a slider does not hammer the disk, but
        the in-memory settings update immediately so the app reacts at once.
        """
        try:
            updated = settings_module.update(**sections)
        except (TypeError, OSError) as exc:
            logger.error("Could not save settings: %s", exc)
            self._set_status(
                f'<span foreground="{theme.hex_of(theme.RECORDING)}">'
                f'Could not save settings: {GLib.markup_escape_text(str(exc))}'
                f'</span>'
            )
            return
        try:
            self._on_changed(updated)
        except Exception as exc:
            logger.error("Applying settings failed: %s", exc, exc_info=True)

    def _edit(self, section: str, **fields) -> None:
        """Replace fields of one settings section and persist."""
        current = settings_module.get()
        section_value = getattr(current, section)
        self._apply(**{section: replace(section_value, **fields)})

    def _edit_debounced(self, section: str, **fields) -> None:
        """As ``_edit``, but coalesce rapid changes from sliders and entries.

        Pending edits accumulate rather than replace each other. One timer is
        shared by every debounced control, so restarting it used to *discard*
        whatever the previous control had queued — change two adjacent rows
        inside the debounce window and the first change was silently lost, with
        the widget still showing the value that never got saved.
        """
        self._pending_edits.setdefault(section, {}).update(fields)
        if self._save_timer is not None:
            GLib.source_remove(self._save_timer)
        self._save_timer = GLib.timeout_add(_SAVE_DEBOUNCE_MS, self._commit_pending)

    def _commit_pending(self) -> bool:
        """Apply every queued edit in one save. Returns False (one-shot timer)."""
        self._save_timer = None
        pending, self._pending_edits = self._pending_edits, {}
        if not pending:
            return False
        current = settings_module.get()
        sections = {
            name: replace(getattr(current, name), **fields)
            for name, fields in pending.items()
        }
        self._apply(**sections)
        return False

    def _debounce_choice(
        self, widget: Gtk.Widget, handler: Callable[[str], None], value: str
    ) -> None:
        """Delay a free-text combo change until the typing stops.

        Keyed on the widget, not the handler: a handler may be a bound method
        or a fresh lambda, so its identity is not stable between signals, and
        keying on that would coalesce nothing.
        """
        timer = self._choice_timers.pop(widget, None)
        if timer is not None:
            GLib.source_remove(timer)

        def commit() -> bool:
            self._choice_timers.pop(widget, None)
            handler(value)
            return False

        self._choice_timers[widget] = GLib.timeout_add(_SAVE_DEBOUNCE_MS, commit)

    # ── pages ────────────────────────────────────────────────────────────

    def _page_audio(self) -> Gtk.Box:
        page = self._page()
        current = settings_module.get()

        self._section(page, "INPUT")

        # (stored value, shown label). Labels are shortened so one long device
        # name cannot set the width of the whole page.
        devices = [("", "System default"), *recorder.describe_input_devices()]
        labels = [label for _value, label in devices]
        by_label = {label: value for value, label in devices}
        chosen = next(
            (label for value, label in devices
             if value == current.audio.input_device),
            "System default",
        )
        self._row(
            page, "Microphone",
            "Which input to record from. The system default follows whatever "
            "you pick in the desktop's sound settings.",
            self._combo(
                labels, chosen,
                lambda label: self._edit(
                    "audio", input_device=by_label.get(label, "")
                ),
            ),
        )

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "GUARDS")

        self._row(
            page, "Discard recordings shorter than",
            "A recording stopped before this is treated as a misclick and "
            "deleted outright, as if it never happened. Set to 0 to keep every "
            "recording.",
            self._spin(
                current.audio.misclick_seconds, 0, 60, 0.5, 1,
                lambda v: self._edit_debounced("audio", misclick_seconds=v),
            ),
        )
        self._row(
            page, "Warn about a silent microphone after",
            "Seconds of complete silence before the overlay starts flashing. "
            "Recording continues either way.",
            self._spin(
                current.audio.dead_mic_alarm_seconds, 1, 60, 1, 0,
                lambda v: self._edit_debounced(
                    "audio", dead_mic_alarm_seconds=v
                ),
            ),
        )
        self._row(
            page, "Stop recording after",
            "A hard ceiling in minutes, so a hotkey pressed by accident cannot "
            "fill the disk.",
            self._spin(
                current.audio.max_recording_minutes, 1, 600, 5, 0,
                lambda v: self._edit_debounced(
                    "audio", max_recording_minutes=v
                ),
            ),
        )

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "SILENCE")

        self._row(
            page, "Trim silence before uploading",
            "Cuts long gaps so there is less audio to send and pay for. It "
            "only cuts when speech clearly stands above the background — in a "
            "noisy room it leaves the recording alone.",
            self._switch(
                current.silence.enabled,
                lambda on: self._edit("silence", enabled=on),
            ),
        )
        self._row(
            page, "Shortest gap worth cutting",
            "Pauses shorter than this are the rhythm of speech and are always "
            "kept.",
            self._spin(
                current.silence.min_silence_seconds, 0.2, 10, 0.1, 1,
                lambda v: self._edit_debounced(
                    "silence", min_silence_seconds=v
                ),
            ),
        )
        self._row(
            page, "Keep either side of a cut",
            "Padding in seconds around every kept region, so no word loses its "
            "first or last syllable.",
            self._spin(
                current.silence.keep_padding_seconds, 0.0, 2.0, 0.05, 2,
                lambda v: self._edit_debounced(
                    "silence", keep_padding_seconds=v
                ),
            ),
        )
        self._row(
            page, "Discard recordings with no speech",
            "If nothing was said, skip the upload instead of paying to "
            "transcribe silence.",
            self._switch(
                current.silence.discard_when_silent,
                lambda on: self._edit("silence", discard_when_silent=on),
            ),
        )

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "OVERLAY")

        self._row(
            page, "Position",
            "Where the status pill appears on the primary monitor.",
            self._combo(
                list(OVERLAY_POSITIONS), current.interface.overlay_position,
                lambda name: self._edit("interface", overlay_position=name),
            ),
        )
        self._row(
            page, "Size",
            "Scale factor for the overlay.",
            self._spin(
                current.interface.overlay_scale, 0.6, 2.5, 0.1, 1,
                lambda v: self._edit_debounced("interface", overlay_scale=v),
            ),
        )
        self._row(
            page, "Confirmation pulse",
            "How many seconds the green pill pulses after the text lands on "
            "the clipboard.",
            self._spin(
                current.interface.success_flash_seconds, 0.5, 10.0, 0.5, 1,
                lambda v: self._edit_debounced(
                    "interface", success_flash_seconds=v
                ),
            ),
        )
        self._row(
            page, "Notify when something fails",
            "Post a desktop notification if a transcription could not be "
            "completed.",
            self._switch(
                current.interface.notify_on_error,
                lambda on: self._edit("interface", notify_on_error=on),
            ),
        )
        return page

    def _page_hotkeys(self) -> Gtk.Box:
        page = self._page()
        current = settings_module.get()

        self._section(page, "SHORTCUTS")
        page.pack_start(
            theme.label(
                "Written as parts joined by +, for example <ctrl>+<shift>+a. "
                "Use 'auto' for dictation to accept Ctrl+Shift+< and "
                "Ctrl+Shift+Z, so a German and a US keyboard both work.",
                "hint",
            ),
            False, False, 0,
        )

        for key, title, hint in (
            ("transcribe", "Dictate",
             "Press once to start, once more to stop and transcribe."),
            ("ask", "Separate Ask key (optional)",
             "Leave empty to use a double press of the dictate key instead — "
             "one shortcut is easier to live with than two, and a letter key "
             "does not sit in the same place on every layout."),
        ):
            box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            entry = Gtk.Entry()
            entry.set_text(getattr(current.hotkeys, key))
            entry.set_width_chars(24)
            self._row(box, title, hint, entry)

            status = theme.label("", "hint")
            box.pack_start(status, False, False, 0)
            self._hotkey_status[key] = status

            entry.connect("changed", self._on_hotkey_changed, key, status)
            self._validate_hotkey(entry.get_text(), key, status, persist=False)
            page.pack_start(box, False, False, 0)

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "ASK BY DOUBLE PRESS")
        page.pack_start(
            theme.label(
                "Press the dictate key twice quickly and the recording becomes "
                "a question instead. The recording is not interrupted, so "
                "nothing you said is lost. This cannot be confused with "
                "cancelling an accidental start: a double tap lands inside the "
                "window below, while noticing a mistake takes far longer.",
                "hint",
            ),
            False, False, 0,
        )
        self._row(
            page, "Double-press window",
            "Milliseconds after a recording starts in which a second press "
            "means Ask. Set to 0 to switch this off.",
            self._spin(
                current.hotkeys.ask_double_press_ms, 0, 2000, 50, 0,
                lambda v: self._edit_debounced(
                    "hotkeys", ask_double_press_ms=int(v)
                ),
            ),
        )

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "KEYBOARD")

        keyboards = find_keyboards()
        names = [device.name for device in keyboards]
        for device in keyboards:
            device.close()

        page.pack_start(
            theme.label(f"Detected layout: {detect_layout()}", "hint"),
            False, False, 0,
        )
        page.pack_start(
            theme.label(
                "Readable keyboards: " + (", ".join(names) if names else "none")
                if names else
                "No readable keyboard. Add yourself to the 'input' group with "
                "'sudo usermod -aG input $USER', then log out and back in.",
                "hint",
            ),
            False, False, 0,
        )
        page.pack_start(
            theme.label(
                "Keys are read directly from the kernel, which is the only way "
                "a global shortcut can work while another window has focus "
                "under Wayland.",
                "hint",
            ),
            False, False, 0,
        )
        return page

    def _on_hotkey_changed(self, entry: Gtk.Entry, key: str,
                           status: Gtk.Label) -> None:
        if self._loading:
            return
        self._validate_hotkey(entry.get_text(), key, status, persist=True)

    def _validate_hotkey(self, text: str, key: str, status: Gtk.Label,
                         *, persist: bool) -> None:
        """Show whether a hotkey string parses, and save it when it does.

        An empty Ask field is not a mistake — it is the shipped default, and it
        means "no separate shortcut, use a double press". It has to persist like
        any other value, or a user who once set an Ask key could never get back
        to double-press mode without hand-editing settings.json.
        """
        stripped = text.strip()
        if not stripped and key == "ask":
            status.set_markup(
                f'<span foreground="{theme.hex_of(theme.TEXT_FAINT)}">'
                f'No separate shortcut — double press the dictation key'
                f'</span>'
            )
            if persist:
                self._edit_debounced("hotkeys", **{key: ""})
            return
        try:
            binding = parse(text, key)
        except HotkeyError as exc:
            status.set_markup(
                f'<span foreground="{theme.hex_of(theme.RECORDING)}">'
                f'{GLib.markup_escape_text(str(exc))}</span>'
            )
            return
        # Applied immediately: App._on_settings_changed restarts the hotkey
        # listener whenever this section changes.
        status.set_markup(
            f'<span foreground="{theme.hex_of(theme.SUCCESS)}">'
            f'{GLib.markup_escape_text(binding.display)}'
            f'</span>  <span foreground="{theme.hex_of(theme.TEXT_FAINT)}">'
            f'· active now</span>'
        )
        if persist:
            self._edit_debounced("hotkeys", **{key: stripped})

    def _page_transcription(self) -> Gtk.Box:
        page = self._page()
        current = settings_module.get()

        self._section(page, "SPEED")
        self._row(
            page, "Play back at",
            "Audio is compressed before it is sent, which cuts both cost and "
            "waiting time, and the pitch is preserved. Measured on real "
            "recordings, 1.5x costs no accuracy at all; past 1.75x the error "
            "rate climbs sharply, which is why 2.0x is the ceiling.",
            self._spin(
                current.speed.speed, 1.0, settings_module.MAX_SPEED, 0.05, 2,
                lambda v: self._on_speed(v),
            ),
        )
        self._cost_label = theme.label("", "hint")
        self._update_cost(current.speed.speed)
        page.pack_start(self._cost_label, False, False, 0)

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "PROVIDERS")

        self._row(
            page, "Region",
            "Google Cloud region for Speech-to-Text.",
            self._combo(
                list(_REGIONS), current.transcription.region,
                lambda v: self._edit("transcription", region=v),
                editable=True,
            ),
        )
        languages = Gtk.Entry()
        languages.set_text(", ".join(current.transcription.language_codes))
        languages.set_width_chars(18)
        languages.connect(
            "changed",
            lambda e: None if self._loading else self._edit_debounced(
                "transcription",
                language_codes=[
                    part.strip() for part in e.get_text().split(",")
                    if part.strip()
                ] or ["auto"],
            ),
        )
        self._row(
            page, "Languages",
            "Comma-separated codes, or 'auto' to let the model decide.",
            languages,
        )
        self._row(
            page, "Use Deepgram when Google fails",
            "A second provider so an outage or a quota wall costs a second "
            "rather than the recording. Needs DEEPGRAM_API_KEY.",
            self._switch(
                current.transcription.deepgram_enabled,
                lambda on: self._edit("transcription", deepgram_enabled=on),
            ),
        )
        self._row(
            page, "Ask both at once",
            "Sends every chunk to both providers and keeps whichever answers "
            "first. Fastest possible, at the cost of a second request.",
            self._switch(
                current.transcription.race_providers,
                lambda on: self._edit("transcription", race_providers=on),
            ),
        )
        self._row(
            page, "Parallel uploads",
            "How many chunks are transcribed at the same time.",
            self._spin(
                current.transcription.max_concurrent_chunks, 1, 16, 1, 0,
                lambda v: self._edit_debounced(
                    "transcription", max_concurrent_chunks=int(v)
                ),
            ),
        )
        return page

    def _on_speed(self, value: float) -> None:
        self._update_cost(value)
        self._edit_debounced("speed", speed=value)

    # Above this the measured word error rate stops being negligible.
    _SPEED_CAUTION = 1.75

    def _update_cost(self, speed: float) -> None:
        """Show the per-minute cost, and warn once accuracy starts to suffer."""
        if self._cost_label is None:
            return
        base = 0.016
        text = (
            f"About ${base / max(speed, 0.01):.4f} per minute of speech "
            f"(list price is ${base:.3f} per minute of audio)."
        )
        if speed >= self._SPEED_CAUTION:
            text += "  Expect noticeably more transcription errors this fast."
        self._cost_label.set_text(text)

    def _page_ask(self) -> Gtk.Box:
        page = self._page()
        current = settings_module.get()

        self._section(page, "ASK MODE")
        page.pack_start(
            theme.label(
                "Hold the Ask shortcut, say a question, and the answer lands "
                "on the clipboard instead of the transcript. Same recording "
                "path, different last step.",
                "hint",
            ),
            False, False, 0,
        )

        self._row(
            page, "Enabled", "",
            self._switch(
                current.ask.enabled,
                lambda on: self._edit("ask", enabled=on),
            ),
        )
        self._row(
            page, "Model",
            "Pick from the list or type any Gemini model name. Flash Lite "
            "answers in about a second for a fraction of a cent.",
            self._combo(
                list(ASK_MODELS), current.ask.model,
                lambda v: self._edit("ask", model=v),
                editable=True,
            ),
        )
        self._row(
            page, "Answer budget",
            "Maximum tokens in one answer. Too small and long answers get cut "
            "off mid-sentence.",
            self._spin(
                current.ask.max_tokens, 256, 65536, 256, 0,
                lambda v: self._edit_debounced("ask", max_tokens=int(v)),
            ),
        )
        self._row(
            page, "Temperature",
            "Lower is more predictable, higher more varied. 0.7 suits spoken "
            "questions.",
            self._spin(
                current.ask.temperature, 0.0, 2.0, 0.1, 1,
                lambda v: self._edit_debounced("ask", temperature=v),
            ),
        )
        self._row(
            page, "Show the answer in a window",
            "The answer is always copied; this also opens it for reading.",
            self._switch(
                current.ask.show_window,
                lambda on: self._edit("ask", show_window=on),
            ),
        )

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "INSTRUCTIONS")
        page.pack_start(
            theme.label(
                "What the model is told before your question. This is where "
                "you set the length, tone and format of the answers.",
                "hint",
            ),
            False, False, 0,
        )

        view = Gtk.TextView()
        view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        view.set_left_margin(8)
        view.set_right_margin(8)
        view.set_top_margin(6)
        view.set_bottom_margin(6)
        view.get_buffer().set_text(current.ask.system_prompt)
        view.get_buffer().connect("changed", self._on_prompt_changed)

        frame = Gtk.ScrolledWindow()
        frame.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        frame.set_size_request(-1, 150)
        frame.add(view)
        theme.style(frame, "card")
        page.pack_start(frame, False, False, 0)

        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.pack_start(
            self._button(
                "Restore the default wording",
                lambda: self._reset_prompt(view),
            ),
            False, False, 0,
        )
        page.pack_start(buttons, False, False, 0)

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "CREDENTIALS")
        configured = ask.is_configured()
        page.pack_start(
            theme.label(
                "GEMINI_API_KEY is set — Ask mode is ready."
                if configured else
                "GEMINI_API_KEY is not set. Add it to "
                f"{paths.config_dir() / '.env'} to enable Ask mode.",
                "hint",
            ),
            False, False, 0,
        )
        return page

    def _on_prompt_changed(self, buffer: Gtk.TextBuffer) -> None:
        if self._loading:
            return
        text = buffer.get_text(
            buffer.get_start_iter(), buffer.get_end_iter(), False
        )
        self._edit_debounced("ask", system_prompt=text)

    def _reset_prompt(self, view: Gtk.TextView) -> None:
        view.get_buffer().set_text(settings_module.DEFAULT_ASK_PROMPT)

    def _page_storage(self) -> Gtk.Box:
        page = self._page()
        current = settings_module.get()

        self._section(page, "WHAT IS STORED")
        self._usage_label = theme.label("Measuring…", "value")
        page.pack_start(self._usage_label, False, False, 0)

        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.pack_start(
            self._button("Open recordings", lambda: self._open(
                settings_module.get().storage.recordings_dir)),
            False, False, 0,
        )
        buttons.pack_start(
            self._button("Open transcripts", lambda: self._open(
                settings_module.get().storage.transcripts_dir)),
            False, False, 0,
        )
        buttons.pack_start(
            self._button("Refresh", self._refresh_dynamic), False, False, 0
        )
        page.pack_start(buttons, False, False, 0)

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "SPEECH PROVIDER")
        self._provider_label = theme.label("", "hint")
        page.pack_start(self._provider_label, False, False, 0)

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "ARCHIVE")
        self._row(
            page, "Keep a copy of every transcript",
            "Written as JSON plus one append-only index you can grep. This is "
            "what makes a transcript worth more than the clipboard.",
            self._switch(
                current.storage.archive_transcripts,
                lambda on: self._edit("storage", archive_transcripts=on),
            ),
        )

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "RECLAIMING SPACE")
        page.pack_start(
            theme.label(
                "Off by default. A recording is the only copy of what you "
                "said, so nothing is ever deleted on a schedule you did not "
                "ask for.",
                "hint",
            ),
            False, False, 0,
        )
        self._row(
            page, "Delete old recordings automatically", "",
            self._switch(
                current.storage.retention_enabled,
                lambda on: self._on_retention(on),
            ),
        )
        self._row(
            page, "Keep recordings for",
            "Days. Older recordings become candidates for removal.",
            self._spin(
                current.storage.retention_days, 1, 3650, 7, 0,
                lambda v: self._on_retention_field(retention_days=int(v)),
            ),
        )
        self._row(
            page, "Keep at most",
            "Gigabytes of recordings. The oldest are removed first once the "
            "folder is over this.",
            self._spin(
                current.storage.retention_max_gb, 0.5, 1000, 1, 1,
                lambda v: self._on_retention_field(retention_max_gb=v),
            ),
        )
        self._row(
            page, "Never delete an untranscribed recording",
            "Protects any recording whose words were never archived. Leave "
            "this on unless you are certain.",
            self._switch(
                current.storage.keep_untranscribed,
                lambda on: self._on_retention_field(keep_untranscribed=on),
            ),
        )

        self._cleanup_label = theme.label("", "hint")
        self._cleanup_label.set_line_wrap(True)
        page.pack_start(self._cleanup_label, False, False, 0)

        cleanup_buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        cleanup_buttons.pack_start(
            self._button("Preview what would go", self._scan_storage),
            False, False, 0,
        )
        cleanup_buttons.pack_start(
            self._button("Clean up now…", self._confirm_cleanup, "danger"),
            False, False, 0,
        )
        page.pack_start(cleanup_buttons, False, False, 0)
        return page

    def _on_retention(self, enabled: bool) -> None:
        self._edit("storage", retention_enabled=enabled)
        self._scan_storage()

    def _on_retention_field(self, **fields) -> None:
        self._edit_debounced("storage", **fields)

    def _page_about(self) -> Gtk.Box:
        page = self._page()
        from . import __version__

        self._section(page, "ABOUT")
        page.pack_start(
            theme.label(f"{paths.APP_NAME} {__version__}", "title"), False, False, 0
        )
        page.pack_start(
            theme.label(
                "Voice to clipboard, and a spoken question to an answer.",
                "subtitle",
            ),
            False, False, 0,
        )

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "WHERE THINGS LIVE")
        for title, value in (
            ("Settings", paths.settings_file()),
            ("Log", paths.log_file()),
            ("Recordings", settings_module.get().storage.recordings_dir),
            ("Transcripts", settings_module.get().storage.transcripts_dir),
        ):
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            row.pack_start(theme.label(title, "hint"), False, False, 0)
            path_label = theme.label(str(value), "value")
            path_label.set_selectable(True)
            path_label.set_ellipsize(Pango.EllipsizeMode.END)
            path_label.set_max_width_chars(44)
            row.pack_end(path_label, False, False, 0)
            page.pack_start(row, False, False, 0)

        page.pack_start(theme.divider(), False, False, 6)
        self._section(page, "CREDENTIALS")
        for name, status in credentials.describe().items():
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            row.pack_start(theme.label(name, "hint"), False, False, 0)
            row.pack_end(theme.label(status, "value"), False, False, 0)
            page.pack_start(row, False, False, 0)

        page.pack_start(theme.divider(), False, False, 6)
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        buttons.pack_start(
            self._button(
                "Re-transcribe last recording", self._on_retranscribe
            ),
            False, False, 0,
        )
        buttons.pack_start(
            self._button("Open log", lambda: self._open(paths.log_file())),
            False, False, 0,
        )
        page.pack_start(buttons, False, False, 0)
        return page

    # ── dynamic content ──────────────────────────────────────────────────

    def _refresh_dynamic(self) -> None:
        """Recompute the values that change while the window is closed.

        The storage figures mean walking thousands of recordings and the whole
        transcript archive, so they are measured on a worker thread. Doing it
        inline froze the GTK main loop for over a second on a large archive —
        and a hotkey press arriving in that gap is queued, not dropped, so a
        *start* press would begin recording late and lose whatever was said in
        the meantime.
        """
        if self._provider_label is not None:
            self._provider_label.set_text(
                f"Currently using {router.describe()}. After "
                f"{router.FAILURES_BEFORE_FALLBACK} failures in a row the "
                f"fallback takes over for {router.FALLBACK_MINUTES:.0f} minutes, "
                f"and the tray icon changes so you can tell."
            )
        self._scan_storage()

    def _scan_storage(self) -> None:
        """Measure the archive off the main thread and fill the labels in."""
        if self._usage_label is None and self._cleanup_label is None:
            return
        if self._usage_label is not None:
            self._usage_label.set_text("Measuring…")
        if self._cleanup_label is not None:
            self._cleanup_label.set_text("Measuring…")

        current = settings_module.get()

        def measure() -> None:
            try:
                result = (storage.usage(current), storage.plan(current, force=True))
            except OSError as exc:
                logger.error("Could not measure storage: %s", exc)
                GLib.idle_add(self._show_scan_failure, str(exc))
                return
            GLib.idle_add(self._show_storage, current, *result)

        try:
            threading.Thread(
                target=measure, name="ptt-storage-scan", daemon=True
            ).start()
        except RuntimeError as exc:
            # Better a brief freeze than a window with no numbers in it.
            logger.warning("Could not start the storage scan thread: %s", exc)
            measure()

    def _show_scan_failure(self, message: str) -> bool:
        for label in (self._usage_label, self._cleanup_label):
            if label is not None:
                label.set_text(f"Could not read the archive: {message}")
        return False

    def _show_storage(self, current, usage, proposal) -> bool:
        """Fill in the measured figures. Runs on the GTK main thread."""
        if self._usage_label is not None:
            oldest = (
                f", oldest {usage.oldest_recording_days:.0f} days"
                if usage.oldest_recording_days is not None else ""
            )
            self._usage_label.set_text(
                f"{usage.recording_count} recordings, "
                f"{storage.format_bytes(usage.recording_bytes)}{oldest}\n"
                f"{usage.transcript_count} transcripts, "
                f"{storage.format_bytes(usage.transcript_bytes)}"
            )
        if self._cleanup_label is None:
            return False
        parts = []
        if proposal.count:
            parts.append(
                f"{proposal.count} recording(s) could be removed, freeing "
                f"{storage.format_bytes(proposal.total_bytes)}."
            )
        else:
            parts.append("Nothing is currently eligible for removal.")
        if proposal.protected_untranscribed:
            parts.append(
                f"{proposal.protected_untranscribed} recording(s) are kept "
                f"because they have no archived transcript."
            )
        if not current.storage.retention_enabled:
            parts.append("Automatic clean-up is off.")
        self._cleanup_label.set_text(" ".join(parts))
        return False

    def _confirm_cleanup(self) -> None:
        """Ask before deleting, with the exact count and size in the question."""
        current = settings_module.get()
        proposal = storage.plan(current, force=True)
        if not proposal.count:
            self._set_status("Nothing to clean up.")
            return

        dialog = Gtk.MessageDialog(
            transient_for=self._window,
            modal=True,
            message_type=Gtk.MessageType.WARNING,
            buttons=Gtk.ButtonsType.OK_CANCEL,
            text=f"Delete {proposal.count} recording(s)?",
        )
        dialog.format_secondary_text(
            f"This frees {storage.format_bytes(proposal.total_bytes)} and "
            f"cannot be undone. Transcripts are kept.\n\n"
            f"{proposal.protected_untranscribed} untranscribed recording(s) "
            f"will not be touched."
        )
        response = dialog.run()
        dialog.destroy()

        if response != Gtk.ResponseType.OK:
            return

        result = storage.apply(proposal, current)
        self._set_status(
            f"Removed {result.removed} recording(s), freed "
            f"{storage.format_bytes(result.freed_bytes)}."
        )
        self._refresh_dynamic()

    @staticmethod
    def _open(path) -> None:
        """Open a file or folder in the desktop's default handler."""
        try:
            subprocess.Popen(
                ["xdg-open", str(path)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            logger.error("Could not open %s: %s", path, exc)

    # ── window callbacks ─────────────────────────────────────────────────

    def _on_delete(self, window, _event) -> bool:
        window.hide()
        return True

    def _on_key(self, window, event) -> bool:
        if event.keyval == Gdk.KEY_Escape:
            window.hide()
            return True
        return False
