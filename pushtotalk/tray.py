"""
The tray icon: the app's permanent presence on the desktop.

This is the only always-visible part of the app, so it carries the state at a
glance — a microphone glyph that is grey when idle, red while recording, amber
while working — and the label beside it doubles as the recording clock. The
menu is the full set of things you can do without a keyboard.

Icons are drawn once into the data directory as SVG rather than shipped as
binaries, so they stay in step with the palette in ``theme`` and there is no
image asset to keep in sync with the code.

Design contract:
- {P} ``initialize()`` is called on the GTK main thread.
- {Q} Returns True when the indicator is live. Every state method is safe from
  any thread and leaves the icon, its label and the menu's status line in
  agreement. Returning False means no tray is available; every other feature
  keeps working.
"""

from __future__ import annotations

import logging
from pathlib import Path
from collections.abc import Callable

import gi

gi.require_version("Gtk", "3.0")

try:
    gi.require_version("AyatanaAppIndicator3", "0.1")
    from gi.repository import AyatanaAppIndicator3 as AppIndicator
except (ImportError, ValueError):
    try:
        gi.require_version("AppIndicator3", "0.1")
        from gi.repository import AppIndicator3 as AppIndicator
    except (ImportError, ValueError):
        AppIndicator = None

from gi.repository import GLib, Gtk

from . import paths, theme

logger = logging.getLogger(__name__)

_ICON_STATES = {
    "ptt-idle": theme.TEXT_DIM,
    "ptt-recording": theme.RECORDING,
    "ptt-working": theme.WORKING,
    "ptt-done": theme.SUCCESS,
    "ptt-error": theme.RECORDING,
}

# Resting icon while the fallback provider is primary: a filled dark mic with a
# light outline, so it reads as the requested "black mic" and stays visible on a
# dark panel, where a plain black glyph would simply disappear.
_FALLBACK_ICON = "ptt-fallback"

# How long a result stays on the icon before it returns to idle.
_RESULT_HOLD_MS = 3000


def _microphone_svg(colour: str) -> str:
    """A microphone glyph in ``colour``, sized for a 22 px tray slot."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<svg width="22" height="22" viewBox="0 0 22 22" '
        'xmlns="http://www.w3.org/2000/svg">\n'
        f'  <path d="M11 3.2a2.6 2.6 0 0 1 2.6 2.6v4.8a2.6 2.6 0 0 1-5.2 0V5.8'
        f'A2.6 2.6 0 0 1 11 3.2z" fill="{colour}"/>\n'
        f'  <path d="M6.2 10.1v0.6a4.8 4.8 0 0 0 9.6 0v-0.6" fill="none" '
        f'stroke="{colour}" stroke-width="1.7" stroke-linecap="round"/>\n'
        f'  <path d="M11 15.5v3.1" stroke="{colour}" stroke-width="1.7" '
        f'stroke-linecap="round"/>\n'
        '</svg>\n'
    )


def _fallback_svg() -> str:
    """The fallback-mode mic: dark fill, light outline."""
    fill = theme.hex_of(theme.BACKGROUND)
    stroke = theme.hex_of(theme.TEXT_DIM)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<svg width="22" height="22" viewBox="0 0 22 22" '
        'xmlns="http://www.w3.org/2000/svg">\n'
        f'  <path d="M11 3.2a2.6 2.6 0 0 1 2.6 2.6v4.8a2.6 2.6 0 0 1-5.2 0V5.8'
        f'A2.6 2.6 0 0 1 11 3.2z" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="1.3"/>\n'
        f'  <path d="M6.2 10.1v0.6a4.8 4.8 0 0 0 9.6 0v-0.6" fill="none" '
        f'stroke="{stroke}" stroke-width="1.7" stroke-linecap="round"/>\n'
        f'  <path d="M11 15.5v3.1" stroke="{stroke}" stroke-width="1.7" '
        f'stroke-linecap="round"/>\n'
        '</svg>\n'
    )


def ensure_icons() -> Path:
    """Write the state icons to the data directory and return it.

    Raises:
        OSError: If the icons cannot be written, since without them the
            indicator would show a broken-image placeholder.
    """
    directory = paths.ensure_dir(paths.icon_dir())
    wanted = {
        name: _microphone_svg(theme.hex_of(colour))
        for name, colour in _ICON_STATES.items()
    }
    wanted[_FALLBACK_ICON] = _fallback_svg()
    for name, payload in wanted.items():
        target = directory / f"{name}.svg"
        # Only rewrite when the contents changed, so an upgrade refreshes the
        # icons but a normal start does no disk writes at all.
        try:
            if target.is_file() and target.read_text(encoding="utf-8") == payload:
                continue
        except OSError:
            pass
        target.write_text(payload, encoding="utf-8")
    return directory


class TrayIcon:
    """The indicator and its menu."""

    def __init__(
        self,
        *,
        on_dictate: Callable[[], None],
        on_ask: Callable[[], None],
        on_retranscribe: Callable[[], None],
        on_copy_last: Callable[[], None],
        on_settings: Callable[[], None],
        on_history: Callable[[], None],
        on_restart: Callable[[], None],
        on_quit: Callable[[], None],
        on_overlay_toggle: Callable[[bool], None],
        overlay_enabled: bool,
    ) -> None:
        self._callbacks = {
            "dictate": on_dictate,
            "ask": on_ask,
            "retranscribe": on_retranscribe,
            "copy_last": on_copy_last,
            "settings": on_settings,
            "history": on_history,
            "restart": on_restart,
            "quit": on_quit,
        }
        self._on_overlay_toggle = on_overlay_toggle
        self._overlay_enabled = overlay_enabled

        self._indicator = None
        self._status_item: Gtk.MenuItem | None = None
        self._dictate_item: Gtk.MenuItem | None = None
        self._overlay_item: Gtk.CheckMenuItem | None = None
        self._reset_timer: int | None = None
        self._suppress_toggle = False
        # Which provider is primary. The resting icon differs so the mode is
        # visible without opening a menu.
        self._fallback_mode = False
        self._fallback_detail = ""

    # ── lifecycle ────────────────────────────────────────────────────────

    def initialize(self) -> bool:
        """Create the indicator.

        Returns:
            True on success. False when no AppIndicator implementation is
            installed — the app then runs without a tray rather than failing,
            and says how to get one.
        """
        if AppIndicator is None:
            logger.warning(
                "No AppIndicator library found, so there will be no tray icon. "
                "Install it with: sudo apt install gir1.2-ayatanaappindicator3-0.1"
            )
            return False

        try:
            icon_dir = ensure_icons()
        except OSError as exc:
            logger.error("Could not write the tray icons: %s", exc)
            return False

        self._indicator = AppIndicator.Indicator.new(
            paths.APP_ID, "ptt-idle",
            AppIndicator.IndicatorCategory.APPLICATION_STATUS,
        )
        self._indicator.set_icon_theme_path(str(icon_dir))
        self._indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)
        self._indicator.set_title(paths.APP_NAME)
        self._indicator.set_menu(self._build_menu())

        logger.info("Tray icon ready")
        return True

    def _build_menu(self) -> Gtk.Menu:
        """Assemble the indicator menu."""
        menu = Gtk.Menu()

        self._status_item = Gtk.MenuItem(label="Ready")
        self._status_item.set_sensitive(False)
        menu.append(self._status_item)
        menu.append(Gtk.SeparatorMenuItem())

        self._dictate_item = self._add(menu, "Start dictation", "dictate")
        self._add(menu, "Ask a question", "ask")
        # Above re-transcribe on purpose: recovering a result you already had
        # is the common case, and it costs nothing.
        self._add(menu, "Copy last transcript", "copy_last")
        self._add(menu, "Re-transcribe last recording", "retranscribe")
        menu.append(Gtk.SeparatorMenuItem())

        self._overlay_item = Gtk.CheckMenuItem(label="Show overlay")
        self._overlay_item.set_active(self._overlay_enabled)
        self._overlay_item.connect("toggled", self._on_overlay_item)
        menu.append(self._overlay_item)

        self._add(menu, "History", "history")
        self._add(menu, "Settings", "settings")
        menu.append(Gtk.SeparatorMenuItem())

        self._add(menu, "Restart", "restart")
        self._add(menu, "Quit", "quit")

        menu.show_all()
        return menu

    def _add(self, menu: Gtk.Menu, label: str, key: str) -> Gtk.MenuItem:
        """Append one menu item wired to a callback."""
        item = Gtk.MenuItem(label=label)
        item.connect("activate", lambda _widget, name=key: self._invoke(name))
        menu.append(item)
        return item

    def _invoke(self, key: str) -> None:
        """Run a menu callback, keeping a failure out of the GTK main loop."""
        callback = self._callbacks.get(key)
        if callback is None:
            return
        try:
            callback()
        except Exception as exc:
            logger.error("Tray action %r failed: %s", key, exc, exc_info=True)

    def destroy(self) -> None:
        """Remove the indicator and cancel any pending reset."""
        self._cancel_reset()
        if self._indicator is not None:
            self._indicator.set_status(AppIndicator.IndicatorStatus.PASSIVE)
            self._indicator = None

    # ── state ────────────────────────────────────────────────────────────

    def set_idle(self) -> None:
        """Back to the resting state, in whichever provider mode is active."""
        icon = _FALLBACK_ICON if self._fallback_mode else "ptt-idle"
        status = (
            f"Ready — {self._fallback_detail}" if self._fallback_mode else "Ready"
        )
        self._post(self._apply, icon, "", status, "Start dictation")

    def set_provider_mode(self, *, fallback: bool, detail: str) -> None:
        """Show which speech provider is currently primary.

        Args:
            fallback: True when the fallback provider has taken over.
            detail: One line explaining why, for the menu's status entry.

        Only redraws when something actually changed, so this is safe to call
        from a periodic check.
        """
        if fallback == self._fallback_mode and detail == self._fallback_detail:
            return
        self._fallback_mode = fallback
        self._fallback_detail = detail
        logger.info(
            "Provider mode: %s", detail or ("fallback" if fallback else "primary")
        )
        self.set_idle()

    def set_recording(self, clock: str, *, ask: bool = False) -> None:
        """Recording, with the elapsed time beside the icon."""
        what = "Asking" if ask else "Recording"
        self._post(
            self._apply, "ptt-recording", clock, f"{what}  {clock}",
            "Stop and transcribe",
        )

    def set_working(self, message: str = "Transcribing") -> None:
        """A transcription or answer is in flight."""
        self._post(self._apply, "ptt-working", "", message, "Start dictation")

    def set_success(self, words: int) -> None:
        """Show a word count briefly, then return to idle."""
        self._post(
            self._apply, "ptt-done", str(words), f"Done — {words} words",
            "Start dictation", _RESULT_HOLD_MS,
        )

    def set_error(self, message: str = "Failed") -> None:
        """Show a failure briefly, then return to idle."""
        self._post(
            self._apply, "ptt-error", "!", message, "Start dictation",
            _RESULT_HOLD_MS,
        )

    def set_overlay_enabled(self, enabled: bool) -> None:
        """Reflect the overlay preference without re-firing the callback."""
        def update() -> bool:
            if self._overlay_item is not None:
                self._suppress_toggle = True
                self._overlay_item.set_active(enabled)
                self._suppress_toggle = False
            self._overlay_enabled = enabled
            return False
        self._post(update)

    # ── internals ────────────────────────────────────────────────────────

    def _post(self, function: Callable, *args) -> None:
        """Run ``function`` on the GTK main thread."""
        GLib.idle_add(function, *args)

    def _apply(self, icon: str, label: str, status: str,
               dictate_label: str, reset_after_ms: int = 0) -> bool:
        """Set icon, label and menu text together, so they never disagree."""
        self._cancel_reset()
        if self._indicator is not None:
            self._indicator.set_icon_full(icon, status)
            # The second argument is a width hint; a wide guide string stops
            # the panel resizing on every clock tick.
            self._indicator.set_label(label, "00:00")
        if self._status_item is not None:
            self._status_item.set_label(status)
        if self._dictate_item is not None:
            self._dictate_item.set_label(dictate_label)
        if reset_after_ms:
            self._reset_timer = GLib.timeout_add(reset_after_ms, self._auto_reset)
        return False

    def _auto_reset(self) -> bool:
        self._reset_timer = None
        icon = _FALLBACK_ICON if self._fallback_mode else "ptt-idle"
        status = (
            f"Ready — {self._fallback_detail}" if self._fallback_mode else "Ready"
        )
        self._apply(icon, "", status, "Start dictation")
        return False

    def _cancel_reset(self) -> None:
        if self._reset_timer is not None:
            GLib.source_remove(self._reset_timer)
            self._reset_timer = None

    def _on_overlay_item(self, widget: Gtk.CheckMenuItem) -> None:
        """Handle the overlay checkbox, ignoring programmatic changes."""
        if self._suppress_toggle:
            return
        active = widget.get_active()
        self._overlay_enabled = active
        try:
            self._on_overlay_toggle(active)
        except Exception as exc:
            logger.error("Overlay toggle failed: %s", exc, exc_info=True)
