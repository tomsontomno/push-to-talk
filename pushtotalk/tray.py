"""
System tray icon using AppIndicator3.

Shows recording state via icon color and provides right-click menu
for settings and quit.
"""

import logging
from pathlib import Path
from typing import Callable, Optional

import gi

gi.require_version("Gtk", "3.0")

try:
    gi.require_version("AyatanaAppIndicator3", "0.1")
    from gi.repository import AyatanaAppIndicator3 as AppIndicator3
except (ValueError, ImportError):
    try:
        gi.require_version("AppIndicator3", "0.1")
        from gi.repository import AppIndicator3
    except (ValueError, ImportError):
        AppIndicator3 = None

from gi.repository import GLib, Gtk  # noqa: E402

from .prefs import get_pref

logger = logging.getLogger(__name__)

_ICON_DIR: Optional[Path] = None


def _get_icon_dir() -> Path:
    """Get or create the icon directory with SVG icons."""
    global _ICON_DIR
    if _ICON_DIR is not None:
        return _ICON_DIR

    _ICON_DIR = Path.home() / ".pushtotalk" / "icons"
    _ICON_DIR.mkdir(parents=True, exist_ok=True)

    # Create SVG icons for each state
    icons = {
        "ptt-idle": "#4CAF50",       # Green = ready
        "ptt-recording": "#F44336",  # Red = recording
        "ptt-processing": "#FFC107", # Yellow = transcribing
    }

    for name, color in icons.items():
        svg_path = _ICON_DIR / f"{name}.svg"
        svg_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg width="22" height="22" viewBox="0 0 22 22"
     xmlns="http://www.w3.org/2000/svg">
  <circle cx="11" cy="11" r="9" fill="{color}" stroke="white" stroke-width="1.5"/>
  <circle cx="11" cy="11" r="4" fill="white" opacity="0.9"/>
</svg>"""
        svg_path.write_text(svg_content)

    return _ICON_DIR


class TrayIcon:
    """System tray icon with state indicator, menu, and overlay toggle."""

    def __init__(
        self,
        on_settings_click: Optional[Callable[[], None]] = None,
        on_quit_click: Optional[Callable[[], None]] = None,
    ):
        self._on_settings_click = on_settings_click
        self._on_quit_click = on_quit_click
        self._indicator = None
        self._status_item: Optional[Gtk.MenuItem] = None
        self._reset_timer: Optional[int] = None


    def initialize(self) -> bool:
        """Create the tray icon. Returns False if not available."""
        if AppIndicator3 is None:
            logger.warning(
                "AppIndicator3 not available. Install: "
                "sudo apt install gir1.2-ayatanaappindicator3-0.1"
            )
            return False

        icon_dir = _get_icon_dir()

        self._indicator = AppIndicator3.Indicator.new(
            "pushtotalk",
            "ptt-idle",
            AppIndicator3.IndicatorCategory.APPLICATION_STATUS,
        )
        self._indicator.set_status(AppIndicator3.IndicatorStatus.ACTIVE)
        self._indicator.set_icon_theme_path(str(icon_dir))
        self._indicator.set_title("PushToTalk")

        # Build menu
        menu = Gtk.Menu()

        self._status_item = Gtk.MenuItem(label="Ready")
        self._status_item.set_sensitive(False)
        menu.append(self._status_item)
        menu.append(Gtk.SeparatorMenuItem())

        settings_item = Gtk.MenuItem(label="Settings")
        settings_item.connect("activate", self._on_settings)
        menu.append(settings_item)
        menu.append(Gtk.SeparatorMenuItem())

        quit_item = Gtk.MenuItem(label="Quit")
        quit_item.connect("activate", self._on_quit)
        menu.append(quit_item)

        menu.show_all()
        self._indicator.set_menu(menu)

        logger.info("Tray icon initialized")
        return True

    def set_idle(self) -> None:
        """Set tray to idle state (green)."""
        def _update():
            if self._indicator:
                self._indicator.set_icon_full("ptt-idle", "Ready")
                self._indicator.set_label("", "")
            if self._status_item:
                self._status_item.set_label("Ready")
            return False
        GLib.idle_add(_update)

    def set_recording(self, duration_str: str = "00:00") -> None:
        """Set tray to recording state (red) with duration label."""
        def _update():
            if self._indicator:
                self._indicator.set_icon_full("ptt-recording", "Recording")
                self._indicator.set_label(duration_str, "00:00")
            if self._status_item:
                self._status_item.set_label(f"Recording  {duration_str}")
            return False
        GLib.idle_add(_update)

    def set_processing(self) -> None:
        """Set tray to processing state (yellow, no label)."""
        def _update():
            self._cancel_reset_timer()
            if self._indicator:
                self._indicator.set_icon_full("ptt-processing", "Transcribing")
                self._indicator.set_label("", "")
            if self._status_item:
                self._status_item.set_label("Transcribing...")
            return False
        GLib.idle_add(_update)

    def set_success(self, word_count: int) -> None:
        """Show green icon with word count for 3 seconds, then reset to idle."""
        def _update():
            self._cancel_reset_timer()
            if self._indicator:
                self._indicator.set_icon_full("ptt-idle", "Done")
                self._indicator.set_label(str(word_count), "000")
            if self._status_item:
                self._status_item.set_label(f"Done ({word_count} words)")
            self._reset_timer = GLib.timeout_add(3000, self._auto_reset)
            return False
        GLib.idle_add(_update)

    def set_error(self) -> None:
        """Show red icon with '0' for 3 seconds, then reset to idle."""
        def _update():
            self._cancel_reset_timer()
            if self._indicator:
                self._indicator.set_icon_full("ptt-recording", "Error")
                self._indicator.set_label("0", "000")
            if self._status_item:
                self._status_item.set_label("Failed")
            self._reset_timer = GLib.timeout_add(3000, self._auto_reset)
            return False
        GLib.idle_add(_update)

    def _auto_reset(self) -> bool:
        """Timer callback: reset tray to idle."""
        self._reset_timer = None
        if self._indicator:
            self._indicator.set_icon_full("ptt-idle", "Ready")
            self._indicator.set_label("", "")
        if self._status_item:
            self._status_item.set_label("Ready")
        return False  # Don't repeat

    def _cancel_reset_timer(self) -> None:
        """Cancel any pending auto-reset timer."""
        if self._reset_timer is not None:
            GLib.source_remove(self._reset_timer)
            self._reset_timer = None

    def _on_settings(self, _widget) -> None:
        if self._on_settings_click:
            self._on_settings_click()

    def _on_quit(self, _widget) -> None:
        if self._on_quit_click:
            self._on_quit_click()

    def destroy(self) -> None:
        """Clean up."""
        self._cancel_reset_timer()
        self._indicator = None
