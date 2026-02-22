"""
Transparent GTK overlay for on-screen notifications.

Features:
- Click-through: clicks pass through to windows below
- Position memory: saves/restores position between sessions
- Always-on-top via GDK_BACKEND=x11
- Hidden from dock, sidebar, and taskbar
- Single-window: newest event always replaces current content

IMPORTANT: Methods prefixed with `direct_` are main-thread-only.
They skip GLib.idle_add for zero-latency updates from GLib.timeout
callbacks. Never call them from a worker thread.
"""

import cairo
import json
import logging
import math
from pathlib import Path
from typing import Optional

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")

from gi.repository import Gdk, GLib, Gtk  # noqa: E402

logger = logging.getLogger(__name__)

_POSITION_FILE = Path.home() / ".pushtotalk" / "overlay_position.json"
_DEFAULT_Y_OFFSET = 40  # px from top of screen


def _save_position(x: int, y: int) -> None:
    """Save overlay position to disk."""
    try:
        display = Gdk.Display.get_default()
        monitor = display.get_primary_monitor() or display.get_monitor(0)
        geo = monitor.get_geometry()

        if geo.x <= x <= geo.x + geo.width and geo.y <= y <= geo.y + geo.height:
            _POSITION_FILE.parent.mkdir(parents=True, exist_ok=True)
            _POSITION_FILE.write_text(json.dumps({"x": x, "y": y}))
    except Exception as e:
        logger.warning(f"Could not save overlay position: {e}")


def _load_position() -> Optional[tuple[int, int]]:
    """Load saved overlay position, validate it's still on-screen."""
    try:
        if _POSITION_FILE.exists():
            data = json.loads(_POSITION_FILE.read_text())
            x, y = int(data["x"]), int(data["y"])

            display = Gdk.Display.get_default()
            for i in range(display.get_n_monitors()):
                monitor = display.get_monitor(i)
                geo = monitor.get_geometry()
                if (geo.x <= x <= geo.x + geo.width
                        and geo.y <= y <= geo.y + geo.height):
                    return (x, y)
    except Exception as e:
        logger.debug(f"Could not load overlay position: {e}")
    return None


def _get_default_position() -> tuple[int, int]:
    """Get default position: top-center of primary monitor."""
    display = Gdk.Display.get_default()
    monitor = display.get_primary_monitor() or display.get_monitor(0)
    geo = monitor.get_geometry()
    x = geo.x + (geo.width - 300) // 2
    y = geo.y + _DEFAULT_Y_OFFSET
    return (x, y)


class Overlay:
    """
    Simple single-window overlay.

    Newest event always replaces whatever is currently showing.
    Click-through so it never interferes with user's work.
    """

    def __init__(self):
        self._window: Optional[Gtk.Window] = None
        self._label: Optional[Gtk.Label] = None
        self._hide_timer: Optional[int] = None
        self._position: Optional[tuple[int, int]] = None
        self._initialized = False
        self._visible = False

    def initialize(self) -> None:
        """Create the overlay window."""
        if self._initialized:
            return

        self._window = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        self._window.set_decorated(False)
        self._window.set_resizable(False)
        self._window.set_keep_above(True)
        self._window.set_skip_taskbar_hint(True)
        self._window.set_skip_pager_hint(True)
        self._window.set_type_hint(Gdk.WindowTypeHint.NOTIFICATION)
        self._window.set_accept_focus(False)
        self._window.set_focus_on_map(False)

        # Transparent background
        screen = self._window.get_screen()
        visual = screen.get_rgba_visual()
        if visual:
            self._window.set_visual(visual)
        self._window.set_app_paintable(True)
        self._window.connect("draw", self._on_draw)

        # Label styled via widget-level CSS (not screen-level)
        self._label = Gtk.Label()
        self._label.set_use_markup(True)
        self._label.set_justify(Gtk.Justification.CENTER)

        css = b"""
        label {
            color: white;
            font-size: 18px;
            font-weight: bold;
            font-family: 'Inter', 'Segoe UI', 'Ubuntu', sans-serif;
            padding: 12px 24px;
        }
        """
        css_provider = Gtk.CssProvider()
        css_provider.load_from_data(css)
        self._label.get_style_context().add_provider(
            css_provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

        self._window.add(self._label)

        # Load saved position or use default
        self._position = _load_position() or _get_default_position()

        self._initialized = True
        logger.info("Overlay initialized (click-through)")

    def _on_draw(self, widget, cr):
        """Draw semi-transparent dark background with rounded corners."""
        allocation = widget.get_allocation()
        width = allocation.width
        height = allocation.height
        radius = 12

        cr.set_operator(0)  # CLEAR
        cr.paint()
        cr.set_operator(2)  # OVER

        cr.new_sub_path()
        cr.arc(width - radius, radius, radius, -math.pi / 2, 0)
        cr.arc(width - radius, height - radius, radius, 0, math.pi / 2)
        cr.arc(radius, height - radius, radius, math.pi / 2, math.pi)
        cr.arc(radius, radius, radius, math.pi, 3 * math.pi / 2)
        cr.close_path()

        cr.set_source_rgba(0.1, 0.1, 0.1, 0.85)
        cr.fill()
        return False  # let GTK draw child widgets (label)

    def _make_click_through(self) -> None:
        """Set an empty input region so clicks pass through."""
        gdk_window = self._window.get_window()
        if gdk_window:
            empty_region = cairo.Region()
            gdk_window.input_shape_combine_region(empty_region, 0, 0)

    def _do_show(self, markup: str) -> None:
        """Show overlay with markup -- MUST be called on main thread."""
        if not self._initialized:
            self.initialize()

        self._cancel_hide_timer()
        self._label.set_markup(markup)

        if not self._visible:
            self._window.show_all()

            req = self._window.get_preferred_size()[1]
            win_width = max(req.width, 200)
            win_height = max(req.height, 40)

            x, y = self._position or _get_default_position()
            self._window.resize(win_width, win_height)
            self._window.move(x, y)
            self._window.set_keep_above(True)
            self._make_click_through()
            self._visible = True
        else:
            # Resize to fit new content (e.g. "REC 00:05" -> success msg)
            req = self._window.get_preferred_size()[1]
            win_width = max(req.width, 200)
            win_height = max(req.height, 40)
            self._window.resize(win_width, win_height)

            # Force the compositor to re-composite this window.
            # GNOME's compositor caches window surfaces and can stop
            # re-compositing them after Activities or focus changes.
            # invalidate_rect + process_updates forces a synchronous
            # redraw that the compositor must acknowledge.
            gdk_win = self._window.get_window()
            if gdk_win:
                gdk_win.invalidate_rect(None, True)
                gdk_win.process_updates(True)
            else:
                self._window.queue_draw()

    # ---- Public API (thread-safe via GLib.idle_add) ----

    def show_recording(self, duration: float = 0.0) -> None:
        """Show recording indicator -- thread-safe, uses GLib.idle_add."""
        markup = self._recording_markup(duration)
        GLib.idle_add(self._do_show, markup)

    def show_processing(self) -> None:
        """Show processing indicator -- thread-safe."""
        GLib.idle_add(
            self._do_show,
            '<span foreground="#d4a640">Transcribing...</span>',
        )

    def show_success(self, message: str = "Copied to clipboard") -> None:
        """Show success message, auto-hide after 3s -- thread-safe."""
        def _update():
            self._do_show(f'<span foreground="#5ac47d">{message}</span>')
            self._hide_timer = GLib.timeout_add(3000, self._auto_hide)
            return False
        GLib.idle_add(_update)

    def show_error(self, message: str = "Transcription failed") -> None:
        """Show error message, auto-hide after 5s -- thread-safe."""
        def _update():
            self._do_show(f'<span foreground="#e05555">{message}</span>')
            self._hide_timer = GLib.timeout_add(5000, self._auto_hide)
            return False
        GLib.idle_add(_update)

    # ---- Direct API (main-thread-only, zero latency) ----

    def direct_show_recording(self, duration: float) -> None:
        """Update recording display -- ONLY call from GLib timeout/main thread.
        Skips GLib.idle_add for immediate rendering."""
        markup = self._recording_markup(duration)
        self._do_show(markup)

    def direct_show_processing(self) -> None:
        """Show processing -- ONLY call from main thread."""
        self._do_show('<span foreground="#d4a640">Transcribing...</span>')

    # ---- Helpers ----

    @staticmethod
    def _recording_markup(duration: float) -> str:
        minutes = int(duration) // 60
        seconds = int(duration) % 60
        text = f"REC  {minutes:02d}:{seconds:02d}"
        return f'<span foreground="#e05555" font_weight="bold">{text}</span>'

    def hide(self) -> None:
        """Hide the overlay."""
        def _do_hide():
            self._cancel_hide_timer()
            if self._window:
                self._window.hide()
            self._visible = False
            return False
        GLib.idle_add(_do_hide)

    def _auto_hide(self) -> bool:
        if self._window:
            self._window.hide()
        self._visible = False
        self._hide_timer = None
        return False

    def _cancel_hide_timer(self) -> None:
        if self._hide_timer is not None:
            GLib.source_remove(self._hide_timer)
            self._hide_timer = None

    def set_position(self, x: int, y: int) -> None:
        """Set and save overlay position (from settings)."""
        self._position = (x, y)
        _save_position(x, y)
        if self._visible and self._window:
            self._window.move(x, y)

    def get_position(self) -> tuple[int, int]:
        """Get current overlay position."""
        return self._position or _get_default_position()

    def destroy(self) -> None:
        """Clean up."""
        self._cancel_hide_timer()
        if self._window:
            self._window.destroy()
            self._window = None
        self._initialized = False
        self._visible = False
