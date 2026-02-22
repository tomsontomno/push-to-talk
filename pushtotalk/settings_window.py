"""
Settings window — compact GTK panel launched from the tray icon.

Uses ONLY widget-level CSS (no screen-level providers that could
interfere with the overlay or system theme).

Methods prefixed with `direct_` skip GLib.idle_add — they must
only be called from the GTK main thread.
"""

import logging
import subprocess
from typing import Callable, Optional

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")

from gi.repository import Gdk, GLib, Gtk  # noqa: E402

from .config import get_config, update_speed

logger = logging.getLogger(__name__)

# ── Overlay position presets ─────────────────────────────────────────
_PRESET_NAMES = [
    "Top Left", "Top Center", "Top Right",
    "Bottom Left", "Bottom Center", "Bottom Right",
]


def _compute_preset_position(name: str) -> tuple[int, int]:
    """Compute absolute pixel position for a named preset."""
    display = Gdk.Display.get_default()
    monitor = display.get_primary_monitor() or display.get_monitor(0)
    geo = monitor.get_geometry()
    overlay_w, overlay_h = 280, 50
    margin = 40

    positions = {
        "Top Left":      (geo.x + margin, geo.y + margin),
        "Top Center":    (geo.x + (geo.width - overlay_w) // 2, geo.y + margin),
        "Top Right":     (geo.x + geo.width - overlay_w - margin, geo.y + margin),
        "Bottom Left":   (geo.x + margin, geo.y + geo.height - overlay_h - margin),
        "Bottom Center": (geo.x + (geo.width - overlay_w) // 2,
                          geo.y + geo.height - overlay_h - margin),
        "Bottom Right":  (geo.x + geo.width - overlay_w - margin,
                          geo.y + geo.height - overlay_h - margin),
    }
    return positions.get(name, positions["Top Center"])


class SettingsWindow:
    """Compact settings panel for PushToTalk."""

    def __init__(self):
        self._window: Optional[Gtk.Window] = None
        self._speed_label: Optional[Gtk.Label] = None
        self._speed_scale: Optional[Gtk.Scale] = None
        self._status_label: Optional[Gtk.Label] = None
        self._cost_label: Optional[Gtk.Label] = None
        self._position_combo: Optional[Gtk.ComboBoxText] = None
        self._speed_save_timer: Optional[int] = None
        self._on_position_changed: Optional[Callable] = None
        self._visible = False

    def set_on_position_changed(self, callback: Callable) -> None:
        """Set callback: callback(x, y) when user picks overlay position."""
        self._on_position_changed = callback

    def toggle(self) -> None:
        if self._visible and self._window:
            self._window.hide()
            self._visible = False
        else:
            self.show()

    def show(self) -> None:
        def _show():
            if self._window is None:
                self._create_window()
            self._window.show_all()
            self._window.present()
            self._visible = True
            return False
        GLib.idle_add(_show)

    def hide(self) -> None:
        def _hide():
            if self._window:
                self._window.hide()
            self._visible = False
            return False
        GLib.idle_add(_hide)

    # ──── Status updates ────

    def update_status(self, markup: str) -> None:
        """Thread-safe status update via GLib.idle_add."""
        GLib.idle_add(self._set_status, markup)

    def direct_update_status(self, markup: str) -> None:
        """Main-thread-only status update — zero latency, no idle_add."""
        self._set_status(markup)

    def _set_status(self, markup: str) -> bool:
        """Actually set the label markup. Returns False for idle_add compat."""
        if self._status_label:
            self._status_label.set_markup(markup)
            self._status_label.queue_draw()
        return False

    # ──── Window creation ────

    def _apply_widget_css(self, widget: Gtk.Widget, css_bytes: bytes) -> None:
        """Apply CSS to a SINGLE widget (not screen-wide)."""
        provider = Gtk.CssProvider()
        provider.load_from_data(css_bytes)
        widget.get_style_context().add_provider(
            provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

    def _create_window(self) -> None:
        """Create the settings window."""
        config = get_config()

        self._window = Gtk.Window(title="PushToTalk")
        self._window.set_default_size(320, -1)
        self._window.set_resizable(False)
        self._window.set_position(Gtk.WindowPosition.CENTER)
        self._window.set_keep_above(True)
        self._window.set_skip_taskbar_hint(True)
        self._window.set_skip_pager_hint(True)
        self._window.set_type_hint(Gdk.WindowTypeHint.DIALOG)
        self._window.connect("delete-event", self._on_close)

        # Dark background on the window itself (widget-level only)
        self._apply_widget_css(self._window, b"""
            window {
                background-color: #141419;
            }
        """)

        vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        vbox.set_margin_top(18)
        vbox.set_margin_bottom(18)
        vbox.set_margin_start(20)
        vbox.set_margin_end(20)

        # ─── Title ───
        title = self._styled_label("PushToTalk", b"""
            label { color: #e0e0e8; font-size: 15px; font-weight: 700;
                    font-family: 'Inter', 'Ubuntu', sans-serif; }
        """)
        title.set_halign(Gtk.Align.START)
        vbox.pack_start(title, False, False, 0)

        # ─── Status bar ───
        status_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._apply_widget_css(status_bar, b"""
            box { background-color: #1a1a22; border-radius: 6px;
                  padding: 10px 14px; }
        """)

        self._status_label = self._styled_label(
            '<span foreground="#5ac47d">Ready</span>',
            b"label { color: #b0b0b8; font-size: 12px; "
            b"font-family: 'Inter', 'Ubuntu', sans-serif; }",
            use_markup=True,
        )
        self._status_label.set_halign(Gtk.Align.START)
        status_bar.pack_start(self._status_label, True, True, 4)
        vbox.pack_start(status_bar, False, False, 0)

        # ─── Separator ───
        vbox.pack_start(Gtk.Separator(), False, False, 2)

        # ─── Speed ───
        speed_header = self._section_label("SPEED")
        vbox.pack_start(speed_header, False, False, 0)

        speed_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)

        adjustment = Gtk.Adjustment(
            value=config.speed, lower=1.0, upper=3.0,
            step_increment=0.25, page_increment=0.5,
        )
        self._speed_scale = Gtk.Scale(
            orientation=Gtk.Orientation.HORIZONTAL, adjustment=adjustment,
        )
        self._speed_scale.set_digits(2)
        self._speed_scale.set_hexpand(True)
        self._speed_scale.set_draw_value(False)

        for val in [1.0, 1.5, 2.0, 2.5, 3.0]:
            self._speed_scale.add_mark(val, Gtk.PositionType.BOTTOM, None)

        self._speed_scale.connect("value-changed", self._on_speed_changed)
        speed_row.pack_start(self._speed_scale, True, True, 0)

        self._speed_label = self._styled_label(
            f'{config.speed:.1f}x',
            b"label { color: #e0e0e8; font-size: 12px; font-weight: 600; "
            b"font-family: 'JetBrains Mono', 'Ubuntu Mono', monospace; }",
        )
        self._speed_label.set_width_chars(5)
        self._speed_label.set_halign(Gtk.Align.END)
        speed_row.pack_start(self._speed_label, False, False, 0)

        vbox.pack_start(speed_row, False, False, 0)

        # Cost estimate
        self._cost_label = self._styled_label(
            "", b"label { color: #505060; font-size: 10px; "
            b"font-family: 'Inter', 'Ubuntu', sans-serif; }",
        )
        self._update_cost_label(config.speed)
        self._cost_label.set_halign(Gtk.Align.START)
        vbox.pack_start(self._cost_label, False, False, 0)

        # ─── Separator ───
        vbox.pack_start(Gtk.Separator(), False, False, 2)

        # ─── Overlay Position ───
        pos_header = self._section_label("OVERLAY POSITION")
        vbox.pack_start(pos_header, False, False, 0)

        self._position_combo = Gtk.ComboBoxText()
        for name in _PRESET_NAMES:
            self._position_combo.append_text(name)
        self._position_combo.set_active(1)  # Top Center
        self._position_combo.connect("changed", self._on_position_combo_changed)
        vbox.pack_start(self._position_combo, False, False, 0)

        # ─── Separator ───
        vbox.pack_start(Gtk.Separator(), False, False, 2)

        # ─── Info grid ───
        info_grid = Gtk.Grid()
        info_grid.set_row_spacing(6)
        info_grid.set_column_spacing(16)

        val_css = (b"label { color: #e0e0e8; font-size: 12px; font-weight: 600; "
                   b"font-family: 'JetBrains Mono', 'Ubuntu Mono', monospace; }")

        info_grid.attach(self._section_label("HOTKEY"), 0, 0, 1, 1)
        # Build display: split on '+', strip angle brackets from modifiers,
        # but keep literal '<' / '>' as-is for the ISO key.
        # Handle auto-mode display like "<ctrl>+<shift>+z / <"
        _hk_raw = config.hotkey
        # Split off alternate trigger after " / " if present
        _hk_main, *_hk_alts = _hk_raw.split(" / ")
        _hk_parts = []
        for _p in _hk_main.split("+"):
            _p = _p.strip()
            if not _p:
                continue
            _inner = _p.strip("<>")
            if _inner and _inner.lower() in ("ctrl", "shift", "alt", "super", "meta"):
                _hk_parts.append(_inner.title())
            else:
                _hk_parts.append(_p.upper() if len(_p) == 1 and _p.isalpha() else _p)
        # Append alternate keys
        for alt in _hk_alts:
            alt = alt.strip()
            if alt:
                _hk_parts[-1] += f" / {alt}"
        hotkey_display = " + ".join(_hk_parts)
        hotkey_val = self._styled_label(hotkey_display, val_css)
        hotkey_val.set_halign(Gtk.Align.START)
        info_grid.attach(hotkey_val, 1, 0, 1, 1)

        info_grid.attach(self._section_label("LANGUAGE"), 0, 1, 1, 1)
        lang_val = self._styled_label(", ".join(config.language_codes), val_css)
        lang_val.set_halign(Gtk.Align.START)
        info_grid.attach(lang_val, 1, 1, 1, 1)

        vbox.pack_start(info_grid, False, False, 0)

        hint = self._styled_label(
            "Edit .env to change hotkey or language",
            b"label { color: #505060; font-size: 10px; "
            b"font-family: 'Inter', 'Ubuntu', sans-serif; }",
        )
        hint.set_halign(Gtk.Align.START)
        vbox.pack_start(hint, False, False, 0)

        # ─── Separator ───
        vbox.pack_start(Gtk.Separator(), False, False, 2)

        # ─── Recordings button ───
        open_btn = Gtk.Button(label="Open Recordings")
        self._apply_widget_css(open_btn, b"""
            button { background-color: #1e1e28; color: #909098;
                     border: 1px solid #2a2a35; border-radius: 4px;
                     padding: 6px 14px; font-size: 11px; }
            button:hover { background-color: #2a2a35; color: #c0c0c8; }
        """)
        open_btn.connect("clicked", self._on_open_recordings)
        vbox.pack_start(open_btn, False, False, 0)

        self._window.add(vbox)
        logger.info("Settings window created")

    # ──── Widget helpers ────

    def _styled_label(self, text: str, css: bytes,
                      use_markup: bool = False) -> Gtk.Label:
        """Create a label with widget-scoped CSS."""
        label = Gtk.Label()
        if use_markup:
            label.set_markup(text)
        else:
            label.set_text(text)
        self._apply_widget_css(label, css)
        return label

    def _section_label(self, text: str) -> Gtk.Label:
        lbl = self._styled_label(text, b"""
            label { color: #707080; font-size: 11px; font-weight: 600;
                    letter-spacing: 1px;
                    font-family: 'Inter', 'Ubuntu', sans-serif; }
        """)
        lbl.set_halign(Gtk.Align.START)
        return lbl

    # ──── Callbacks ────

    def _on_speed_changed(self, scale: Gtk.Scale) -> None:
        """Handle speed slider change."""
        value = round(scale.get_value(), 2)

        # Update in-memory immediately
        config = get_config()
        config.speed = value

        if self._speed_label:
            self._speed_label.set_text(f"{value:.1f}x")

        self._update_cost_label(value)

        # Debounce: persist to disk after 500ms
        if self._speed_save_timer:
            GLib.source_remove(self._speed_save_timer)
        self._speed_save_timer = GLib.timeout_add(500, self._save_speed, value)

    def _save_speed(self, value: float) -> bool:
        update_speed(value)
        self._speed_save_timer = None
        return False

    def _on_position_combo_changed(self, combo: Gtk.ComboBoxText) -> None:
        name = combo.get_active_text()
        if not name:
            return
        x, y = _compute_preset_position(name)
        logger.info(f"Overlay position: {name} ({x}, {y})")
        if self._on_position_changed:
            self._on_position_changed(x, y)

    def _update_cost_label(self, speed: float) -> None:
        base_cost = 0.016
        effective_cost = base_cost / speed
        if self._cost_label:
            self._cost_label.set_text(
                f"~${effective_cost:.4f}/min (base ${base_cost}/min)"
            )

    def _on_open_recordings(self, _button) -> None:
        config = get_config()
        try:
            subprocess.Popen(["xdg-open", str(config.recordings_dir)])
        except Exception as e:
            logger.error(f"Failed to open recordings folder: {e}")

    def _on_close(self, _window, _event) -> bool:
        self._window.hide()
        self._visible = False
        return True

    def destroy(self) -> None:
        if self._speed_save_timer:
            GLib.source_remove(self._speed_save_timer)
            self._speed_save_timer = None
        if self._window:
            self._window.destroy()
            self._window = None
        self._visible = False
