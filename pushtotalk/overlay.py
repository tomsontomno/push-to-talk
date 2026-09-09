"""
The small floating pill that says what the app is doing.

It shows a live input level while recording, which turns out to be the single
most reassuring thing the interface can do: a bar that moves when you speak is
proof the microphone is working, before you have spent a minute talking into a
muted input. The blinking dead-air alarm remains as the backstop for when it
stops moving entirely.

Rendered on X11 rather than natively on Wayland, deliberately. An always-on-top,
click-through, focus-refusing notification window needs window-manager hints
that GNOME's compositor does not expose to ordinary Wayland clients — there is
no `wlr-layer-shell` on Mutter. Under XWayland the hints work exactly as
intended, so that is the pragmatic and correct choice here rather than a
shortcoming. Everything else in the app is display-server agnostic.

Every method must be called on the GTK main thread. Worker threads route
through the controller, which already marshals with ``GLib.idle_add``; giving
each method a thread-safe twin would double the surface for no benefit.

Design contract:
- {P} ``initialize()`` succeeded and the caller is on the GTK main thread.
- {Q} The overlay shows exactly the state last requested. The alarm outranks
  every other state while active, because a recording that captures nothing is
  the one thing the user must not miss. Clicks always pass through to whatever
  is underneath.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum

import cairo
import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")

from gi.repository import Gdk, GLib, Gtk, Pango

from . import theme
from .settings import OVERLAY_POSITIONS

logger = logging.getLogger(__name__)

# Roughly three colour flips a second: fast enough to read as an alarm,
# slow enough not to look like a rendering fault.
_ALARM_BLINK_MS = 180
# Confirmation strobe. Same structure as the alarm — a saturated fill
# alternating with white — but faster, at the user's explicit request.
#
# 80 ms per phase is 6.25 alternations per second. Photosensitive-seizure
# guidance puts the risk band above roughly 3 Hz, so this is inside it; the
# alarm's 180 ms (~2.8 Hz) deliberately sits just below. The pill is ~200x43 px
# at a screen edge and area is what dominates that risk, so it is a small
# exposure — but it is a real one, and worth knowing before this is ever shown
# on somebody else's screen.
_SUCCESS_PULSE_MS = 80

_CORNER_RADIUS = 13
_MARGIN = 40
_MIN_WIDTH = 190
_LEVEL_BAR_HEIGHT = 3

# Vertical padding on the label, matching the stylesheet. Kept here because the
# pill's height is computed rather than measured.
_LABEL_PADDING_Y = 11

# A long message used to widen the pill until it ran off the edge of the screen.
# The label wraps at this many characters and the window is clamped to the work
# area, so the overlay stays a fixed, readable shape whatever it has to say.
_MAX_WIDTH_FRACTION = 0.42

# How wide the text may get, in characters, per kind of content.
#
# The window is not resizable, and GTK sizes such a window to its child's
# *natural* size. A wrapping label's natural width is the whole text on one
# line — which is how a long message used to stretch the pill off the edge of
# the screen. `set_max_width_chars` is what caps that natural width, and only
# then does wrapping produce a second line instead of a wider window. Setting a
# pixel size request instead does not work: natural still wins.
_CLOCK_WRAP_CHARS = 16
_MESSAGE_WRAP_CHARS = 34

# Lines the pill may grow to, per kind of content. Bounding the line count is
# what makes the height deterministic: GTK does not recompute a wrapping label's
# height-for-width synchronously when the text changes, so an unbounded label
# reports a one-line height and clips the rest. With a fixed line count and
# ellipsis the height is known up front, and anything longer is trimmed rather
# than lost off the bottom. Messages are kept short at the source anyway.
_CLOCK_LINES = 1
_MESSAGE_LINES = 2

# The level meter is smoothed so it reads as a voice envelope rather than
# flickering on every 50 ms block.
_LEVEL_ATTACK = 0.55
_LEVEL_RELEASE = 0.14


class State(Enum):
    """What the overlay is currently showing."""

    HIDDEN = "hidden"
    RECORDING = "recording"
    PROCESSING = "processing"
    SUCCESS = "success"
    ERROR = "error"


@dataclass
class _Content:
    """The text, colour and content width for the current state."""

    markup: str = ""
    fill: tuple[float, float, float] = theme.SURFACE
    alpha: float = 0.93
    # How wide the text may run before wrapping. A clock wants a compact pill;
    # a sentence wants room to wrap onto a second line.
    wrap_chars: int = _CLOCK_WRAP_CHARS
    lines: int = _CLOCK_LINES


def _lines_for(message: str) -> int:
    """How many lines a message needs, bounded by the maximum.

    Known from the character count, so the height stays deterministic while a
    short message still gets a compact pill.
    """
    if len(message) <= _MESSAGE_WRAP_CHARS:
        return 1
    return _MESSAGE_LINES


class Overlay:
    """A click-through status pill pinned above every other window."""

    def __init__(self) -> None:
        self._window: Gtk.Window | None = None
        self._label: Gtk.Label | None = None
        self._state = State.HIDDEN
        self._content = _Content()
        self._visible = False
        self._ready = False

        self._position_name = "Top Center"
        self._scale = 1.0

        self._level = 0.0
        self._show_level = False

        self._alarm = False
        self._alarm_bright = False
        # Overlay visibility as it was before the alarm forced the pill up.
        self._visible_before_alarm = False
        self._alarm_timer: int | None = None
        self._hide_timer: int | None = None
        # Confirmation pulse: which of the two greens is currently painted.
        self._success_bright = False
        self._success_timer: int | None = None

    # ── lifecycle ────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Create the window.

        Raises:
            RuntimeError: If no display is available. The controller treats the
                overlay as optional and carries on without it.
        """
        if self._ready:
            return
        if Gdk.Display.get_default() is None:
            raise RuntimeError("no display available for the overlay")

        window = Gtk.Window(type=Gtk.WindowType.TOPLEVEL)
        window.set_name(theme.OVERLAY_WINDOW)
        window.set_decorated(False)
        # Resizable so that resize() is honoured. A non-resizable window is
        # sized by GTK from the child's preferred size, and for a wrapping label
        # that height is computed against a width GTK has not settled on yet —
        # which clipped the last line of every multi-line message. The window is
        # undecorated and click-through, so nothing can actually resize it.
        window.set_resizable(True)
        window.set_keep_above(True)
        window.set_skip_taskbar_hint(True)
        window.set_skip_pager_hint(True)
        window.set_type_hint(Gdk.WindowTypeHint.NOTIFICATION)
        window.set_accept_focus(False)
        window.set_focus_on_map(False)
        window.set_app_paintable(True)

        screen = window.get_screen()
        visual = screen.get_rgba_visual() if screen else None
        if visual is not None:
            window.set_visual(visual)
        else:
            logger.warning(
                "The display has no RGBA visual; the overlay will have a "
                "square opaque background."
            )

        window.connect("draw", self._on_draw)

        label = Gtk.Label()
        label.set_use_markup(True)
        label.set_justify(Gtk.Justification.CENTER)
        # Wrapping is what turns a long message into a second line instead of a
        # wider window. The width itself comes from the size request set per
        # state in _render.
        label.set_line_wrap(True)
        window.add(label)

        self._window = window
        self._label = label
        self._ready = True
        logger.debug("Overlay ready")

    def destroy(self) -> None:
        """Tear down the window and cancel every timer."""
        self._cancel_hide()
        self._stop_alarm_timer()
        if self._window is not None:
            self._window.destroy()
            self._window = None
        self._label = None
        self._ready = False
        self._visible = False

    # ── configuration ────────────────────────────────────────────────────

    def set_position(self, preset: str) -> None:
        """Move the overlay to a named screen position."""
        if preset not in OVERLAY_POSITIONS:
            logger.warning(
                "Unknown overlay position %r; keeping the current one", preset
            )
            return
        self._position_name = preset
        if self._visible:
            self._render()

    def set_scale(self, scale: float) -> None:
        """Set the size multiplier, clamped to a usable range."""
        self._scale = min(max(scale, 0.6), 2.5)
        if self._visible:
            self._render()

    # ── states ───────────────────────────────────────────────────────────

    def show_recording(
        self, seconds: float, level: float, *, ask: bool = False
    ) -> None:
        """Show the recording pill with elapsed time and live input level.

        Args:
            seconds: Elapsed recording time.
            level: Input level in 0.0..1.0 from the recorder.
            ask: True when this recording is a question rather than dictation,
                so the two modes are never confused mid-recording.
        """
        self._level = _smooth(self._level, level)
        self._show_level = True
        tag = "ASK" if ask else "REC"
        self._state = State.RECORDING
        self._content = _Content(
            markup=(
                f'<span foreground="{theme.hex_of(theme.RECORDING)}">{tag}</span>'
                f'  <span foreground="{theme.hex_of(theme.TEXT)}">'
                f'{_clock(seconds)}</span>'
            ),
            fill=theme.SURFACE,
        )
        self._render()

    def show_processing(self, message: str = "Transcribing") -> None:
        """Show a working state with a short message."""
        self._show_level = False
        self._state = State.PROCESSING
        self._content = _Content(
            markup=(
                f'<span foreground="{theme.hex_of(theme.WORKING)}">'
                f'{GLib.markup_escape_text(message)}</span>'
            ),
            fill=theme.SURFACE,
            wrap_chars=_MESSAGE_WRAP_CHARS,
            lines=_lines_for(message),
        )
        self._render()

    def flash_success(self, duration_ms: int = 3000) -> None:
        """Pulse a green pill for ``duration_ms``, then hide.

        No text: by now the words are already on the clipboard and the tray
        carries the word count, so the overlay only has to confirm — but it has
        to confirm somewhere you will actually notice, which is why it pulses
        instead of sitting still.

        Args:
            duration_ms: How long the pulse lasts before the pill hides.
        """
        if self._alarm:
            return
        self._show_level = False
        self._state = State.SUCCESS
        self._success_bright = True
        self._content = _Content(markup="", fill=theme.SUCCESS, alpha=0.97)
        self._render()
        self._start_success_pulse()
        self._restart_hide(duration_ms)

    def _start_success_pulse(self) -> None:
        """Begin alternating the pill between the two greens."""
        self._stop_success_pulse()
        self._success_timer = GLib.timeout_add(
            _SUCCESS_PULSE_MS, self._pulse_success
        )

    def _pulse_success(self) -> bool:
        """Toggle the confirmation phase. Returns True to keep pulsing."""
        if self._state is not State.SUCCESS or self._alarm:
            self._success_timer = None
            return False
        self._success_bright = not self._success_bright
        self._render()
        return True

    def _stop_success_pulse(self) -> None:
        if self._success_timer is not None:
            GLib.source_remove(self._success_timer)
            self._success_timer = None

    def show_error(self, message: str, duration_ms: int = 5000) -> None:
        """Show an error, then hide after ``duration_ms``."""
        if self._alarm:
            return
        self._show_level = False
        self._state = State.ERROR
        self._content = _Content(
            markup=(
                f'<span foreground="{theme.hex_of(theme.RECORDING)}">'
                f'{GLib.markup_escape_text(message)}</span>'
            ),
            fill=theme.SURFACE,
            wrap_chars=_MESSAGE_WRAP_CHARS,
            lines=_lines_for(message),
        )
        self._render()
        self._restart_hide(duration_ms)

    def hide(self) -> None:
        """Hide the overlay, unless the alarm is holding it open."""
        if self._alarm:
            return
        self._cancel_hide()
        self._stop_success_pulse()
        self._state = State.HIDDEN
        self._show_level = False
        if self._window is not None:
            self._window.hide()
        self._visible = False

    # ── dead-air alarm ───────────────────────────────────────────────────

    def set_alarm(self, active: bool) -> None:
        """Turn the blinking dead-air alarm on or off.

        While on, the overlay is shown even if the user has switched it off:
        a recording that is capturing silence is worth interrupting for.
        """
        if active == self._alarm:
            return
        self._alarm = active
        if active:
            # Remember whether the pill was on screen before the alarm forced
            # it up, so clearing the alarm can put it back the way it was.
            self._visible_before_alarm = self._visible
            self._cancel_hide()
            self._alarm_bright = True
            self._render()
            if self._alarm_timer is None:
                self._alarm_timer = GLib.timeout_add(_ALARM_BLINK_MS, self._blink)
            logger.warning("Dead-air alarm on: the microphone is silent")
        else:
            self._stop_alarm_timer()
            self._alarm_bright = False
            logger.info("Dead-air alarm cleared")
            if self._visible_before_alarm:
                self._render()
            else:
                # The alarm is the one thing that shows the pill to a user who
                # switched the overlay off. Re-rendering here would repaint it
                # and leave it up permanently: every path that would later hide
                # or update it is gated on the overlay being enabled, so nothing
                # would ever take it down again.
                self.hide()

    @property
    def alarm_active(self) -> bool:
        return self._alarm

    def _blink(self) -> bool:
        """Toggle the alarm phase. Returns True to keep the timer running."""
        if not self._alarm:
            self._alarm_timer = None
            return False
        self._alarm_bright = not self._alarm_bright
        self._render()
        return True

    def _stop_alarm_timer(self) -> None:
        if self._alarm_timer is not None:
            GLib.source_remove(self._alarm_timer)
            self._alarm_timer = None

    # ── rendering ────────────────────────────────────────────────────────

    def _render(self) -> None:
        """Push the current state onto the window and force a repaint."""
        if not self._ready or self._window is None or self._label is None:
            return

        if self._alarm:
            colour = theme.WHITE if self._alarm_bright else (0.75, 0.0, 0.0)
            self._label.set_markup(
                f'<span foreground="{theme.hex_of(colour)}" weight="bold">'
                f'no sound</span>'
            )
        else:
            self._label.set_markup(self._content.markup)

        # The window is not resizable, so its size comes from what the label
        # asks for. Setting that explicitly is what bounds the pill; the label
        # also wraps, so a long message grows downwards rather than sideways.
        # Pin the text width in characters so the wrap point is fixed and the
        # pill does not twitch as the clock ticks.
        chars = self._content.wrap_chars
        self._label.set_width_chars(chars)
        self._label.set_max_width_chars(chars)
        # A fixed line count plus ellipsis makes the height predictable.
        self._label.set_lines(self._content.lines)
        self._label.set_ellipsize(Pango.EllipsizeMode.END)

        width, height = self._measure()
        if not self._visible:
            # Size and position before mapping as well as after, so the pill
            # never appears at the wrong size or at the origin for a frame.
            self._window.resize(width, height)
            self._place(width, height)
            self._window.show_all()
            self._visible = True

        self._window.resize(width, height)
        self._place(width, height)
        if not self._make_click_through():
            logger.debug("Click-through not applied yet; retrying next update")

        # GNOME's compositor caches window surfaces and can stop re-compositing
        # one after a focus change, which freezes the timer and the alarm on a
        # single frame. Forcing a synchronous redraw makes it acknowledge each
        # update; queue_draw() alone is not always enough here.
        surface = self._window.get_window()
        if surface is not None:
            surface.invalidate_rect(None, True)
            surface.process_updates(True)
        else:
            self._window.queue_draw()

    def _measure(self) -> tuple[int, int]:
        """Work out the pill's size for the current content.

        Height is asked for *at the width the pill will actually have*, which is
        the step that makes a wrapped message fit instead of losing its last
        line.

        Returns:
            ``(width, height)`` in pixels, both clamped to something sane.
        """
        if self._label is None:
            return int(_MIN_WIDTH * self._scale), int(38 * self._scale)

        natural_width = self._label.get_preferred_width()[1]
        width = min(max(natural_width, int(_MIN_WIDTH * self._scale)), _max_width())

        # One line's worth of height comes from the font; the rest is arithmetic,
        # which avoids depending on GTK having already re-laid-out the label.
        context = self._label.get_pango_context()
        metrics = context.get_metrics(self._label.get_style_context().get_font(
            Gtk.StateFlags.NORMAL
        ))
        line_height = (
            metrics.get_ascent() + metrics.get_descent()
        ) / Pango.SCALE
        height = int(line_height * self._content.lines) + 2 * _LABEL_PADDING_Y
        return width, max(height, int(38 * self._scale))

    def _place(self, width: int, height: int) -> None:
        """Move the window so a pill of this size sits fully on screen."""
        if self._window is None:
            return
        x, y = compute_position(self._position_name, width, height)
        self._window.move(x, y)
        self._window.set_keep_above(True)

    def _make_click_through(self) -> bool:
        """Give the window an empty input region so clicks pass through.

        Returns:
            True once applied. Before the window is realised there is no surface
            to shape, so the caller retries on the next update.
        """
        surface = self._window.get_window() if self._window else None
        if surface is None:
            return False
        surface.input_shape_combine_region(cairo.Region(), 0, 0)
        return True

    def _on_draw(self, widget: Gtk.Widget, context: cairo.Context) -> bool:
        """Paint the rounded background and, while recording, the level bar."""
        allocation = widget.get_allocation()
        width, height = allocation.width, allocation.height

        context.set_operator(cairo.OPERATOR_CLEAR)
        context.paint()
        context.set_operator(cairo.OPERATOR_OVER)

        if self._alarm:
            fill = theme.RECORDING if self._alarm_bright else theme.WHITE
            alpha = 0.97
        elif self._state is State.SUCCESS:
            # Green against white rather than green against green: the contrast
            # is what makes it read as a strobe instead of a breath.
            fill = theme.SUCCESS if self._success_bright else theme.WHITE
            alpha = 0.97
        else:
            fill = self._content.fill
            alpha = self._content.alpha

        _rounded_rect(context, 0, 0, width, height, _CORNER_RADIUS)
        context.set_source_rgba(*fill, alpha)
        context.fill_preserve()

        if not self._alarm:
            context.set_line_width(1.0)
            context.set_source_rgba(*theme.BORDER, 0.9)
            context.stroke()
        else:
            context.new_path()

        if self._show_level and not self._alarm:
            self._draw_level(context, width, height)

        return False  # let GTK draw the label on top

    def _draw_level(self, context: cairo.Context, width: int, height: int) -> None:
        """Draw the input-level bar along the bottom edge of the pill."""
        inset = _CORNER_RADIUS
        track = max(0, width - 2 * inset)
        if track <= 0:
            return
        y = height - _LEVEL_BAR_HEIGHT - 5

        context.set_source_rgba(*theme.BORDER, 0.85)
        _rounded_rect(context, inset, y, track, _LEVEL_BAR_HEIGHT, 1.5)
        context.fill()

        # A perceptual curve: quiet speech should still move the bar visibly.
        filled = int(track * min(1.0, self._level ** 0.45))
        if filled > 2:
            colour = theme.SUCCESS if self._level > 0.02 else theme.TEXT_FAINT
            context.set_source_rgba(*colour, 0.95)
            _rounded_rect(context, inset, y, filled, _LEVEL_BAR_HEIGHT, 1.5)
            context.fill()

    # ── hide timer ───────────────────────────────────────────────────────

    def _restart_hide(self, delay_ms: int) -> None:
        self._cancel_hide()
        self._hide_timer = GLib.timeout_add(delay_ms, self._on_hide_timeout)

    def _on_hide_timeout(self) -> bool:
        self._hide_timer = None
        if not self._alarm:
            self.hide()
        return False

    def _cancel_hide(self) -> None:
        if self._hide_timer is not None:
            GLib.source_remove(self._hide_timer)
            self._hide_timer = None


# ── helpers ──────────────────────────────────────────────────────────────


def _max_width() -> int:
    """Widest the pill may be: a fraction of the monitor's work area.

    Falls back to a conservative constant when the display cannot be queried,
    so an unknown screen still cannot produce an off-screen overlay.
    """
    display = Gdk.Display.get_default()
    if display is None:
        return 520
    monitor = display.get_primary_monitor() or display.get_monitor(0)
    if monitor is None:
        return 520
    area = monitor.get_workarea()
    return max(_MIN_WIDTH, int(area.width * _MAX_WIDTH_FRACTION))


def _smooth(previous: float, target: float) -> float:
    """Envelope-follow the input level: rise quickly, fall gently."""
    coefficient = _LEVEL_ATTACK if target > previous else _LEVEL_RELEASE
    return previous + (target - previous) * coefficient


def _clock(seconds: float) -> str:
    """Format elapsed seconds as MM:SS."""
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def _rounded_rect(context: cairo.Context, x: float, y: float,
                  width: float, height: float, radius: float) -> None:
    """Append a rounded rectangle to the current path."""
    radius = min(radius, width / 2, height / 2)
    context.new_sub_path()
    context.arc(x + width - radius, y + radius, radius, -math.pi / 2, 0)
    context.arc(x + width - radius, y + height - radius, radius, 0, math.pi / 2)
    context.arc(x + radius, y + height - radius, radius, math.pi / 2, math.pi)
    context.arc(x + radius, y + radius, radius, math.pi, 3 * math.pi / 2)
    context.close_path()


def compute_position(preset: str, width: int, height: int) -> tuple[int, int]:
    """Absolute coordinates for a named position on the primary monitor.

    Args:
        preset: One of ``settings.OVERLAY_POSITIONS``.
        width: Overlay width in pixels.
        height: Overlay height in pixels.

    Returns:
        ``(x, y)``. Falls back to the top-left corner of the primary monitor
        when the display cannot be queried, which keeps the overlay on screen
        instead of at an arbitrary offset.
    """
    display = Gdk.Display.get_default()
    if display is None:
        return _MARGIN, _MARGIN

    monitor = display.get_primary_monitor() or display.get_monitor(0)
    if monitor is None:
        return _MARGIN, _MARGIN
    area = monitor.get_workarea()

    left = area.x + _MARGIN
    right = max(left, area.x + area.width - width - _MARGIN)
    centre = max(left, area.x + (area.width - width) // 2)
    top = area.y + _MARGIN
    bottom = max(top, area.y + area.height - height - _MARGIN)

    return {
        "Top Left": (left, top),
        "Top Center": (centre, top),
        "Top Right": (right, top),
        "Bottom Left": (left, bottom),
        "Bottom Center": (centre, bottom),
        "Bottom Right": (right, bottom),
    }.get(preset, (centre, top))
