"""Overlay geometry.

Only the parts that need no display are tested here — the line-count decision
and the position arithmetic. Those are where the off-screen bug lived: an
unbounded message stretched the pill past the edge of the work area.
"""

from __future__ import annotations

import pytest

from pushtotalk import overlay


class TestLineCount:
    def test_a_short_message_gets_one_line(self):
        assert overlay._lines_for("Nothing said") == 1

    def test_a_long_message_is_bounded(self):
        long = (
            "google: empty result / google: empty result / deepgram: empty "
            "result / google: 503 Service Unavailable retrying in 4s"
        )
        assert overlay._lines_for(long) == overlay._MESSAGE_LINES

    def test_the_bound_is_small(self):
        """A status pill that grows without limit is the bug being prevented."""
        assert overlay._MESSAGE_LINES <= 3

    def test_anything_is_bounded(self):
        assert overlay._lines_for("x" * 10_000) == overlay._MESSAGE_LINES


class TestPositions:
    """``compute_position`` needs a display; skip cleanly when there is none."""

    @pytest.fixture(autouse=True)
    def display(self):
        gi = pytest.importorskip("gi")
        gi.require_version("Gdk", "3.0")
        from gi.repository import Gdk

        if Gdk.Display.get_default() is None:
            pytest.skip("no display available")
        monitor = (
            Gdk.Display.get_default().get_primary_monitor()
            or Gdk.Display.get_default().get_monitor(0)
        )
        if monitor is None:
            pytest.skip("no monitor available")
        return monitor.get_workarea()

    @pytest.mark.parametrize("preset", [
        "Top Left", "Top Center", "Top Right",
        "Bottom Left", "Bottom Center", "Bottom Right",
    ])
    def test_a_normal_pill_lands_inside_the_work_area(self, display, preset):
        width, height = 380, 64
        x, y = overlay.compute_position(preset, width, height)
        assert x >= display.x
        assert y >= display.y
        assert x + width <= display.x + display.width
        assert y + height <= display.y + display.height

    def test_an_absurdly_wide_pill_still_starts_on_screen(self, display):
        """Even if the size were wrong, the origin must stay visible."""
        x, y = overlay.compute_position("Top Right", 10_000, 64)
        assert x >= display.x
        assert y >= display.y

    def test_an_unknown_preset_falls_back_to_the_top_centre(self, display):
        assert overlay.compute_position("Nowhere", 380, 64) == (
            overlay.compute_position("Top Center", 380, 64)
        )

    def test_the_width_cap_is_a_fraction_of_the_screen(self, display):
        assert overlay._max_width() <= display.width
        assert overlay._max_width() >= overlay._MIN_WIDTH


class TestDeadAirAlarmVisibility:
    """The alarm is allowed to show the pill even when the overlay is off.

    That makes clearing it the only moment where the pill must be taken back
    down explicitly: every other hide path is gated on the overlay being
    enabled, so a pill left up here stays up for the rest of the session.
    """

    def _overlay(self):
        from pushtotalk.overlay import Overlay

        instance = Overlay.__new__(Overlay)
        instance._alarm = False
        instance._alarm_bright = False
        instance._alarm_timer = None
        instance._visible = False
        instance._visible_before_alarm = False
        instance.rendered = 0
        instance.hidden = 0
        instance._render = lambda: setattr(
            instance, "rendered", instance.rendered + 1
        ) or setattr(instance, "_visible", True)
        instance.hide = lambda: setattr(
            instance, "hidden", instance.hidden + 1
        ) or setattr(instance, "_visible", False)
        instance._cancel_hide = lambda: None
        instance._stop_alarm_timer = lambda: None
        return instance

    def test_a_pill_the_alarm_raised_is_taken_back_down(self):
        overlay = self._overlay()
        assert overlay._visible is False

        overlay.set_alarm(True)
        assert overlay._visible is True, "the alarm should force the pill up"

        overlay.set_alarm(False)
        assert overlay._visible is False, "the pill must not survive the alarm"
        assert overlay.hidden == 1

    def test_a_pill_that_was_already_up_stays_up(self):
        """With the overlay enabled, clearing the alarm must not hide it."""
        overlay = self._overlay()
        overlay._visible = True

        overlay.set_alarm(True)
        overlay.set_alarm(False)

        assert overlay._visible is True
        assert overlay.hidden == 0

    def test_clearing_an_alarm_that_is_not_on_does_nothing(self):
        overlay = self._overlay()
        overlay.set_alarm(False)
        assert overlay.hidden == 0
        assert overlay.rendered == 0


class TestSuccessPulse:
    """The confirmation has to be noticed, and has to stop noticing itself."""

    def _overlay(self):
        from pushtotalk.overlay import Overlay, State

        instance = Overlay.__new__(Overlay)
        instance._alarm = False
        instance._alarm_bright = False
        instance._alarm_timer = None
        instance._visible = False
        instance._visible_before_alarm = False
        instance._show_level = False
        instance._state = State.HIDDEN
        instance._success_bright = False
        instance._success_timer = None
        instance._hide_timer = None
        instance.renders = 0
        instance._render = lambda: setattr(
            instance, "renders", instance.renders + 1
        )
        instance._restart_hide = lambda ms: setattr(instance, "hide_ms", ms)
        instance._cancel_hide = lambda: None
        instance._start_success_pulse = lambda: setattr(
            instance, "_success_timer", 1
        )
        instance._stop_success_pulse = lambda: setattr(
            instance, "_success_timer", None
        )
        return instance

    def test_it_starts_bright(self):
        overlay = self._overlay()
        overlay.flash_success(3000)
        assert overlay._success_bright is True
        assert overlay.hide_ms == 3000

    def test_the_duration_is_whatever_the_caller_asks_for(self):
        overlay = self._overlay()
        overlay.flash_success(5000)
        assert overlay.hide_ms == 5000

    def test_each_tick_alternates_the_phase(self):
        from pushtotalk.overlay import State

        overlay = self._overlay()
        overlay._state = State.SUCCESS
        overlay._success_bright = True

        phases = []
        for _ in range(4):
            assert overlay._pulse_success() is True, "should keep pulsing"
            phases.append(overlay._success_bright)
        assert phases == [False, True, False, True]

    def test_it_stops_once_the_state_moves_on(self):
        from pushtotalk.overlay import State

        overlay = self._overlay()
        overlay._state = State.RECORDING
        overlay._success_timer = 1

        assert overlay._pulse_success() is False, "should stop"
        assert overlay._success_timer is None

    def test_the_alarm_stops_the_pulse(self):
        """A dead microphone matters more than a finished transcript."""
        from pushtotalk.overlay import State

        overlay = self._overlay()
        overlay._state = State.SUCCESS
        overlay._alarm = True

        assert overlay._pulse_success() is False

    def test_the_alarm_refuses_the_flash_outright(self):
        overlay = self._overlay()
        overlay._alarm = True
        overlay.flash_success(3000)
        assert not hasattr(overlay, "hide_ms")
