"""The double-press window that turns a dictation into a question.

The design claim being tested is that a deliberate double tap and a cancelled
accidental start live on different timescales, so one key can mean both without
ambiguity. These tests pin that boundary down.
"""

from __future__ import annotations

import time
from dataclasses import replace

import pytest

from pushtotalk import app as app_module
from pushtotalk import settings as settings_module


@pytest.fixture
def controller():
    """An App with no components started — only the timing logic is exercised."""
    instance = app_module.App.__new__(app_module.App)
    instance._settings = settings_module.Settings()
    instance._double_press_used = False
    instance._started_at = time.monotonic()
    return instance


def with_window(controller, milliseconds: int):
    """Set the double-press window on the controller's settings."""
    controller._settings = replace(
        controller._settings,
        hotkeys=replace(
            controller._settings.hotkeys, ask_double_press_ms=milliseconds
        ),
    )


class TestWindow:
    def test_a_press_inside_the_window_counts(self, controller):
        with_window(controller, 450)
        controller._started_at = time.monotonic() - 0.20
        assert controller._within_double_press()

    def test_a_press_after_the_window_does_not(self, controller):
        with_window(controller, 450)
        controller._started_at = time.monotonic() - 0.80
        assert not controller._within_double_press()

    def test_a_cancel_is_far_outside_the_window(self, controller):
        """Noticing an accidental start and pressing again takes ~1s or more."""
        with_window(controller, 450)
        controller._started_at = time.monotonic() - 1.5
        assert not controller._within_double_press()

    def test_the_boundary_is_the_configured_value(self, controller):
        with_window(controller, 450)
        controller._started_at = time.monotonic() - 0.44
        assert controller._within_double_press()
        controller._started_at = time.monotonic() - 0.46
        assert not controller._within_double_press()

    def test_zero_disables_it(self, controller):
        with_window(controller, 0)
        controller._started_at = time.monotonic()
        assert not controller._within_double_press()

    def test_it_can_only_be_used_once(self, controller):
        """A third press must stop the recording, not toggle the mode again."""
        with_window(controller, 450)
        controller._started_at = time.monotonic()
        assert controller._within_double_press()

        controller._double_press_used = True
        assert not controller._within_double_press()


class TestDefaults:
    def test_there_is_only_one_shortcut_by_default(self):
        hotkeys = settings_module.Settings().hotkeys
        assert hotkeys.transcribe == "auto"
        assert hotkeys.ask == ""  # no second global combination
        assert hotkeys.ask_double_press_ms > 0

    def test_the_window_is_well_clear_of_a_human_cancel(self):
        """A person reacting to their own mistake needs far longer than this."""
        assert settings_module.Settings().hotkeys.ask_double_press_ms <= 600

    def test_the_window_is_long_enough_to_double_tap(self):
        assert settings_module.Settings().hotkeys.ask_double_press_ms >= 250

    def test_a_separate_key_is_still_possible(self):
        current, notes = settings_module.Settings.from_dict(
            {"hotkeys": {"ask": "<ctrl>+<alt>+q"}}
        )
        assert current.hotkeys.ask == "<ctrl>+<alt>+q"
        assert notes == []


class TestDoctorAgreesWithTheDefaults:
    """The default configuration must not be reported as broken."""

    def test_no_ask_key_plus_double_press_is_healthy(self):
        from pushtotalk import doctor

        check = doctor.check_hotkeys()
        assert check.status is doctor.Status.OK
        assert "double press" in check.detail

    def test_a_separate_ask_key_is_also_healthy(self):
        from dataclasses import replace

        from pushtotalk import doctor

        current = settings_module.get()
        settings_module.reset_for_tests(replace(
            current,
            hotkeys=replace(current.hotkeys, ask="<ctrl>+<alt>+q"),
        ))
        check = doctor.check_hotkeys()
        assert check.status is doctor.Status.OK
        assert "Ctrl+Alt+Q" in check.detail

    def test_no_trigger_at_all_is_only_a_warning(self):
        from dataclasses import replace

        from pushtotalk import doctor

        current = settings_module.get()
        settings_module.reset_for_tests(replace(
            current,
            hotkeys=replace(current.hotkeys, ask="", ask_double_press_ms=0),
        ))
        check = doctor.check_hotkeys()
        # Dictation still works, so this must not block startup.
        assert check.status is doctor.Status.WARN

    def test_a_broken_dictate_key_does_block(self):
        from dataclasses import replace

        from pushtotalk import doctor

        current = settings_module.get()
        settings_module.reset_for_tests(replace(
            current,
            hotkeys=replace(current.hotkeys, transcribe="<ctrl>+<shift>"),
        ))
        assert doctor.check_hotkeys().status is doctor.Status.FAIL
