"""Hotkey parsing and match logic."""

from __future__ import annotations

import pytest
from evdev import ecodes

from pushtotalk import hotkey
from pushtotalk.hotkey import Binding, HotkeyError, parse


class TestParse:
    def test_auto_covers_both_keyboard_layouts(self):
        binding = parse("auto", "transcribe")
        assert binding.triggers == {ecodes.KEY_102ND, ecodes.KEY_Z}
        assert len(binding.modifiers) == 2

    def test_plain_combination(self):
        binding = parse("<ctrl>+<shift>+a", "ask")
        assert binding.triggers == {ecodes.KEY_A}
        assert binding.display == "Ctrl+Shift+A"

    def test_angle_brackets_are_optional(self):
        assert parse("ctrl+shift+q", "x").triggers == parse(
            "<ctrl>+<shift>+q", "x"
        ).triggers

    def test_iso_key_alias(self):
        assert parse("<ctrl>+<shift>+<", "x").triggers == {ecodes.KEY_102ND}

    def test_named_keys(self):
        assert parse("<ctrl>+space", "x").triggers == {ecodes.KEY_SPACE}
        assert parse("<alt>+escape", "x").triggers == {ecodes.KEY_ESC}

    def test_super_modifier(self):
        binding = parse("<super>+v", "x")
        assert len(binding.modifiers) == 1
        assert ecodes.KEY_LEFTMETA in binding.modifiers[0]

    def test_duplicate_modifiers_collapse(self):
        assert len(parse("<ctrl>+<ctrl>+a", "x").modifiers) == 1

    def test_modifier_only_is_rejected(self):
        with pytest.raises(HotkeyError, match="no usable trigger"):
            parse("<ctrl>+<shift>", "x")

    def test_unknown_key_is_rejected_with_its_name(self):
        with pytest.raises(HotkeyError, match="nonsense"):
            parse("<ctrl>+nonsense", "x")

    def test_empty_string_is_rejected(self):
        with pytest.raises(HotkeyError):
            parse("", "x")


class TestMatching:
    def test_fires_only_with_every_modifier_held(self):
        binding = parse("<ctrl>+<shift>+a", "x")
        assert not binding.matches(ecodes.KEY_A, {ecodes.KEY_LEFTCTRL})
        assert binding.matches(
            ecodes.KEY_A, {ecodes.KEY_LEFTCTRL, ecodes.KEY_LEFTSHIFT}
        )

    def test_either_side_of_the_keyboard_counts(self):
        binding = parse("<ctrl>+<shift>+a", "x")
        assert binding.matches(
            ecodes.KEY_A, {ecodes.KEY_RIGHTCTRL, ecodes.KEY_RIGHTSHIFT}
        )

    def test_other_keys_do_not_fire_it(self):
        binding = parse("<ctrl>+<shift>+a", "x")
        assert not binding.matches(
            ecodes.KEY_B, {ecodes.KEY_LEFTCTRL, ecodes.KEY_LEFTSHIFT}
        )

    def test_extra_keys_held_do_not_block_it(self):
        binding = parse("<ctrl>+<shift>+a", "x")
        assert binding.matches(
            ecodes.KEY_A,
            {ecodes.KEY_LEFTCTRL, ecodes.KEY_LEFTSHIFT, ecodes.KEY_LEFTALT},
        )

    def test_a_binding_without_modifiers_fires_bare(self):
        binding = Binding(action="x", modifiers=[], triggers={ecodes.KEY_F9})
        assert binding.matches(ecodes.KEY_F9, set())


class TestConflicts:
    def test_overlapping_bindings_are_reported(self, caplog):
        first = parse("auto", "transcribe")
        second = parse("<ctrl>+<shift>+z", "ask")
        with caplog.at_level("WARNING"):
            hotkey._warn_on_conflicts([first, second])
        assert "overlap" in caplog.text

    def test_distinct_bindings_are_silent(self, caplog):
        first = parse("auto", "transcribe")
        second = parse("<ctrl>+<shift>+a", "ask")
        with caplog.at_level("WARNING"):
            hotkey._warn_on_conflicts([first, second])
        assert "overlap" not in caplog.text


class TestListener:
    def test_start_requires_bindings(self):
        listener = hotkey.HotkeyListener(on_trigger=lambda _a: None)
        with pytest.raises(HotkeyError, match="no hotkeys"):
            listener.start([])

    def test_stop_is_safe_before_start(self):
        hotkey.HotkeyListener(on_trigger=lambda _a: None).stop()

    def test_key_events_drive_the_callback(self):
        """Press ctrl, press shift, press A — exactly one trigger."""
        fired = []
        listener = hotkey.HotkeyListener(on_trigger=fired.append)
        listener._bindings = [parse("<ctrl>+<shift>+a", "dictate")]

        listener._handle(ecodes.KEY_LEFTCTRL, 1)
        listener._handle(ecodes.KEY_LEFTSHIFT, 1)
        listener._handle(ecodes.KEY_A, 1)
        assert fired == ["dictate"]

        # Auto-repeat must not fire it again.
        listener._handle(ecodes.KEY_A, 2)
        assert fired == ["dictate"]

        # Release and press again: a second, deliberate trigger.
        listener._handle(ecodes.KEY_A, 0)
        listener._handle(ecodes.KEY_A, 1)
        assert fired == ["dictate", "dictate"]

    def test_release_clears_the_modifier(self):
        fired = []
        listener = hotkey.HotkeyListener(on_trigger=fired.append)
        listener._bindings = [parse("<ctrl>+<shift>+a", "dictate")]

        listener._handle(ecodes.KEY_LEFTCTRL, 1)
        listener._handle(ecodes.KEY_LEFTSHIFT, 1)
        listener._handle(ecodes.KEY_LEFTCTRL, 0)
        listener._handle(ecodes.KEY_A, 1)
        assert fired == []

    def test_a_failing_callback_does_not_kill_the_listener(self):
        def explode(_action):
            raise RuntimeError("handler exploded")

        listener = hotkey.HotkeyListener(on_trigger=explode)
        listener._bindings = [parse("<ctrl>+a", "dictate")]
        listener._handle(ecodes.KEY_LEFTCTRL, 1)
        listener._handle(ecodes.KEY_A, 1)  # must not raise

    def test_first_matching_binding_wins(self):
        fired = []
        listener = hotkey.HotkeyListener(on_trigger=fired.append)
        listener._bindings = [
            parse("<ctrl>+<shift>+z", "first"),
            parse("<ctrl>+<shift>+z", "second"),
        ]
        listener._handle(ecodes.KEY_LEFTCTRL, 1)
        listener._handle(ecodes.KEY_LEFTSHIFT, 1)
        listener._handle(ecodes.KEY_Z, 1)
        assert fired == ["first"]
