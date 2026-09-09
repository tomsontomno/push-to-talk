"""Edits made in the settings window must reach the disk — all of them.

The window writes through one shared debounce timer, so these are tests about
*not losing* a change: two controls touched in quick succession, and a window
torn down while a save is still queued.

Needs a display, so the whole module skips without one.
"""

from __future__ import annotations

import os

import pytest

gi = pytest.importorskip("gi")
gi.require_version("Gtk", "3.0")
from gi.repository import GLib, Gtk

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    pytest.skip("no display available", allow_module_level=True)
if not Gtk.init_check(None)[0]:
    pytest.skip("GTK could not open a display", allow_module_level=True)

from pushtotalk import settings as settings_module
from pushtotalk.settings_window import SettingsWindow


@pytest.fixture
def window(monkeypatch):
    """A window whose saves are captured instead of written."""
    committed: list[dict] = []

    def fake_update(**sections):
        committed.append(sections)
        return settings_module.get()

    monkeypatch.setattr(settings_module, "update", fake_update)
    instance = SettingsWindow(on_changed=lambda s: None, on_retranscribe=lambda: True)
    instance.committed = committed
    return instance


def pump(ms: int = 700) -> None:
    """Let the debounce timer fire."""
    deadline = GLib.get_monotonic_time() + ms * 1000
    while GLib.get_monotonic_time() < deadline:
        while Gtk.events_pending():
            Gtk.main_iteration_do(False)


class TestDebouncedEditsAreNotLost:
    def test_two_edits_in_the_same_window_both_survive(self, window):
        """One shared timer used to cancel the first edit outright."""
        window._edit_debounced("ask", max_tokens=4096)
        window._edit_debounced("ask", temperature=0.2)
        pump()

        assert window.committed, "nothing was saved at all"
        ask = window.committed[-1]["ask"]
        assert ask.max_tokens == 4096
        assert ask.temperature == pytest.approx(0.2)

    def test_edits_to_different_sections_both_survive(self, window):
        window._edit_debounced("ask", max_tokens=2048)
        window._edit_debounced("speed", speed=1.75)
        pump()

        assert len(window.committed) == 1, "should be one merged save"
        saved = window.committed[-1]
        assert set(saved) == {"ask", "speed"}
        assert saved["ask"].max_tokens == 2048
        assert saved["speed"].speed == pytest.approx(1.75)

    def test_destroy_flushes_instead_of_discarding(self, window):
        """Quitting within the debounce window must not throw the edit away."""
        window._edit_debounced("ask", max_tokens=1024)
        window.destroy()

        assert window.committed, "the queued edit was discarded on destroy"
        assert window.committed[-1]["ask"].max_tokens == 1024

    def test_a_flushed_queue_is_not_written_twice(self, window):
        window._edit_debounced("ask", max_tokens=1024)
        window.destroy()
        before = len(window.committed)
        pump()
        assert len(window.committed) == before


class TestEditableComboDoesNotSaveEveryKeystroke:
    def test_typing_a_region_saves_once(self, window):
        seen: list[str] = []
        combo = Gtk.ComboBoxText.new_with_entry()
        handler = seen.append
        for partial in ("a", "as", "asi", "asia", "asia-southeast1"):
            window._debounce_choice(combo, handler, partial)
        pump()
        assert seen == ["asia-southeast1"], (
            f"expected one save of the finished value, got {seen}"
        )
