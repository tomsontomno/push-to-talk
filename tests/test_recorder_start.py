"""Catching the first word, and not clipping the last one.

Two separate losses the user reported. At the start, the microphone is deaf
until `stream.start()` runs, and creating a PortAudio stream costs 24 ms idle
but up to 150 ms under load — measured — which is speech already spoken. At the
end, nobody releases the key on the final syllable, and the press still has to
travel through evdev and the GTK loop before anything happens.
"""

from __future__ import annotations

import sys
import types

import pytest


def _stub_sounddevice() -> None:
    """Let ``recorder`` import without an audio server (see test_audio_integrity)."""
    if "sounddevice" in sys.modules:
        return
    try:
        import sounddevice  # noqa: F401
    except Exception:
        stub = types.ModuleType("sounddevice")
        stub.PortAudioError = type("PortAudioError", (Exception,), {})
        stub.InputStream = object
        stub.query_devices = lambda *a, **kw: []
        sys.modules["sounddevice"] = stub


_stub_sounddevice()

from pushtotalk import recorder as recorder_module
from pushtotalk.recorder import Recorder
from pushtotalk.settings import Settings


class FakeStream:
    """A PortAudio stream that records what was asked of it."""

    def __init__(self):
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def close(self):
        self.closed = True


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    from dataclasses import replace

    base = Settings()
    settings = replace(
        base, storage=replace(base.storage, recordings_dir=tmp_path / "rec")
    )
    instance = Recorder(settings)
    created = []

    def fake_open(self, device, rate):
        stream = FakeStream()
        created.append(stream)
        return stream, 16000

    monkeypatch.setattr(Recorder, "_open_stream", fake_open)
    monkeypatch.setattr(recorder_module, "_resolve_input_device", lambda name: None)
    instance.created = created
    return instance


class TestPreArming:
    def test_prearm_creates_a_stream_without_starting_it(self, recorder):
        """The microphone must stay idle until a recording actually begins."""
        assert recorder.prearm() is True
        assert len(recorder.created) == 1
        assert recorder.created[0].started is False

    def test_start_reuses_the_armed_stream(self, recorder):
        recorder.prearm()
        recorder.start()
        assert len(recorder.created) == 1, "start() built a second stream"
        assert recorder.created[0].started is True
        recorder.stop()

    def test_without_prearming_start_still_works(self, recorder):
        recorder.start()
        assert len(recorder.created) == 1
        assert recorder.created[0].started is True
        recorder.stop()

    def test_prearm_twice_creates_one_stream(self, recorder):
        recorder.prearm()
        recorder.prearm()
        assert len(recorder.created) == 1

    def test_a_changed_microphone_discards_the_armed_stream(self, recorder):
        from dataclasses import replace

        recorder.prearm()
        first = recorder.created[0]
        recorder._settings = replace(
            recorder._settings,
            audio=replace(recorder._settings.audio, input_device="andere"),
        )
        recorder.prearm()
        assert first.closed is True, "the stale stream was left open"
        assert len(recorder.created) == 2

    def test_prearm_during_a_recording_changes_nothing(self, recorder):
        recorder.start()
        before = len(recorder.created)
        recorder.prearm()
        assert len(recorder.created) == before
        recorder.stop()


class TestStopTail:
    """The stop key must not cut the sentence off where it was pressed."""

    def test_the_tail_is_on_by_default(self):
        assert Settings().audio.tail_seconds == 0.5

    def test_it_can_be_switched_off(self):
        settings, notes = Settings.from_dict({"audio": {"tail_seconds": 0}})
        assert settings.audio.tail_seconds == 0.0
        assert not notes

    def test_an_absurd_tail_is_clamped(self):
        settings, notes = Settings.from_dict({"audio": {"tail_seconds": 30}})
        assert settings.audio.tail_seconds == 3.0
        assert any("tail_seconds" in note for note in notes)


class TestTheTailIsInvisible:
    """The stop key must look instant even though the microphone runs on.

    Delaying the whole stop made the overlay sit on the running clock for half
    a second after the press, which reads as lag the app just introduced. The
    display has to switch at once while the tail is still being captured.
    """

    def _app(self, monkeypatch):
        import threading

        from pushtotalk.app import ACTION_TRANSCRIBE, App

        application = App.__new__(App)
        application._settings = Settings()
        application._lock = threading.Lock()
        application._recording_action = ACTION_TRANSCRIBE
        application._stop_pending = False
        application._overlay = None
        application._tray = None
        application.shown = []
        application.stopped = []
        monkeypatch.setattr(App, "_stop_tick", lambda self: None)
        monkeypatch.setattr(
            App, "_stop_recording", lambda self: self.stopped.append(1)
        )
        return application

    def test_the_display_switches_before_the_audio_stops(self, monkeypatch):
        from pushtotalk import app as app_module
        from pushtotalk.app import App

        application = self._app(monkeypatch)
        scheduled = []
        monkeypatch.setattr(
            app_module.GLib, "timeout_add",
            lambda ms, fn: scheduled.append((ms, fn)),
        )
        monkeypatch.setattr(
            App, "_show_stopping", lambda self: self.shown.append(1)
        )

        application._begin_stop()

        assert application.shown == [1], "the display did not react at once"
        assert application.stopped == [], "the audio was cut immediately"
        assert scheduled and scheduled[0][0] == 500

    def test_the_recording_really_stops_after_the_tail(self, monkeypatch):
        from pushtotalk import app as app_module
        from pushtotalk.app import App

        application = self._app(monkeypatch)
        monkeypatch.setattr(
            App, "_show_stopping", lambda self: self.shown.append(1)
        )
        monkeypatch.setattr(app_module.GLib, "idle_add", lambda fn, *a: None)
        fired = []
        monkeypatch.setattr(
            app_module.GLib, "timeout_add",
            lambda ms, fn: fired.append(fn),
        )
        application._begin_stop()
        fired[0]()

        assert application.stopped == [1]
        assert application._stop_pending is False

    def test_a_second_press_during_the_tail_is_ignored(self, monkeypatch):
        from pushtotalk import app as app_module
        from pushtotalk.app import App

        application = self._app(monkeypatch)
        monkeypatch.setattr(
            App, "_show_stopping", lambda self: self.shown.append(1)
        )
        scheduled = []
        monkeypatch.setattr(
            app_module.GLib, "timeout_add",
            lambda ms, fn: scheduled.append(fn),
        )
        application._begin_stop()
        application._begin_stop()

        assert len(scheduled) == 1, "a second stop was scheduled"
        assert application.shown == [1]

    def test_with_the_tail_off_the_stop_is_immediate(self, monkeypatch):
        from dataclasses import replace

        from pushtotalk.app import App

        application = self._app(monkeypatch)
        application._settings = replace(
            application._settings,
            audio=replace(application._settings.audio, tail_seconds=0.0),
        )
        monkeypatch.setattr(
            App, "_show_stopping", lambda self: self.shown.append(1)
        )
        application._begin_stop()
        assert application.stopped == [1]
