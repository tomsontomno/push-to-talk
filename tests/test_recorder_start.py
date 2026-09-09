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
