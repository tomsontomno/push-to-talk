"""The two ways a recording could be damaged on its way to disk.

Recordings are the only copy of what the user said, so both of these are
correctness tests about bytes, not about behaviour: a WAV must never end up
describing more audio than it holds, and a file this app did not write must
never be modified at all.
"""

from __future__ import annotations

import struct
import sys
import threading
import types
import wave

import numpy as np

from pushtotalk import wavio
from pushtotalk.wavio import StreamingWavWriter, repair_header


def _stub_sounddevice() -> None:
    """Let ``recorder`` be imported without an audio server.

    ``import sounddevice`` initialises PortAudio at import time, which needs a
    running PulseAudio/PipeWire. That is why the module that writes the user's
    irreplaceable audio has had no test coverage at all. Nothing here touches
    the driver — the code under test only moves bytes into a WAV — so a stub
    standing in for the three attributes ``recorder`` names is enough, and the
    real module is used whenever it can actually initialise.
    """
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

from pushtotalk.recorder import Recorder


def read_frames(path) -> int:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes()


class TestConcurrentDrain:
    """The flush thread and teardown can drain the same writer at once.

    The real interleaving is not "two threads both call drain": the first
    thread's buffer swap would win and the second would find nothing to do.
    It is that the flush thread is *already inside* a drain — swapped its
    buffer, part-way through the write — when the 5 s join expires and
    ``_teardown`` drains the audio the callback produced in the meantime.
    """

    def _recorder(self):
        recorder = Recorder.__new__(Recorder)
        recorder._pending = []
        recorder._write_failure = None
        recorder._writer_lock = threading.Lock()
        return recorder

    def _racing_writer(self, path, recorder, monkeypatch, late_blocks):
        """A writer whose first append stalls, and hands over mid-write."""
        writer = StreamingWavWriter(path, 16000)
        writer.open()
        inside = threading.Event()
        proceed = threading.Event()
        real_append = writer.append
        calls = []

        def slow_append(block):
            calls.append(1)
            if len(calls) == 1:
                # The flush thread is now committed: buffer swapped, writing.
                recorder._pending.extend(late_blocks)
                inside.set()
                proceed.wait(2.0)
            return real_append(block)

        monkeypatch.setattr(writer, "append", slow_append)
        return writer, inside, proceed

    def test_a_late_teardown_drain_does_not_corrupt_the_file(
        self, tmp_path, monkeypatch
    ):
        path = tmp_path / "recording_20260727_120000.wav"
        recorder = self._recorder()
        early = [np.full(4800, 1, dtype=np.int16)]
        late = [np.full(4800, 2, dtype=np.int16)]
        recorder._pending = list(early)
        writer, inside, proceed = self._racing_writer(
            path, recorder, monkeypatch, late
        )

        flush = threading.Thread(target=recorder._drain_to, args=(writer,))
        flush.start()
        assert inside.wait(2.0), "the flush thread never reached the write"

        # The join has expired; teardown drains what the callback added.
        teardown = threading.Thread(target=recorder._drain_to, args=(writer,))
        teardown.start()
        proceed.set()
        flush.join(5.0)
        teardown.join(5.0)
        writer.close()

        expected = sum(len(b) for b in early + late)
        assert read_frames(path) == expected, (
            "every captured sample must be in the file exactly once"
        )
        assert path.stat().st_size == 44 + expected * 2

    def test_the_header_never_promises_more_than_the_file_holds(
        self, tmp_path, monkeypatch
    ):
        """The failure that made audio unreadable: header pointing past EOF."""
        path = tmp_path / "recording_20260727_130000.wav"
        recorder = self._recorder()
        recorder._pending = [np.zeros(1600, dtype=np.int16)]
        writer, inside, proceed = self._racing_writer(
            path, recorder, monkeypatch,
            [np.zeros(1600, dtype=np.int16) for _ in range(3)],
        )

        flush = threading.Thread(target=recorder._drain_to, args=(writer,))
        flush.start()
        assert inside.wait(2.0)
        teardown = threading.Thread(target=recorder._drain_to, args=(writer,))
        teardown.start()
        proceed.set()
        flush.join(5.0)
        teardown.join(5.0)
        writer.close()

        declared = struct.unpack_from(
            "<I", path.read_bytes(), wavio._DATA_SIZE_OFFSET
        )[0]
        assert 44 + declared <= path.stat().st_size, (
            "the header claims more audio than the file contains"
        )


class TestRepairHeaderLeavesForeignFilesAlone:
    """`recordings_dir` is user-settable, so foreign WAVs really can turn up."""

    def _foreign_wav(self, path) -> bytes:
        """A valid RIFF/WAVE carrying a LIST chunk before `data`, as ffmpeg writes."""
        fmt = struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
        info = b"INFOISFT\x0e\x00\x00\x00Lavf58.76.100\x00"
        audio = b"\x01\x02" * 800
        body = (
            b"WAVE"
            + b"fmt " + fmt
            + b"LIST" + struct.pack("<I", len(info)) + info
            + b"data" + struct.pack("<I", len(audio)) + audio
        )
        payload = b"RIFF" + struct.pack("<I", len(body)) + body
        path.write_bytes(payload)
        return payload

    def test_a_wav_with_a_list_chunk_is_not_touched(self, tmp_path):
        path = tmp_path / "voice-memo.wav"
        before = self._foreign_wav(path)

        assert repair_header(path) is False
        assert path.read_bytes() == before, "a foreign WAV must be byte-identical"

    def test_it_stays_readable_afterwards(self, tmp_path):
        path = tmp_path / "voice-memo.wav"
        self._foreign_wav(path)
        repair_header(path)
        with wave.open(str(path), "rb") as handle:
            assert handle.getnframes() == 800

    def test_a_wav_this_app_wrote_is_still_repaired(self, tmp_path):
        """The guard must not cost the recovery it exists for."""
        path = tmp_path / "recording_20260727_140000.wav"
        writer = StreamingWavWriter(path, 16000)
        writer.open()
        writer.append(np.zeros(16000, dtype=np.int16))
        writer.flush()
        # Simulate a crash: rewind the declared size to zero.
        raw = bytearray(path.read_bytes())
        struct.pack_into("<I", raw, wavio._DATA_SIZE_OFFSET, 0)
        path.write_bytes(bytes(raw))

        assert repair_header(path) is True
        assert read_frames(path) == 16000
