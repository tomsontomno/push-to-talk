"""The archive side of a multi-turn Ask conversation.

A single answer is already archived per recording. Once an exchange gets a
follow-up it is a conversation, which is a different object with different rules
— one document rewritten in full, outside the per-recording tree, readable
without a JSON tool. What goes on the wire is covered in ``test_ask.py``.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import replace
from typing import ClassVar

import pytest

from pushtotalk import archive
from pushtotalk.settings import Settings


class TestConversationArchive:
    @pytest.fixture
    def settings(self, tmp_path):
        """Real settings pointed at a throwaway archive."""
        base = Settings()
        return replace(
            base,
            storage=replace(
                base.storage,
                recordings_dir=tmp_path / "recordings",
                transcripts_dir=tmp_path / "transcripts",
            ),
        )

    STARTED = dt.datetime(2026, 7, 27, 12, 0)

    TURNS: ClassVar[list[tuple[str, str]]] = [
        ("what is a monad", "a wrapper with bind"),
        ("and in Python?", "there is no built-in one"),
    ]

    def test_a_conversation_is_written_with_every_turn(self, settings):
        path = archive.archive_conversation(
            "chat_20260727_120000_000001", self.TURNS, settings,
            started=self.STARTED,
            model="gemini-flash-lite-latest",
        )
        assert path is not None and path.is_file()
        document = json.loads(path.read_text())
        assert document["turn_count"] == 2
        assert [turn["question"] for turn in document["turns"]] == [
            "what is a monad", "and in Python?",
        ]

    def test_a_later_turn_rewrites_the_same_document(self, settings):
        started = self.STARTED
        first = archive.archive_conversation(
            "chat_x", self.TURNS[:1], settings, started=started, model="m"
        )
        second = archive.archive_conversation(
            "chat_x", self.TURNS, settings, started=started, model="m"
        )
        assert first == second
        assert len(archive.recent_conversations(settings)) == 1
        assert json.loads(second.read_text())["turn_count"] == 2

    def test_the_document_carries_readable_text_too(self, settings):
        path = archive.archive_conversation(
            "chat_y", self.TURNS, settings,
            started=self.STARTED, model="m",
        )
        transcript = json.loads(path.read_text())["transcript"]
        assert transcript.startswith("You: what is a monad")
        assert "AI: a wrapper with bind" in transcript
        assert "You: and in Python?" in transcript

    def test_conversations_live_beside_the_transcripts_not_inside_them(
        self, settings
    ):
        """The year/month tree holds one document per recording. This is not one."""
        path = archive.archive_conversation(
            "chat_z", self.TURNS, settings,
            started=self.STARTED, model="m",
        )
        assert settings.storage.transcripts_dir not in path.parents
        assert path.parent.name == archive.CONVERSATIONS_DIR_NAME

    def test_nothing_is_written_when_archiving_is_off(self, settings):
        off = replace(
            settings,
            storage=replace(settings.storage, archive_transcripts=False),
        )
        assert archive.archive_conversation(
            "chat_off", self.TURNS, off,
            started=self.STARTED, model="m",
        ) is None
        assert not archive.conversations_dir(off).exists()

    @pytest.mark.parametrize("bad", ["", "..", ".", "../escape", "a/b"])
    def test_an_id_that_could_escape_the_directory_is_refused(
        self, settings, bad
    ):
        assert archive.archive_conversation(
            bad, self.TURNS, settings,
            started=self.STARTED, model="m",
        ) is None

    def test_no_turns_writes_nothing(self, settings):
        assert archive.archive_conversation(
            "chat_empty", [], settings,
            started=self.STARTED, model="m",
        ) is None


class TestPlainTextFormat:
    def test_turns_are_labelled_and_separated(self):
        text = archive.format_conversation(
            [("q one", "a one"), ("q two", "a two")]
        )
        assert text == (
            "You: q one\n\nAI: a one\n\n"
            "You: q two\n\nAI: a two\n"
        )

    def test_labels_can_be_changed(self):
        text = archive.format_conversation([("f", "g")], you="DU", them="KI")
        assert text == "DU: f\n\nKI: g\n"

    def test_an_empty_conversation_is_empty_not_a_stray_newline(self):
        assert archive.format_conversation([]) == ""


class TestConcurrentDocumentWrites:
    """A conversation document is rewritten in full after every turn.

    With a temp name derived from the PID alone, two writers share one path:
    the second truncates the inode the first already fsynced, and a reader can
    observe a zero-byte document where a good one used to be.
    """

    @pytest.fixture
    def settings(self, tmp_path):
        base = Settings()
        return replace(
            base,
            storage=replace(
                base.storage,
                recordings_dir=tmp_path / "recordings",
                transcripts_dir=tmp_path / "transcripts",
            ),
        )

    def test_a_reader_never_sees_a_truncated_document(self, settings, tmp_path):
        import json as _json
        import threading

        target = archive.conversations_dir(settings)
        target.mkdir(parents=True, exist_ok=True)
        document = target / "chat_busy.json"
        payloads = [
            _json.dumps({"turn": n, "pad": "x" * 4000}) + "\n"
            for n in range(40)
        ]
        observed: list[int] = []
        stop = threading.Event()

        def writer(offset: int) -> None:
            for n in range(40):
                archive._write_atomic(document, payloads[(n + offset) % 40])

        def reader() -> None:
            while not stop.is_set():
                try:
                    observed.append(len(document.read_bytes()))
                except FileNotFoundError:
                    continue

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
        watcher = threading.Thread(target=reader, daemon=True)
        watcher.start()
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        stop.set()
        watcher.join(2.0)

        assert observed, "the reader never managed to open the document"
        assert 0 not in observed, "a zero-byte document was published"
        # Whatever won the last rename must still be a complete document.
        assert _json.loads(document.read_text())["pad"] == "x" * 4000

    def test_no_temp_files_are_left_behind(self, settings):
        import threading

        target = archive.conversations_dir(settings)
        target.mkdir(parents=True, exist_ok=True)
        document = target / "chat_tidy.json"
        threads = [
            threading.Thread(
                target=lambda: [
                    archive._write_atomic(document, '{"n": 1}\n')
                    for _ in range(20)
                ]
            )
            for _ in range(4)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert list(target.glob("*.tmp")) == []
