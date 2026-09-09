"""Getting a transcript back without paying for it twice.

Re-transcribing to recover a result you already had costs a request, several
seconds, and returns slightly different text each time. The archive already has
it, so this reads the newest entry back.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from pushtotalk import archive
from pushtotalk.settings import Settings


@pytest.fixture
def settings(tmp_path):
    base = Settings()
    return replace(
        base,
        storage=replace(
            base.storage,
            recordings_dir=tmp_path / "recordings",
            transcripts_dir=tmp_path / "transcripts",
        ),
    )


def write_index(settings, entries):
    directory = settings.storage.transcripts_dir
    directory.mkdir(parents=True, exist_ok=True)
    (directory / archive.INDEX_NAME).write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries),
        encoding="utf-8",
    )


class TestLastTranscript:
    def test_it_returns_the_newest_entry(self, settings):
        write_index(settings, [
            {"timestamp": "2026-09-09T08:00:00", "text": "älter", "word_count": 1},
            {"timestamp": "2026-09-09T09:00:00", "text": "neuer", "word_count": 1},
        ])
        assert archive.last_transcript(settings)["text"] == "neuer"

    def test_an_empty_entry_is_skipped(self, settings):
        """An empty result is archived too; copying it back would be useless."""
        write_index(settings, [
            {"timestamp": "2026-09-09T08:00:00", "text": "echter Text"},
            {"timestamp": "2026-09-09T09:00:00", "text": "   "},
        ])
        assert archive.last_transcript(settings)["text"] == "echter Text"

    def test_a_malformed_line_does_not_hide_the_rest(self, settings):
        directory = settings.storage.transcripts_dir
        directory.mkdir(parents=True, exist_ok=True)
        (directory / archive.INDEX_NAME).write_text(
            json.dumps({"timestamp": "2026-09-09T08:00:00", "text": "gut"}) + "\n"
            + "{kaputt\n",
            encoding="utf-8",
        )
        assert archive.last_transcript(settings)["text"] == "gut"

    def test_no_index_is_not_an_error(self, settings):
        assert archive.last_transcript(settings) is None

    def test_an_index_of_only_empties_returns_nothing(self, settings):
        write_index(settings, [{"timestamp": "2026-09-09T08:00:00", "text": ""}])
        assert archive.last_transcript(settings) is None

    def test_archiving_switched_off_returns_nothing(self, settings):
        write_index(settings, [{"timestamp": "2026-09-09T08:00:00", "text": "da"}])
        off = replace(
            settings,
            storage=replace(settings.storage, archive_transcripts=False),
        )
        assert archive.last_transcript(off) is None

    def test_it_does_not_read_every_document(self, settings, monkeypatch):
        """The index is the fast path; a year/month walk would not scale."""
        write_index(settings, [{"timestamp": "2026-09-09T08:00:00", "text": "da"}])
        walked = []
        real_glob = type(settings.storage.transcripts_dir).glob
        monkeypatch.setattr(
            type(settings.storage.transcripts_dir), "glob",
            lambda self, pattern: walked.append(pattern) or real_glob(self, pattern),
        )
        archive.last_transcript(settings)
        assert walked == [], f"unerwarteter Verzeichnis-Scan: {walked}"
