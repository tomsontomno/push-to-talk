"""Retention.

This is the only code in the app that deletes a recording, so the tests are
mostly about what it refuses to touch.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace

from pushtotalk import storage

SR = 16000


def make_recording(directory, name: str, *, age_days: float = 0.0,
                   size: int = 4096):
    """Create a fake recording with a controlled modification time."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(b"\0" * size)
    when = time.time() - age_days * 86400
    os.utime(path, (when, when))
    return path


def make_transcript(settings, recording_name: str):
    """Archive a transcript for a recording, so retention may consider it."""
    directory = settings.storage.transcripts_dir / "2026" / "01"
    directory.mkdir(parents=True, exist_ok=True)
    stem = recording_name.replace(".wav", "")
    (directory / f"{stem}.json").write_text(
        json.dumps({"text": "hello"}), encoding="utf-8"
    )


def enabled(settings, **overrides):
    """Settings with retention switched on."""
    return replace(
        settings,
        storage=replace(settings.storage, retention_enabled=True, **overrides),
    )


class TestUsage:
    def test_counts_only_real_recordings(self, settings):
        directory = settings.storage.recordings_dir
        make_recording(directory, "recording_20260101_120000.wav", size=1000)
        make_recording(directory, "recording_20260102_120000.wav", size=2000)
        # Neither of these is ours to count.
        (directory / "current_recording.wav").write_bytes(b"\0" * 9999)
        (directory / "notes.txt").write_bytes(b"\0" * 9999)

        usage = storage.usage(settings)
        assert usage.recording_count == 2
        assert usage.recording_bytes == 3000

    def test_empty_directory(self, settings):
        usage = storage.usage(settings)
        assert usage.recording_count == 0
        assert usage.oldest_recording_days is None


class TestPlan:
    def test_disabled_by_default(self, settings):
        make_recording(
            settings.storage.recordings_dir,
            "recording_20250101_120000.wav", age_days=900,
        )
        proposal = storage.plan(settings)
        assert proposal.enabled is False
        assert proposal.count == 0

    def test_newest_recordings_are_always_protected(self, settings):
        directory = settings.storage.recordings_dir
        for index in range(5):
            name = f"recording_2025010{index}_120000.wav"
            make_recording(directory, name, age_days=900)
            make_transcript(settings, name)

        proposal = storage.plan(enabled(settings))
        # Fewer than the always-keep floor, so nothing qualifies.
        assert proposal.count == 0

    def test_old_transcribed_recordings_become_candidates(self, settings):
        directory = settings.storage.recordings_dir
        for index in range(15):
            name = f"recording_20250101_1200{index:02d}.wav"
            make_recording(directory, name, age_days=900 - index)
            make_transcript(settings, name)

        proposal = storage.plan(enabled(settings, retention_days=30))
        assert proposal.count == 5  # 15 total, 10 protected as newest
        assert all("older than" in c.reason for c in proposal.candidates)

    def test_untranscribed_recordings_are_never_candidates(self, settings):
        """The core protection: no transcript means the words exist nowhere else."""
        directory = settings.storage.recordings_dir
        for index in range(15):
            make_recording(
                directory, f"recording_20250101_1200{index:02d}.wav",
                age_days=900 - index,
            )
        # No transcripts written at all.
        proposal = storage.plan(enabled(settings, retention_days=30))
        assert proposal.count == 0
        assert proposal.protected_untranscribed == 5

    def test_recent_recordings_are_kept(self, settings):
        directory = settings.storage.recordings_dir
        for index in range(15):
            name = f"recording_20260101_1200{index:02d}.wav"
            make_recording(directory, name, age_days=1)
            make_transcript(settings, name)

        proposal = storage.plan(enabled(settings, retention_days=90))
        assert proposal.count == 0

    def test_size_limit_reclaims_the_oldest_first(self, settings):
        directory = settings.storage.recordings_dir
        for index in range(15):
            name = f"recording_20260101_1200{index:02d}.wav"
            make_recording(
                directory, name, age_days=30 - index, size=1024 * 1024
            )
            make_transcript(settings, name)

        proposal = storage.plan(
            enabled(settings, retention_days=3650, retention_max_gb=0.005)
        )
        assert proposal.count > 0
        assert all("over the" in c.reason for c in proposal.candidates)
        # Oldest first.
        ages = [candidate.age_days for candidate in proposal.candidates]
        assert ages == sorted(ages, reverse=True)


class TestApply:
    def test_removes_only_planned_files(self, settings):
        directory = settings.storage.recordings_dir
        for index in range(15):
            name = f"recording_20250101_1200{index:02d}.wav"
            make_recording(directory, name, age_days=900 - index)
            make_transcript(settings, name)
        keeper = make_recording(
            directory, "recording_20260701_120000.wav", age_days=0
        )

        active = enabled(settings, retention_days=30)
        proposal = storage.plan(active)
        result = storage.apply(proposal, active)

        assert result.removed == proposal.count
        assert result.removed > 0
        assert keeper.is_file()

    def test_rechecks_rules_at_deletion_time(self, settings):
        """A plan may be stale; the rules are enforced again before unlinking."""
        directory = settings.storage.recordings_dir
        for index in range(15):
            name = f"recording_20250101_1200{index:02d}.wav"
            make_recording(directory, name, age_days=900 - index)
            make_transcript(settings, name)

        active = enabled(settings, retention_days=30)
        proposal = storage.plan(active)
        assert proposal.count > 0

        # Delete the transcripts after planning: every candidate now fails the
        # untranscribed check and must be kept.
        for path in (settings.storage.transcripts_dir / "2026" / "01").iterdir():
            path.unlink()

        result = storage.apply(proposal, active)
        assert result.removed == 0
        assert len(result.failures) == proposal.count
        assert all("no archived transcript" in reason for _p, reason in result.failures)

    def test_refuses_a_path_outside_the_recordings_folder(self, settings, tmp_path):
        outsider = tmp_path / "elsewhere" / "recording_20250101_120000.wav"
        outsider.parent.mkdir(parents=True, exist_ok=True)
        outsider.write_bytes(b"\0" * 100)

        proposal = storage.CleanupPlan(candidates=[
            storage.Candidate(
                path=outsider, size_bytes=100, age_days=900, reason="test"
            )
        ])
        result = storage.apply(proposal, enabled(settings))

        assert result.removed == 0
        assert outsider.is_file()
        assert "no longer in the recordings folder" in result.failures[0][1]

    def test_empty_plan_is_a_no_op(self, settings):
        result = storage.apply(storage.CleanupPlan(), settings)
        assert result.removed == 0


class TestFormatBytes:
    def test_readable_units(self):
        assert storage.format_bytes(512) == "512 B"
        assert storage.format_bytes(2048) == "2 KB"
        assert storage.format_bytes(5 * 1024 ** 2) == "5.0 MB"
        assert storage.format_bytes(3 * 1024 ** 3) == "3.0 GB"
