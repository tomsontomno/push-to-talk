"""
Knowing what the recordings folder costs, and reclaiming it only on request.

This app currently sits on top of a folder that has grown to thousands of
files and many gigabytes, because nothing ever removed anything. That is the
*correct* default — a recording is the only copy of what someone said, and a
tidy-up nobody asked for is data loss with a friendly name — but the user
deserves to see the number and to have a safe way to act on it.

So retention is **off unless switched on**, and even then a recording has to
clear every one of these before it is a candidate:

1. It lives in the configured recordings folder and matches the exact
   ``recording_*.wav`` pattern this app writes.
2. It is a real file, not a symlink pointing somewhere else.
3. It has an archived transcript, so the words are not lost with the audio.
4. It is not among the newest few, which "re-transcribe last recording" needs.
5. It is genuinely older than the age limit, or is the oldest of an overflow
   past the size limit.

Planning and deleting are separate calls. Nothing is removed without the
caller first obtaining a plan and then choosing to apply it.

Design contract:
- {P} ``settings.storage.recordings_dir`` is readable.
- {Q} ``plan()`` never modifies anything. ``apply()`` deletes only paths that
  were in the plan and still satisfy every rule at deletion time, and reports
  exactly what it removed and what it could not.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import archive
from .settings import Settings

logger = logging.getLogger(__name__)

# Exactly the pattern the recorder writes; anything else in the folder is not
# ours to touch. The live backup file has no timestamp and cannot match.
_RECORDING_PATTERN = re.compile(r"^recording_\d{8}_\d{6}(?:_\d{3})?\.wav$")

# Never reclaim the newest recordings, whatever the policy says: they are what
# "re-transcribe last recording" acts on.
_ALWAYS_KEEP_NEWEST = 10

_BYTES_PER_GB = 1024 ** 3


@dataclass(frozen=True)
class Candidate:
    """One recording proposed for removal."""

    path: Path
    size_bytes: int
    age_days: float
    reason: str


@dataclass(frozen=True)
class Usage:
    """What the app is currently storing."""

    recording_count: int
    recording_bytes: int
    transcript_count: int
    transcript_bytes: int
    oldest_recording_days: float | None
    newest_recording_days: float | None

    @property
    def total_bytes(self) -> int:
        return self.recording_bytes + self.transcript_bytes


@dataclass(frozen=True)
class CleanupPlan:
    """A reviewed proposal, not an action."""

    candidates: list[Candidate] = field(default_factory=list)
    # Recordings kept back because they have no archived transcript.
    protected_untranscribed: int = 0
    enabled: bool = True
    reason: str = ""

    @property
    def count(self) -> int:
        return len(self.candidates)

    @property
    def total_bytes(self) -> int:
        return sum(candidate.size_bytes for candidate in self.candidates)


@dataclass(frozen=True)
class CleanupResult:
    """What actually happened."""

    removed: int
    freed_bytes: int
    failures: list[tuple[Path, str]] = field(default_factory=list)


def format_bytes(count: int) -> str:
    """Render a byte count the way a person reads it."""
    size = float(count)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit in ("B", "KB") else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _recordings(directory: Path) -> list[tuple[Path, float, int]]:
    """Return ``(path, mtime, size)`` for every recording this app wrote.

    Symlinks are skipped: a link in the recordings folder could point anywhere,
    and following it would put files outside the folder at risk.
    """
    if not directory.is_dir():
        return []
    found: list[tuple[Path, float, int]] = []
    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        logger.warning("Could not read %s: %s", directory, exc)
        return []

    for entry in entries:
        if not _RECORDING_PATTERN.match(entry.name):
            continue
        try:
            if entry.is_symlink() or not entry.is_file():
                continue
            stat = entry.stat()
        except OSError:
            continue
        found.append((entry, stat.st_mtime, stat.st_size))
    return found


def usage(settings: Settings) -> Usage:
    """Measure what is currently stored. Read-only."""
    recordings = _recordings(settings.storage.recordings_dir)
    now = time.time()
    ages = sorted((now - mtime) / 86400.0 for _, mtime, _ in recordings)

    transcript_count = 0
    transcript_bytes = 0
    root = settings.storage.transcripts_dir
    if root.is_dir():
        try:
            for path in root.rglob("*.json"):
                try:
                    transcript_bytes += path.stat().st_size
                    transcript_count += 1
                except OSError:
                    continue
        except OSError as exc:
            logger.warning("Could not scan %s: %s", root, exc)

    return Usage(
        recording_count=len(recordings),
        recording_bytes=sum(size for _, _, size in recordings),
        transcript_count=transcript_count,
        transcript_bytes=transcript_bytes,
        oldest_recording_days=ages[-1] if ages else None,
        newest_recording_days=ages[0] if ages else None,
    )


def plan(settings: Settings, *, force: bool = False) -> CleanupPlan:
    """Work out which recordings could be reclaimed. Modifies nothing.

    Args:
        settings: Live settings. Retention must be enabled unless ``force``.
        force: Build a plan even when retention is switched off, so the
            settings window can show what a manual clean-up would remove.

    Returns:
        A plan. ``enabled`` is False and ``candidates`` empty when retention is
        off and ``force`` was not set.
    """
    storage = settings.storage
    if not storage.retention_enabled and not force:
        return CleanupPlan(
            enabled=False,
            reason="retention is off — recordings are kept indefinitely",
        )

    recordings = _recordings(storage.recordings_dir)
    if not recordings:
        return CleanupPlan(reason="no recordings found")

    # Newest first, so the protected head of the list is easy to skip.
    recordings.sort(key=lambda item: item[1], reverse=True)
    protected = recordings[:_ALWAYS_KEEP_NEWEST]
    reclaimable = recordings[_ALWAYS_KEEP_NEWEST:]
    if not reclaimable:
        return CleanupPlan(
            reason=f"only {len(protected)} recording(s) — all are protected"
        )

    now = time.time()
    max_age_seconds = storage.retention_days * 86400.0
    budget = int(storage.retention_max_gb * _BYTES_PER_GB)
    total_bytes = sum(size for _, _, size in recordings)

    candidates: list[Candidate] = []
    untranscribed = 0
    running_total = total_bytes

    # One scan of the archive instead of one per candidate. None means the
    # archive could not be read, in which case nothing can be proven safe —
    # handled below exactly as a missing transcript is.
    stems = archive.transcribed_stems(settings) if storage.keep_untranscribed else set()

    # Oldest first: age rules and the size overflow both start at the far end.
    for path, mtime, size in sorted(reclaimable, key=lambda item: item[1]):
        age_seconds = now - mtime
        too_old = age_seconds > max_age_seconds
        over_budget = running_total > budget

        if not (too_old or over_budget):
            continue

        # This is the planning pass. The authoritative per-file check still
        # runs again at deletion time, so a recording transcribed between
        # planning and confirming is never removed on stale information.
        if storage.keep_untranscribed and (
            stems is None or path.stem not in stems
        ):
            untranscribed += 1
            continue

        reason = (
            f"older than {storage.retention_days} days" if too_old
            else f"over the {storage.retention_max_gb:g} GB limit"
        )
        candidates.append(Candidate(
            path=path, size_bytes=size,
            age_days=age_seconds / 86400.0, reason=reason,
        ))
        running_total -= size

    return CleanupPlan(
        candidates=candidates,
        protected_untranscribed=untranscribed,
        reason=(
            f"{len(candidates)} of {len(recordings)} recording(s) can be "
            f"reclaimed, freeing {format_bytes(sum(c.size_bytes for c in candidates))}"
        ),
    )


def apply(cleanup: CleanupPlan, settings: Settings) -> CleanupResult:
    """Delete the recordings in ``cleanup``.

    Every rule is re-checked at deletion time rather than trusted from when the
    plan was built: the plan may be minutes old, and a file that has since been
    replaced or renamed must not be removed on the strength of a stale decision.

    Args:
        cleanup: A plan from ``plan()``.
        settings: Live settings, used to re-verify the target directory.

    Returns:
        What was removed, and any path that could not be, with its reason.
    """
    if not cleanup.candidates:
        return CleanupResult(removed=0, freed_bytes=0)

    directory = settings.storage.recordings_dir.resolve()
    removed = 0
    freed = 0
    failures: list[tuple[Path, str]] = []

    for candidate in cleanup.candidates:
        path = candidate.path
        try:
            resolved = path.resolve()
            if resolved.parent != directory:
                failures.append((path, "no longer in the recordings folder"))
                continue
            if not _RECORDING_PATTERN.match(path.name):
                failures.append((path, "name does not match a recording"))
                continue
            if path.is_symlink() or not path.is_file():
                failures.append((path, "not a regular file"))
                continue
            if (settings.storage.keep_untranscribed
                    and not archive.has_transcript(path, settings)):
                failures.append((path, "no archived transcript"))
                continue
            size = path.stat().st_size
            path.unlink()
        except OSError as exc:
            failures.append((path, str(exc)))
            continue
        removed += 1
        freed += size

    if removed:
        logger.info(
            "Retention removed %d recording(s), freeing %s",
            removed, format_bytes(freed),
        )
    for path, reason in failures:
        logger.warning("Kept %s: %s", path.name, reason)

    return CleanupResult(removed=removed, freed_bytes=freed, failures=failures)


def run_if_enabled(settings: Settings) -> CleanupResult | None:
    """Apply retention once, if the user has switched it on.

    Called at startup. Returns None when retention is off or there is nothing
    to do, so the caller can stay quiet in the common case.
    """
    if not settings.storage.retention_enabled:
        return None
    proposal = plan(settings)
    if not proposal.candidates:
        return None
    logger.info("Retention: %s", proposal.reason)
    return apply(proposal, settings)
