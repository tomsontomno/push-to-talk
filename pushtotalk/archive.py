"""
The durable record of everything that was ever transcribed.

The clipboard holds one result until the next copy overwrites it. The archive
is what survives: a JSON document per recording plus one append-only index that
can be grepped across the whole history. It is the reason a transcript is worth
more than the moment it was produced.

Two properties make it trustworthy:

- **Per-recording documents are written atomically** — a temporary file, an
  fsync, then a rename. A crash mid-write leaves the previous version intact
  rather than a half-written file.
- **The index is append-only under a lock.** Transcriptions overlap by design
  (a new recording can start while the last one is still being transcribed), so
  two archive writes really can race on the shared index.

Failure here is logged and swallowed **at this single boundary, by deliberate
design**: losing the clipboard result the user is waiting for would be strictly
worse than losing one archive entry. Every step below propagates its own error
up to that one recovery point — nothing is swallowed deeper down.

Design contract:
- {P} ``text`` is a non-empty transcript; ``source_path`` names the recording
  it came from; the archive directory may or may not exist.
- {Q} The transcript and its metadata are durably on disk and one line is
  appended to ``index.jsonl``, or the failure is logged with full context and
  the caller continues unaffected.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import wavio
from .settings import Settings

logger = logging.getLogger(__name__)

_index_lock = threading.Lock()
# One document is rewritten in full on every turn of a conversation, so two
# writes to the same path must not interleave even with unique temp files —
# otherwise the older turn set can win the rename.
_document_lock = threading.Lock()


def _umask() -> int:
    """Read the process umask without leaving it changed."""
    current = os.umask(0o022)
    os.umask(current)
    return current

INDEX_NAME = "index.jsonl"


@dataclass(frozen=True)
class ArchiveEntry:
    """One archived transcript."""

    path: Path
    timestamp: datetime
    word_count: int


def archive_transcript(
    text: str,
    source_path: Path,
    settings: Settings,
    *,
    kind: str = "transcript",
    is_retry: bool = False,
    extra: dict | None = None,
    stats: dict | None = None,
) -> ArchiveEntry | None:
    """Persist one transcript and its metadata.

    Args:
        text: The text exactly as delivered to the clipboard.
        source_path: Recording the text came from.
        settings: Live settings (storage location, model, speed).
        kind: ``"transcript"`` for dictation, ``"answer"`` for Ask mode, so the
            two can be told apart when grepping the index.
        is_retry: True when this came from a manual re-transcription.
        extra: Additional metadata to record, e.g. the question that produced
            an Ask answer.
        stats: Per-recording measurements (see ``stats.build_stats``). Stored
            verbatim so the archive doubles as a dataset.

    Returns:
        The written entry, or None when archiving is disabled, the text is
        empty, or the write failed (the failure is logged, never raised).
    """
    if not settings.storage.archive_transcripts:
        return None
    if not text or not text.strip():
        return None

    try:
        now = datetime.now()
        directory = settings.storage.transcripts_dir / f"{now:%Y}" / f"{now:%m}"
        directory.mkdir(parents=True, exist_ok=True)

        # Named after the recording, which already carries its timestamp, so
        # the transcript ties directly back to its audio. A retry overwrites
        # the document (latest wins) while the index keeps every attempt.
        stem = source_path.stem
        if kind != "transcript":
            stem = f"{stem}_{kind}"
        document_path = directory / f"{stem}.json"

        metadata = {
            "timestamp": now.isoformat(timespec="seconds"),
            "kind": kind,
            "source_file": source_path.name,
            "source_path": str(source_path),
            "audio_duration_seconds": wavio.duration_seconds(source_path),
            "word_count": len(text.split()),
            "char_count": len(text),
            "model": settings.transcription.model,
            "language_codes": list(settings.transcription.language_codes),
            "region": settings.transcription.region,
            "speed": settings.speed.speed,
            "is_retry": is_retry,
            "text": text,
        }
        if extra:
            metadata.update(extra)
        if stats:
            metadata["stats"] = stats

        _write_atomic(
            document_path,
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        )
        _append_index(settings.storage.transcripts_dir, metadata, document_path)

        logger.info(
            "Archived %s: %s (%d words)",
            kind, document_path.name, metadata["word_count"],
        )
        return ArchiveEntry(
            path=document_path, timestamp=now,
            word_count=int(metadata["word_count"]),
        )

    except Exception as exc:
        # The single deliberate recovery point — see the module docstring.
        logger.error(
            "Could not archive the %s for %s (the transcription itself was "
            "unaffected): %s", kind, source_path.name, exc, exc_info=True,
        )
        return None


def _write_atomic(path: Path, payload: str) -> None:
    """Write ``payload`` to ``path`` so a crash cannot leave it half-written.

    Raises:
        OSError: If the file could not be written. The previous contents, if
            any, are still intact.
    """
    # mkstemp, not a PID-derived name: a conversation document is rewritten in
    # full after every turn, and two writers sharing one temp path would have
    # the second truncate the inode the first already fsynced — publishing a
    # zero-byte document over a good one. The name has to be unique per write,
    # not per process.
    handle_fd, name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f"{path.name}.", suffix=".tmp"
    )
    tmp = Path(name)
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        # mkstemp creates 0600; the published document should follow the umask
        # like any other file this app writes.
        os.chmod(tmp, 0o644 & ~_umask())
        tmp.replace(path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            logger.warning("Could not remove %s: %s", tmp, cleanup_exc)
        raise


def _append_index(directory: Path, metadata: dict, document_path: Path) -> None:
    """Append one self-contained JSON line to the master index.

    The index is the single file to grep across the whole history, so each line
    carries the full text rather than a pointer to it.

    Raises:
        OSError: If the line could not be appended.
    """
    entry = {
        "timestamp": metadata["timestamp"],
        "kind": metadata["kind"],
        "source_file": metadata["source_file"],
        "document": str(document_path),
        "word_count": metadata["word_count"],
        "audio_duration_seconds": metadata["audio_duration_seconds"],
        "model": metadata["model"],
        "is_retry": metadata["is_retry"],
        "text": metadata["text"],
    }
    stats = metadata.get("stats")
    if isinstance(stats, dict):
        # Only the headline figures, so one grep over the index answers most
        # questions without opening every per-recording document.
        entry["stats"] = {
            key: stats[key] for key in (
                "recorded_seconds", "speech_seconds", "uploaded_seconds",
                "silence_removed_seconds", "billed_seconds",
                "words", "words_per_minute_speaking", "total_seconds",
            ) if key in stats
        }
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    index_path = directory / INDEX_NAME
    with _index_lock, open(index_path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


CONVERSATIONS_DIR_NAME = "conversations"


def conversations_dir(settings: Settings) -> Path:
    """Where multi-turn Ask conversations are kept.

    A sibling of the transcript tree rather than a folder inside it: the
    transcript tree is a year/month hierarchy of one document per recording, and
    a conversation belongs to several recordings at once (or, for typed
    follow-ups, to none). Deriving it from the transcripts directory means it
    follows the archive if the user moves that, without another setting to keep
    in sync.
    """
    return settings.storage.transcripts_dir.parent / CONVERSATIONS_DIR_NAME


def archive_conversation(
    conversation_id: str,
    turns: list[tuple[str, str]],
    settings: Settings,
    *,
    started: datetime,
    model: str,
    sources: list[str] | None = None,
) -> Path | None:
    """Persist a multi-turn Ask conversation as its own document.

    Single answers are already archived per recording. A conversation is a
    different object — the follow-ups are only meaningful in order, and a typed
    follow-up has no recording to hang off — so it gets its own file, rewritten
    in full each time a turn is added. One file per conversation, not per turn.

    Args:
        conversation_id: Stable identifier for this conversation, so a later
            turn overwrites the same document instead of creating a new one.
            Must be safe to use as a filename stem.
        turns: ``(question, answer)`` pairs, oldest first. At least one.
        settings: Live settings, for the archive location and the enable flag.
        started: When the conversation began.
        model: The Ask model that answered.
        sources: Names of the recordings the spoken turns came from, in order.

    Returns:
        The document path, or None when archiving is disabled, there is nothing
        to write, or the write failed (logged, never raised — the same single
        recovery point as ``archive_transcript``).
    """
    if not settings.storage.archive_transcripts:
        return None
    if not turns:
        return None
    if not conversation_id or "/" in conversation_id or conversation_id in (
        ".", ".."
    ):
        logger.error("Refusing to archive a conversation named %r", conversation_id)
        return None

    try:
        directory = conversations_dir(settings)
        directory.mkdir(parents=True, exist_ok=True)
        document_path = directory / f"{conversation_id}.json"

        document = {
            "conversation_id": conversation_id,
            "started": started.isoformat(timespec="seconds"),
            "updated": datetime.now().isoformat(timespec="seconds"),
            "model": model,
            "turns": [
                {"question": question, "answer": answer}
                for question, answer in turns
            ],
            "turn_count": len(turns),
            "word_count": sum(len(answer.split()) for _q, answer in turns),
            "sources": list(sources or []),
            # The same plain text the window's copy button produces, so the file
            # is readable without a JSON tool and greppable like the index.
            "transcript": format_conversation(turns),
        }
        with _document_lock:
            _write_atomic(
                document_path,
                json.dumps(document, ensure_ascii=False, indent=2) + "\n",
            )
        logger.info(
            "Archived conversation %s (%d turns)", document_path.name, len(turns)
        )
        return document_path

    except Exception as exc:
        logger.error(
            "Could not archive conversation %s (the answers themselves were "
            "unaffected): %s", conversation_id, exc, exc_info=True,
        )
        return None


def format_conversation(
    turns: list[tuple[str, str]], *, you: str = "You", them: str = "AI"
) -> str:
    """Render a conversation as speaker-labelled plain text.

    The format a conversation is pasted in as, and the one stored alongside the
    structured turns:

        You: what is a monad
        AI:  ...

        You: and in Python?
        AI:  ...
    """
    if not turns:
        return ""
    blocks = [
        f"{you}: {question.strip()}\n\n{them}: {answer.strip()}"
        for question, answer in turns
    ]
    return "\n\n".join(blocks) + "\n"


def recent_conversations(settings: Settings, limit: int = 20) -> list[dict]:
    """Return recent conversation documents, newest first.

    Args:
        settings: Live settings, for the archive location.
        limit: Maximum number to return.

    Returns:
        Decoded documents. An unreadable or malformed file is skipped with a
        warning rather than aborting the read.
    """
    if limit <= 0:
        return []
    directory = conversations_dir(settings)
    if not directory.is_dir():
        return []
    try:
        files = sorted(
            (path for path in directory.glob("*.json") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    except OSError as exc:
        logger.warning("Could not list %s: %s", directory, exc)
        return []

    documents: list[dict] = []
    for path in files[:limit]:
        try:
            documents.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipped unreadable conversation %s: %s", path, exc)
    return documents


def transcribed_stems(settings: Settings) -> set[str] | None:
    """Every recording stem that has an archived transcript, in one pass.

    ``has_transcript`` walks the year/month tree per recording, which costs a
    couple of thousand directory listings when planning a clean-up over a large
    archive. This answers the same question for every recording at once.

    Returns:
        The set of stems, or None when archiving is disabled or the archive
        cannot be listed. **None means "unknown", not "none":** a caller
        deciding what may be deleted must treat it as "prove nothing" and keep
        everything, exactly as ``has_transcript`` returns False in that case.
    """
    if not settings.storage.archive_transcripts:
        return None
    root = settings.storage.transcripts_dir
    if not root.is_dir():
        return None
    try:
        return {path.stem for path in root.glob("*/*/*.json")}
    except OSError as exc:
        logger.warning("Could not scan the transcript archive: %s", exc)
        return None


def last_transcript(settings: Settings) -> dict | None:
    """The most recent archived transcript, newest first.

    Reads the index rather than the per-recording documents: the index is
    append-only, so its last usable line is the newest result without scanning
    a year/month tree of thousands of files.

    Args:
        settings: Live settings, for the archive location.

    Returns:
        The decoded index entry, or None when archiving is off, the index does
        not exist, or it holds no entry with text. A malformed line is skipped
        rather than aborting the read.
    """
    if not settings.storage.archive_transcripts:
        return None
    index_path = settings.storage.transcripts_dir / INDEX_NAME
    if not index_path.is_file():
        return None
    try:
        lines = index_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        logger.warning("Could not read %s: %s", index_path, exc)
        return None
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(entry.get("text", "")).strip():
            return entry
    return None


def has_transcript(source_path: Path, settings: Settings) -> bool:
    """True when a recording already has an archived transcript.

    Used by the retention sweep so a recording whose transcription failed is
    never treated as expendable.

    Args:
        source_path: The recording to check.
        settings: Live settings, for the archive location.

    Returns:
        True only when a matching document exists on disk. Returns False when
        archiving is disabled, since nothing can be proven in that case.
    """
    if not settings.storage.archive_transcripts:
        return False
    root = settings.storage.transcripts_dir
    if not root.is_dir():
        return False
    target = f"{source_path.stem}.json"
    try:
        for year in root.iterdir():
            if not year.is_dir():
                continue
            for month in year.iterdir():
                if month.is_dir() and (month / target).is_file():
                    return True
    except OSError as exc:
        logger.warning("Could not scan the transcript archive: %s", exc)
    return False


def recent(settings: Settings, limit: int = 20) -> list[dict]:
    """Return the most recent index entries, newest first.

    Args:
        settings: Live settings, for the archive location.
        limit: Maximum number of entries to return.

    Returns:
        Decoded entries. A malformed line is skipped rather than aborting the
        read, so one bad append cannot hide the rest of the history.
    """
    index_path = settings.storage.transcripts_dir / INDEX_NAME
    if not index_path.is_file():
        return []
    try:
        lines = index_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        logger.warning("Could not read %s: %s", index_path, exc)
        return []

    entries: list[dict] = []
    malformed = 0
    for line in reversed(lines):
        if len(entries) >= limit:
            break
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            malformed += 1
    if malformed:
        logger.warning("Skipped %d malformed line(s) in %s", malformed, index_path)
    return entries
