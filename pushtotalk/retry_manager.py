"""
Retry manager for failed transcriptions.

Saves failed transcription jobs to disk and provides retry capability.
"""

import json
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_FAILED_JOBS_FILE = Path.home() / ".pushtotalk" / "failed_jobs.json"


@dataclass
class FailedJob:
    """A transcription that failed and can be retried."""
    wav_path: str
    timestamp: float
    error: str
    retries: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "FailedJob":
        return cls(**d)


class RetryManager:
    """
    Manages failed transcription jobs.

    Saves failed jobs to ~/.pushtotalk/failed_jobs.json, provides
    methods to list and retry them, and cleans up entries whose
    WAV files no longer exist.
    """

    def __init__(self):
        self._jobs: list[FailedJob] = []
        self._load()

    def _load(self) -> None:
        """Load failed jobs from disk."""
        try:
            if _FAILED_JOBS_FILE.exists():
                data = json.loads(_FAILED_JOBS_FILE.read_text())
                self._jobs = [FailedJob.from_dict(j) for j in data]
                # Clean up jobs where the WAV no longer exists
                self._jobs = [
                    j for j in self._jobs if Path(j.wav_path).exists()
                ]
                logger.info(f"Loaded {len(self._jobs)} failed jobs")
        except Exception as e:
            logger.warning(f"Could not load failed jobs: {e}")
            self._jobs = []

    def _save(self) -> None:
        """Save failed jobs to disk."""
        try:
            _FAILED_JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
            data = [j.to_dict() for j in self._jobs]
            _FAILED_JOBS_FILE.write_text(json.dumps(data, indent=2))
        except Exception as e:
            logger.warning(f"Could not save failed jobs: {e}")

    def add_failure(self, wav_path: Path, error: str) -> None:
        """Record a failed transcription."""
        job = FailedJob(
            wav_path=str(wav_path),
            timestamp=time.time(),
            error=error,
        )
        self._jobs.append(job)
        self._save()
        logger.info(f"Recorded failed transcription: {wav_path} ({error})")

    def get_failures(self) -> list[FailedJob]:
        """Get all failed jobs (filtered to existing files)."""
        self._jobs = [j for j in self._jobs if Path(j.wav_path).exists()]
        return list(self._jobs)

    def remove_job(self, wav_path: str) -> None:
        """Remove a job (e.g. after successful retry)."""
        self._jobs = [j for j in self._jobs if j.wav_path != wav_path]
        self._save()

    def get_retry_job(self) -> Optional[FailedJob]:
        """Get the oldest failed job for retry."""
        valid = [j for j in self._jobs if Path(j.wav_path).exists()]
        if valid:
            return valid[0]
        return None

    @property
    def count(self) -> int:
        """Number of pending failed jobs."""
        return len(self._jobs)
