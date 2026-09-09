"""
Secrets, kept out of the settings document on purpose.

API keys and service-account paths are read from the process environment,
optionally seeded from a ``.env`` file. Nothing here is ever written back to
disk and no accessor ever logs a key value — only whether one is present and
where it came from.

Design contract:
- {P} The process environment is readable. A ``.env`` file may or may not exist.
- {Q} ``load()`` has populated ``os.environ`` from the first ``.env`` found and
  is idempotent. Every accessor returns a stripped string, empty when unset.
  Existing environment variables always win over the file, so a value exported
  by systemd cannot be silently overridden by a stale file.
"""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path

from . import paths

logger = logging.getLogger(__name__)

_loaded_from: Path | None = None
_load_attempted = False


def env_file_candidates() -> list[Path]:
    """Return the ``.env`` locations that are searched, in priority order."""
    candidates: list[Path] = []
    explicit = os.environ.get("PTT_ENV_FILE", "").strip()
    if explicit:
        candidates.append(Path(explicit).expanduser())
    candidates.append(paths.config_dir() / ".env")
    candidates.append(paths.LEGACY_HOME / ".env")
    # Development convenience: the checkout this module was imported from.
    candidates.append(Path(__file__).resolve().parent.parent / ".env")
    return candidates


def _warn_if_readable(path: Path) -> None:
    """Warn when the secrets file is readable by anyone but its owner.

    Diagnostic only — the mode is reported, never changed. A file the user
    deliberately shared is their decision, and silently re-chmodding something
    in their config directory would be a worse surprise than the warning.
    """
    try:
        mode = path.stat().st_mode
    except OSError as exc:
        logger.debug("Could not stat %s: %s", path, exc)
        return
    exposed = mode & (stat.S_IRWXG | stat.S_IRWXO)
    if exposed:
        logger.warning(
            "%s holds your API keys but is accessible beyond your user "
            "(mode %o). Run: chmod 600 %s",
            path, stat.S_IMODE(mode), path,
        )


def load() -> Path | None:
    """Seed the environment from the first ``.env`` file that exists.

    Returns:
        The file that was loaded, or None when no candidate existed. Idempotent:
        repeated calls do not re-read the file.

    Values already present in the environment are never overwritten.
    """
    global _loaded_from, _load_attempted
    if _load_attempted:
        return _loaded_from
    _load_attempted = True

    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        logger.warning(
            "python-dotenv is not installed (%s) — reading secrets from the "
            "environment only", exc,
        )
        return None

    for candidate in env_file_candidates():
        if not candidate.is_file():
            continue
        try:
            load_dotenv(candidate, override=False)
        except OSError as exc:
            logger.error("Could not read %s: %s — trying the next location",
                         candidate, exc)
            continue
        _loaded_from = candidate
        logger.info("Loaded secrets from %s", candidate)
        _warn_if_readable(candidate)
        return candidate

    logger.info("No .env file found — using the environment as-is")
    return None


def _get(name: str) -> str:
    """Return a stripped environment value, loading ``.env`` first if needed."""
    load()
    return os.environ.get(name, "").strip()


def google_project() -> str:
    """Google Cloud project id for Speech-to-Text, or "" when unset."""
    return _get("GOOGLE_CLOUD_PROJECT")


def google_credentials_path() -> str:
    """Path to the Google service-account JSON, or "" when unset."""
    return _get("GOOGLE_APPLICATION_CREDENTIALS")


def deepgram_key() -> str:
    """Deepgram API key, or "" when the fallback provider is not configured."""
    return _get("DEEPGRAM_API_KEY")


def gemini_key() -> str:
    """Gemini API key used by Ask mode, or "" when unset.

    ``GEMINI_API_KEY`` is the name Google's own tooling uses and wins;
    ``GOOGLE_API_KEY`` is accepted as an alias because several of this user's
    other projects already store it under that name.
    """
    return _get("GEMINI_API_KEY") or _get("GOOGLE_API_KEY")


def describe() -> dict[str, str]:
    """Summarise which secrets are configured, without revealing any of them.

    Returns:
        Mapping of human-readable name to a status string that is safe to log,
        show in the settings window, or paste into a bug report.
    """
    def status(value: str, *, is_path: bool = False) -> str:
        if not value:
            return "not set"
        if is_path:
            return "set (file found)" if Path(value).is_file() else "set (FILE MISSING)"
        return f"set ({len(value)} chars)"

    return {
        "GOOGLE_CLOUD_PROJECT": google_project() or "not set",
        "GOOGLE_APPLICATION_CREDENTIALS": status(
            google_credentials_path(), is_path=True
        ),
        "DEEPGRAM_API_KEY": status(deepgram_key()),
        "GEMINI_API_KEY": status(gemini_key()),
        ".env": str(_loaded_from) if _loaded_from else "none found",
    }
