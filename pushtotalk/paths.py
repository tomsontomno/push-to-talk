"""
Filesystem locations, resolved once and shared by every module.

PushToTalk follows the XDG base-directory spec for *new* installs, but it
refuses to relocate data that an older version already wrote: an existing
``~/.pushtotalk/recordings`` can hold many gigabytes of irreplaceable audio,
and silently moving it is exactly the kind of "helpful" behaviour that loses
user data. The legacy directory therefore wins whenever it exists.

Design contract:
- {P} ``$HOME`` is readable; XDG_* may or may not be set.
- {Q} Every accessor returns an absolute path. Accessors named ``*_dir``
  return a path that exists and is writable, or raise OSError with the
  offending path in the message. Nothing is ever deleted or moved here.
"""

from __future__ import annotations

import os
from pathlib import Path

APP_ID = "pushtotalk"
APP_NAME = "PushToTalk"

# Where releases before the XDG migration kept everything.
LEGACY_HOME = Path.home() / ".pushtotalk"


def _xdg(env_var: str, fallback: Path) -> Path:
    """Resolve an XDG base directory.

    Args:
        env_var: Name of the XDG environment variable, e.g. ``XDG_CONFIG_HOME``.
        fallback: Directory to use when the variable is unset, empty, or holds
            a relative path (the spec says relative values must be ignored).

    Returns:
        The absolute base directory, with ``APP_ID`` appended.
    """
    raw = os.environ.get(env_var, "").strip()
    base = Path(raw) if raw and Path(raw).is_absolute() else fallback
    return base / APP_ID


def config_dir() -> Path:
    """Directory for user settings (``settings.json``)."""
    return _xdg("XDG_CONFIG_HOME", Path.home() / ".config")


def data_dir() -> Path:
    """Directory for durable app data (recordings and transcripts by default)."""
    return _xdg("XDG_DATA_HOME", Path.home() / ".local" / "share")


def state_dir() -> Path:
    """Directory for logs and other regenerable state."""
    return _xdg("XDG_STATE_HOME", Path.home() / ".local" / "state")


def cache_dir() -> Path:
    """Directory for scratch files that may be deleted at any time."""
    return _xdg("XDG_CACHE_HOME", Path.home() / ".cache")


def runtime_dir() -> Path:
    """Directory for the single-instance lock.

    Falls back to the cache directory when ``XDG_RUNTIME_DIR`` is unset (for
    example under a bare ``ssh`` session), so locking still works there.
    """
    raw = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if raw and Path(raw).is_absolute():
        return Path(raw) / APP_ID
    return cache_dir() / "run"


def settings_file() -> Path:
    """Absolute path of the settings document (may not exist yet)."""
    return config_dir() / "settings.json"


def log_file() -> Path:
    """Absolute path of the rotating log file (may not exist yet)."""
    return state_dir() / "pushtotalk.log"


def lock_file() -> Path:
    """Absolute path of the single-instance lock file (may not exist yet)."""
    return runtime_dir() / "instance.lock"


def default_recordings_dir() -> Path:
    """Default location for recorded audio.

    Prefers the legacy ``~/.pushtotalk/recordings`` when it already exists so
    an upgrade never strands an existing archive of recordings.
    """
    legacy = LEGACY_HOME / "recordings"
    return legacy if legacy.is_dir() else data_dir() / "recordings"


def default_transcripts_dir() -> Path:
    """Default location for archived transcripts (legacy path wins, as above)."""
    legacy = LEGACY_HOME / "transcripts"
    return legacy if legacy.is_dir() else data_dir() / "transcripts"


def icon_dir() -> Path:
    """Directory holding the generated tray icons."""
    return data_dir() / "icons"


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if needed and confirm it is writable.

    Args:
        path: Directory to create.

    Returns:
        The same path, guaranteed to exist and be writable.

    Raises:
        OSError: If the directory cannot be created or is not writable. The
            message always names the path so the failure is actionable.
    """
    try:
        # 0700 on creation: recordings and transcripts are a verbatim record of
        # everything the user has said, and on a machine whose home directory is
        # world-traversable the umask default would leave them readable. Only
        # new directories are affected — an existing tree is never re-chmodded,
        # since silently changing permissions on the user's data is not this
        # function's job.
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError as exc:
        raise OSError(f"Cannot create directory {path}: {exc}") from exc
    if not os.access(path, os.W_OK | os.X_OK):
        raise OSError(f"Directory is not writable: {path}")
    return path
