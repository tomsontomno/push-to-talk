"""
User preferences: simple JSON-backed runtime settings.

These are UI-level preferences (like "show overlay") that can be
toggled at runtime from the tray menu. Persisted to
~/.pushtotalk/prefs.json.
"""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_PREFS_FILE = Path.home() / ".pushtotalk" / "prefs.json"

# Defaults
_DEFAULTS = {
    "show_overlay": True,
}

_prefs: dict[str, Any] = {}


def load_prefs() -> dict[str, Any]:
    """Load preferences from disk, merging with defaults."""
    global _prefs
    _prefs = dict(_DEFAULTS)

    if _PREFS_FILE.is_file():
        try:
            with open(_PREFS_FILE) as f:
                saved = json.load(f)
            _prefs.update(saved)
            logger.debug(f"Loaded prefs from {_PREFS_FILE}")
        except Exception as e:
            logger.warning(f"Failed to load prefs: {e}")

    return _prefs


def save_prefs() -> None:
    """Save current preferences to disk."""
    try:
        _PREFS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(_PREFS_FILE, "w") as f:
            json.dump(_prefs, f, indent=2)
    except Exception as e:
        logger.warning(f"Failed to save prefs: {e}")


def get_pref(key: str) -> Any:
    """Get a preference value."""
    if not _prefs:
        load_prefs()
    return _prefs.get(key, _DEFAULTS.get(key))


def set_pref(key: str, value: Any) -> None:
    """Set a preference value and save to disk."""
    if not _prefs:
        load_prefs()
    _prefs[key] = value
    save_prefs()
