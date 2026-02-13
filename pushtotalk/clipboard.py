"""
Clipboard operations with Wayland-aware fallbacks.

On Wayland: wl-copy first, then xclip fallback.
On X11: xclip first, then xsel fallback.

Uses subprocess.DEVNULL for stdout/stderr to avoid pipe-related
hanging issues with xclip's forking behavior.
"""

import logging
import os
import shutil
import subprocess

logger = logging.getLogger(__name__)


def _is_wayland() -> bool:
    """Check if running under Wayland."""
    return os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"


def _try_copy(cmd: list[str], text: str, name: str) -> bool:
    """Try to copy text using a command. Returns True on success."""
    # Check if the command exists before trying
    if not shutil.which(cmd[0]):
        logger.debug(f"{name}: command not found")
        return False

    try:
        proc = subprocess.run(
            cmd,
            input=text.encode("utf-8"),
            timeout=5,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if proc.returncode == 0:
            logger.info(f"Copied {len(text)} chars to clipboard via {name}")
            return True
        else:
            logger.warning(f"{name} failed (returncode={proc.returncode})")
    except subprocess.TimeoutExpired:
        logger.warning(f"{name} timed out")
    except Exception as e:
        logger.warning(f"{name} error: {e}")
    return False


def copy_to_clipboard(text: str) -> bool:
    """
    Copy text to the system clipboard.

    On Wayland: tries wl-copy first (native), then xclip (XWayland).
    On X11: tries xclip first, then xsel.

    Returns True if successful.
    """
    if not text:
        logger.warning("Attempted to copy empty text to clipboard")
        return False

    if _is_wayland():
        # Wayland: wl-copy is native and most reliable
        if _try_copy(["wl-copy"], text, "wl-copy"):
            return True
        # Fallback: xclip via XWayland
        if _try_copy(["xclip", "-selection", "clipboard"], text, "xclip"):
            return True
        if _try_copy(["xsel", "--clipboard", "--input"], text, "xsel"):
            return True
    else:
        # X11
        if _try_copy(["xclip", "-selection", "clipboard"], text, "xclip"):
            return True
        if _try_copy(["xsel", "--clipboard", "--input"], text, "xsel"):
            return True

    logger.error("All clipboard methods failed")
    return False
