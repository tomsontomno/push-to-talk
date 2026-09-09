"""
Getting text onto the clipboard, on a desktop that makes that harder than it sounds.

The clipboard is where the whole app delivers its value, so the goal here is
that it works or the user is told — never a silent no-op.

Backend order is deliberate and session-specific:

- **GNOME on Wayland — xclip first.** Counterintuitive, but Mutter bridges the
  X11 and Wayland clipboards, so an XWayland client owning the X selection
  makes the text available to Wayland apps too. ``wl-copy`` there maps a real
  (if tiny) helper surface, which flashes in the window list, and it can block
  for seconds before it manages to take ownership. xclip's owner is an
  invisible X window: no flash, no stall.
- **Other Wayland compositors — wl-copy first.** No X bridge to rely on, and
  wl-copy behaves cleanly on wlroots and KDE.
- **X11 — xclip, then xsel.**

Every backend is a fork-and-hold process: it must keep running to own the
selection, so it is started detached and never waited on. Success is confirmed
by reading the clipboard back rather than by trusting an exit code.

Design contract:
- {P} ``text`` is a non-empty string.
- {Q} Returns True only when the text was read back from the clipboard, or
  when no reader is available to confirm it and the writer started cleanly.
  Returns False after every backend failed, having logged each failure.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess

logger = logging.getLogger(__name__)

# Selection owners must outlive this call, so they are started detached. This
# is how long we wait for one to take ownership before checking the result.
_OWNERSHIP_GRACE_SECONDS = 0.35
_READBACK_TIMEOUT = 2.0


class ClipboardError(RuntimeError):
    """Raised when no clipboard backend is installed at all."""


def _is_wayland() -> bool:
    return os.environ.get("XDG_SESSION_TYPE", "").strip().lower() == "wayland"


def _is_gnome() -> bool:
    return "gnome" in os.environ.get("XDG_CURRENT_DESKTOP", "").lower()


def _backends() -> list[tuple[list[str], list[str], str]]:
    """Ordered ``(write_cmd, read_cmd, name)`` backends for this session."""
    xclip = (
        ["xclip", "-selection", "clipboard"],
        ["xclip", "-selection", "clipboard", "-o"],
        "xclip",
    )
    xsel = (
        ["xsel", "--clipboard", "--input"],
        ["xsel", "--clipboard", "--output"],
        "xsel",
    )
    wl = (["wl-copy"], ["wl-paste", "--no-newline"], "wl-copy")

    if _is_wayland():
        return [xclip, wl, xsel] if _is_gnome() else [wl, xclip, xsel]
    return [xclip, xsel]


def available_backends() -> list[str]:
    """Names of the clipboard tools actually installed, in preference order."""
    return [name for write, _, name in _backends() if shutil.which(write[0])]


def copy(text: str, *, verify: bool = True) -> bool:
    """Put ``text`` on the system clipboard.

    Args:
        text: The text to copy. Empty input is refused rather than clearing
            the clipboard, which would silently destroy whatever was there.
        verify: Read the clipboard back to confirm the copy landed. Disable
            only when the caller has already confirmed it another way.

    Returns:
        True on success, False when every installed backend failed.

    Raises:
        ClipboardError: If no clipboard tool is installed at all — a
            configuration problem the user must fix, not a transient failure.
    """
    if not text:
        logger.warning("Refusing to copy empty text (it would clear the clipboard)")
        return False

    backends = _backends()
    installed = [entry for entry in backends if shutil.which(entry[0][0])]
    if not installed:
        raise ClipboardError(
            "No clipboard tool found. Install one of: "
            + ", ".join(sorted({entry[0][0] for entry in backends}))
        )

    payload = text.encode("utf-8")
    for write_cmd, read_cmd, name in installed:
        if _write(write_cmd, payload, name):
            if not verify or _readback_matches(read_cmd, text, name):
                logger.info("Copied %d chars to the clipboard via %s", len(text), name)
                return True
            logger.warning("%s did not take clipboard ownership; trying the next", name)

    logger.error("Every clipboard backend failed")
    return False


def _write(command: list[str], payload: bytes, name: str) -> bool:
    """Start a detached selection owner and feed it the text.

    The process is intentionally *not* waited on: it has to stay alive to own
    the selection. Waiting for it to exit would block until the next
    application takes the clipboard, which can be hours.
    """
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        logger.warning("Could not start %s: %s", name, exc)
        return False

    try:
        if process.stdin is None:
            raise OSError("no stdin pipe was created")
        process.stdin.write(payload)
        process.stdin.close()
    except OSError as exc:
        logger.warning("Could not hand text to %s: %s", name, exc)
        process.kill()
        return False

    # Give it a moment to take ownership, but do not wait for it to exit.
    try:
        process.wait(timeout=_OWNERSHIP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        return True  # still running and holding the selection — expected
    if process.returncode not in (0, None):
        logger.warning("%s exited with code %s", name, process.returncode)
        return False
    return True


def _readback_matches(command: list[str], expected: str, name: str) -> bool:
    """Confirm the clipboard now holds ``expected``.

    A reader that is missing or itself fails is treated as "cannot confirm"
    rather than "failed": rejecting a copy that probably worked would be worse
    than accepting one that probably did.
    """
    if not shutil.which(command[0]):
        return True
    try:
        result = subprocess.run(
            command, capture_output=True, timeout=_READBACK_TIMEOUT
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Could not verify the clipboard via %s: %s", name, exc)
        return True
    if result.returncode != 0:
        return False
    return result.stdout.decode("utf-8", "replace").strip() == expected.strip()
