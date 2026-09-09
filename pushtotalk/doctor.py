"""
A single command that answers "why isn't it working?".

Everything this app depends on is outside it — group membership, a microphone,
a clipboard tool, an encoder, cloud credentials — and each one fails in its own
way, usually with an error that only makes sense if you already knew the cause.
``pushtotalk doctor`` checks them all and, for anything broken, prints the exact
command that fixes it.

Design contract:
- {P} None. Every check is read-only and safe to run at any time, including
  while the app is running.
- {Q} Returns one ``Check`` per dependency with a status of ok, warn or fail.
  ``fail`` means the app cannot work; ``warn`` means a feature is unavailable
  but dictation still works. No check ever raises.
"""

from __future__ import annotations

import grp
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from enum import Enum

from . import credentials, paths, tempo
from . import settings as settings_module

logger = logging.getLogger(__name__)


class Status(Enum):
    OK = "ok"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True)
class Check:
    """The outcome of one dependency check."""

    name: str
    status: Status
    detail: str
    fix: str = ""


def _ok(name: str, detail: str) -> Check:
    return Check(name, Status.OK, detail)


def _warn(name: str, detail: str, fix: str = "") -> Check:
    return Check(name, Status.WARN, detail, fix)


def _fail(name: str, detail: str, fix: str = "") -> Check:
    return Check(name, Status.FAIL, detail, fix)


def check_input_group() -> Check:
    """Can this user read the keyboard devices the hotkeys need?"""
    try:
        groups = {grp.getgrgid(gid).gr_name for gid in os.getgroups()}
    except OSError as exc:
        return _warn("input group", f"could not read group membership: {exc}")

    if "input" in groups:
        return _ok("input group", "member of 'input'")

    readable = 0
    try:
        import evdev

        for path in evdev.list_devices():
            if os.access(path, os.R_OK):
                readable += 1
    except (ImportError, OSError):
        pass

    if readable:
        return _ok("input group", f"{readable} input device(s) are readable")
    return _fail(
        "input group",
        "not in the 'input' group, so keyboard events cannot be read",
        "sudo usermod -aG input $USER   # then log out and back in",
    )


def check_session() -> Check:
    """Report the display server, which decides how the overlay is drawn."""
    session = os.environ.get("XDG_SESSION_TYPE", "unknown")
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "unknown")
    if session == "wayland":
        if os.environ.get("DISPLAY"):
            return _ok(
                "display", f"Wayland ({desktop}) with XWayland for the overlay"
            )
        return _warn(
            "display",
            f"Wayland ({desktop}) without XWayland — the overlay cannot be "
            f"placed on top",
            "Install XWayland, or turn the overlay off in Settings",
        )
    return _ok("display", f"{session} ({desktop})")


def check_microphone() -> Check:
    """Is there anything to record from?"""
    try:
        import sounddevice as sd

        devices = [
            device for device in sd.query_devices()
            if device.get("max_input_channels", 0) > 0
        ]
    except Exception as exc:
        return _fail("microphone", f"could not query audio devices: {exc}")

    if not devices:
        return _fail(
            "microphone", "no input device found",
            "Check the desktop's sound settings",
        )
    return _ok("microphone", f"{len(devices)} input device(s) available")


def check_clipboard() -> Check:
    """Is a clipboard tool installed?"""
    from . import clipboard

    found = clipboard.available_backends()
    if not found:
        return _fail(
            "clipboard", "no clipboard tool installed",
            "sudo apt install xclip wl-clipboard",
        )
    others = ", ".join(found[1:]) or "none"
    return _ok("clipboard", f"using {found[0]} (also found: {others})")


def check_encoder() -> Check:
    """Which backend will do the speed-up?"""
    backend = tempo.available_backend()
    if backend == "ffmpeg":
        return _ok("encoder", "ffmpeg (fastest)")
    if backend == "rubberband":
        return _warn(
            "encoder",
            "ffmpeg is missing; falling back to rubberband, which is roughly "
            "four times slower",
            "sudo apt install ffmpeg",
        )
    return _warn(
        "encoder",
        "neither ffmpeg nor rubberband found — audio will be sent at its "
        "original length, costing more and taking longer",
        "sudo apt install ffmpeg",
    )


def check_tray() -> Check:
    """Will there be a tray icon?"""
    try:
        import gi

        gi.require_version("AyatanaAppIndicator3", "0.1")
        return _ok("tray", "AyatanaAppIndicator3")
    except (ImportError, ValueError):
        pass
    try:
        import gi

        gi.require_version("AppIndicator3", "0.1")
        return _ok("tray", "AppIndicator3")
    except (ImportError, ValueError):
        return _warn(
            "tray", "no indicator library, so there will be no tray icon",
            "sudo apt install gir1.2-ayatanaappindicator3-0.1",
        )


def check_google() -> Check:
    """Are the Speech-to-Text credentials usable?"""
    project = credentials.google_project()
    key_path = credentials.google_credentials_path()

    if not project:
        return _fail(
            "google speech", "GOOGLE_CLOUD_PROJECT is not set",
            f"Add it to {paths.config_dir() / '.env'}",
        )
    if not key_path:
        return _fail(
            "google speech", "GOOGLE_APPLICATION_CREDENTIALS is not set",
            f"Add it to {paths.config_dir() / '.env'}",
        )
    if not os.path.isfile(key_path):
        return _fail(
            "google speech", f"the credentials file is missing: {key_path}",
            "Point GOOGLE_APPLICATION_CREDENTIALS at the service-account JSON",
        )
    try:
        import google.cloud.speech_v2  # noqa: F401
    except ImportError as exc:
        return _fail(
            "google speech", f"the client library is missing: {exc}",
            "pip install google-cloud-speech",
        )
    primary = settings_module.get().transcription.primary_provider
    role = "asked first" if primary == "google" else "fallback"
    return _ok("google speech", f"project {project}, credentials found — {role}")


def check_deepgram() -> Check:
    """Is Deepgram configured, and is it the primary or the fallback?"""
    if credentials.deepgram_key():
        primary = settings_module.get().transcription.primary_provider
        role = (
            "asked first" if primary == "deepgram"
            else "used when Google fails"
        )
        return _ok("deepgram", f"key set — {role}")
    return _warn(
        "deepgram",
        "no key, so there is no fallback if Google is unavailable",
        f"Add DEEPGRAM_API_KEY to {paths.config_dir() / '.env'}",
    )


def check_ask() -> Check:
    """Is Ask mode ready?"""
    if not credentials.gemini_key():
        return _warn(
            "ask mode", "GEMINI_API_KEY is not set",
            f"Add it to {paths.config_dir() / '.env'}",
        )
    model = settings_module.get().ask.model
    return _ok("ask mode", f"ready, using {model}")


def check_storage() -> Check:
    """How much is stored, and is retention on?"""
    from . import storage

    current = settings_module.get()
    try:
        usage = storage.usage(current)
    except Exception as exc:
        return _warn("storage", f"could not measure: {exc}")

    summary = (
        f"{usage.recording_count} recordings "
        f"({storage.format_bytes(usage.recording_bytes)}), "
        f"{usage.transcript_count} transcripts"
    )
    if not current.storage.retention_enabled and usage.recording_bytes > 5 * 1024 ** 3:
        return _warn(
            "storage", summary + " — nothing is ever deleted automatically",
            "Settings ▸ Storage to review what could be reclaimed",
        )
    return _ok("storage", summary)


def check_hotkeys() -> Check:
    """Do the configured shortcuts parse?

    An empty Ask key is the default and means "use a double press of the dictate
    key" — not a misconfiguration.
    """
    from .hotkey import HotkeyError, parse

    hotkeys = settings_module.get().hotkeys
    resolved = []

    try:
        resolved.append(f"dictate={parse(hotkeys.transcribe, 'dictate').display}")
    except HotkeyError as exc:
        return _fail("hotkeys", f"dictate: {exc}", "Fix it in Settings ▸ Hotkeys")

    if hotkeys.ask.strip():
        try:
            resolved.append(f"ask={parse(hotkeys.ask, 'ask').display}")
        except HotkeyError as exc:
            return _fail("hotkeys", f"ask: {exc}", "Fix it in Settings ▸ Hotkeys")
    elif hotkeys.ask_double_press_ms > 0:
        resolved.append(f"ask=double press within {hotkeys.ask_double_press_ms} ms")
    else:
        return _warn(
            "hotkeys",
            ", ".join(resolved) + " — Ask mode has no trigger",
            "Set a double-press window or an Ask key in Settings ▸ Hotkeys",
        )

    return _ok("hotkeys", ", ".join(resolved))


def check_service() -> Check:
    """Is the systemd user service installed and running?"""
    if not shutil.which("systemctl"):
        return _warn("service", "systemctl not found")
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-enabled", f"{paths.APP_ID}.service"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return _warn("service", f"could not query systemd: {exc}")

    state = result.stdout.strip() or "not installed"
    if state == "enabled":
        return _ok("service", "enabled — starts with your session")
    return _warn(
        "service", f"autostart is {state}",
        f"{paths.APP_ID} install   # to start it with your session",
    )


ALL_CHECKS = (
    check_input_group,
    check_session,
    check_microphone,
    check_clipboard,
    check_encoder,
    check_tray,
    check_hotkeys,
    check_google,
    check_deepgram,
    check_ask,
    check_storage,
    check_service,
)


def run_all() -> list[Check]:
    """Run every check. A check that raises becomes a warning, never a crash."""
    results: list[Check] = []
    for check in ALL_CHECKS:
        try:
            results.append(check())
        except Exception as exc:
            logger.debug("Check %s raised: %s", check.__name__, exc, exc_info=True)
            results.append(_warn(
                check.__name__.replace("check_", ""),
                f"could not be checked: {exc}",
            ))
    return results


def format_report(results: list[Check], *, colour: bool = True) -> str:
    """Render the checks as a terminal report.

    Args:
        results: Output of ``run_all``.
        colour: Use ANSI colour. Callers writing to a pipe should pass False.

    Returns:
        The report, ending with a one-line summary.
    """
    marks = {Status.OK: "OK  ", Status.WARN: "WARN", Status.FAIL: "FAIL"}
    tints = {Status.OK: "\033[32m", Status.WARN: "\033[33m", Status.FAIL: "\033[31m"}
    reset = "\033[0m"

    lines = [f"{paths.APP_NAME} — environment check", ""]
    for check in results:
        mark = marks[check.status]
        if colour:
            mark = f"{tints[check.status]}{mark}{reset}"
        lines.append(f"  {mark}  {check.name:<15} {check.detail}")
        if check.fix and check.status is not Status.OK:
            lines.append(f"        {'':<15} → {check.fix}")

    failures = sum(1 for c in results if c.status is Status.FAIL)
    warnings = sum(1 for c in results if c.status is Status.WARN)
    lines.append("")
    if failures:
        lines.append(
            f"{failures} blocking problem(s) and {warnings} warning(s). "
            f"Fix the failures above before starting."
        )
    elif warnings:
        lines.append(
            f"Ready to run, with {warnings} optional feature(s) unavailable."
        )
    else:
        lines.append("Everything checks out.")
    return "\n".join(lines)


def has_blocking_failure(results: list[Check]) -> bool:
    """True when at least one check makes the app unusable."""
    return any(check.status is Status.FAIL for check in results)
