"""
The command line: run it, check it, install it, or query it.

Running with no arguments starts the app, so the command is the same whether it
comes from a terminal, a desktop file, or systemd. The other subcommands exist
so that the things a user needs — diagnosing a broken setup, making it start
with the session, reading back yesterday's transcripts — do not require finding
the right file to edit by hand.

``install`` writes the desktop entry and the systemd user unit generated from
the *actual* interpreter and package location in use, rather than a template
with a path to correct by hand. That is what makes this an application you
install rather than a script you remember how to launch.

Design contract:
- {P} ``dispatch`` receives the argument list without the program name.
- {Q} Returns a shell exit status. Every subcommand prints what it did or why
  it could not; none raises past this boundary.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__, paths

logger = logging.getLogger(__name__)

_DESKTOP_NAME = f"{paths.APP_ID}.desktop"
_SERVICE_NAME = f"{paths.APP_ID}.service"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog=paths.APP_ID,
        description=(
            "Hold a shortcut, speak, and the text lands on your clipboard. "
            "A second shortcut answers a spoken question instead."
        ),
    )
    parser.add_argument(
        "--version", action="version",
        version=f"{paths.APP_NAME} {__version__}",
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser(
        "run", help="start the app (this is the default)"
    )
    run_parser.add_argument(
        "-v", "--verbose", action="store_true", help="log at debug level"
    )
    run_parser.add_argument(
        "--replace", action="store_true",
        help="ask a running instance to exit, then take over",
    )

    subparsers.add_parser(
        "doctor", help="check everything the app depends on"
    )

    install_parser = subparsers.add_parser(
        "install", help="add the desktop entry and start it with your session"
    )
    install_parser.add_argument(
        "--no-service", action="store_true",
        help="write the desktop entry only, without the autostart service",
    )

    subparsers.add_parser(
        "uninstall", help="remove the desktop entry and the service"
    )

    history_parser = subparsers.add_parser(
        "history", help="print recent transcripts"
    )
    history_parser.add_argument(
        "-n", "--limit", type=int, default=10, help="how many to show"
    )
    history_parser.add_argument(
        "--full", action="store_true", help="print the whole text of each"
    )

    subparsers.add_parser(
        "copy-last",
        help="put the most recent transcript back on the clipboard",
    )

    stats_parser = subparsers.add_parser(
        "stats", help="how much you have dictated, and how fast you talk"
    )
    stats_parser.add_argument(
        "-n", "--limit", type=int, default=500,
        help="how many recent recordings to include",
    )

    subparsers.add_parser(
        "paths", help="print where settings, logs and recordings live"
    )
    return parser


def dispatch(argv: list[str]) -> int:
    """Parse arguments and run the requested subcommand."""
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "run"

    if command == "run":
        from .main import run

        return run(
            verbose=getattr(args, "verbose", False),
            replace=getattr(args, "replace", False),
        )
    if command == "doctor":
        return _doctor()
    if command == "install":
        return _install(with_service=not args.no_service)
    if command == "uninstall":
        return _uninstall()
    if command == "history":
        return _history(args.limit, args.full)
    if command == "copy-last":
        return _copy_last()
    if command == "stats":
        return _stats(args.limit)
    if command == "paths":
        return _paths()

    parser.print_help()
    return 1


# ── subcommands ──────────────────────────────────────────────────────────


def _doctor() -> int:
    """Run every environment check and print the report."""
    from . import doctor
    from .main import setup_logging

    setup_logging(verbose=False)
    logging.getLogger().setLevel(logging.ERROR)  # the report is the output

    results = doctor.run_all()
    print(doctor.format_report(results, colour=sys.stdout.isatty()))
    return 1 if doctor.has_blocking_failure(results) else 0


def _launch_command() -> str:
    """The command that starts this app, as installed right now.

    Prefers the console script when it is on PATH; otherwise falls back to the
    interpreter currently running, so a checkout used directly still produces a
    working desktop entry.
    """
    script = shutil.which(paths.APP_ID)
    if script:
        return script
    return f"{sys.executable} -m {__package__}"


def _desktop_entry() -> str:
    """The .desktop file contents."""
    return "\n".join((
        "[Desktop Entry]",
        "Type=Application",
        f"Name={paths.APP_NAME}",
        "Comment=Speak, and the text lands on your clipboard",
        f"Exec={_launch_command()} run --replace",
        "Icon=audio-input-microphone",
        "Terminal=false",
        "Categories=Utility;Audio;AudioVideo;",
        "Keywords=voice;dictation;transcribe;speech;clipboard;",
        "StartupNotify=false",
        "X-GNOME-Autostart-Delay=3",
        "",
    ))


def _service_unit() -> str:
    """The systemd user unit contents."""
    return "\n".join((
        "[Unit]",
        f"Description={paths.APP_NAME} — voice to clipboard",
        "After=graphical-session.target",
        "PartOf=graphical-session.target",
        "",
        "[Service]",
        "Type=simple",
        f"ExecStart={_launch_command()} run --replace",
        "Restart=on-failure",
        "RestartSec=5",
        # The overlay needs the X11 hints XWayland provides; see main.run().
        "Environment=GDK_BACKEND=x11",
        "",
        "[Install]",
        "WantedBy=graphical-session.target",
        "",
    ))


def _install(*, with_service: bool) -> int:
    """Write the desktop entry and optionally enable the user service."""
    try:
        applications = paths.ensure_dir(
            Path(os.environ.get(
                "XDG_DATA_HOME", Path.home() / ".local" / "share"
            )) / "applications"
        )
        desktop_path = applications / _DESKTOP_NAME
        desktop_path.write_text(_desktop_entry(), encoding="utf-8")
        desktop_path.chmod(0o644)
        print(f"Desktop entry written to {desktop_path}")
    except OSError as exc:
        print(f"Could not write the desktop entry: {exc}", file=sys.stderr)
        return 1

    if not with_service:
        print("Skipped the autostart service (--no-service).")
        return 0

    if not shutil.which("systemctl"):
        print(
            "systemctl was not found, so autostart was not configured.",
            file=sys.stderr,
        )
        return 0

    try:
        unit_dir = paths.ensure_dir(
            Path(os.environ.get(
                "XDG_CONFIG_HOME", Path.home() / ".config"
            )) / "systemd" / "user"
        )
        unit_path = unit_dir / _SERVICE_NAME
        unit_path.write_text(_service_unit(), encoding="utf-8")
        print(f"Service unit written to {unit_path}")
    except OSError as exc:
        print(f"Could not write the service unit: {exc}", file=sys.stderr)
        return 1

    for command, description in (
        (["systemctl", "--user", "daemon-reload"], "reloading systemd"),
        (["systemctl", "--user", "enable", "--now", _SERVICE_NAME],
         "enabling the service"),
    ):
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=25)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"Problem {description}: {exc}", file=sys.stderr)
            return 1
        if result.returncode != 0:
            print(
                f"Problem {description}: {result.stderr.strip()}",
                file=sys.stderr,
            )
            return 1

    print(f"{paths.APP_NAME} is installed and will start with your session.")
    print(f"Check it any time with: {paths.APP_ID} doctor")
    return 0


def _uninstall() -> int:
    """Disable the service and remove both installed files."""
    if shutil.which("systemctl"):
        for command in (
            ["systemctl", "--user", "disable", "--now", _SERVICE_NAME],
            ["systemctl", "--user", "daemon-reload"],
        ):
            try:
                subprocess.run(command, capture_output=True, text=True, timeout=25)
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"Could not run systemctl: {exc}", file=sys.stderr)

    removed = 0
    for path in (
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        / "applications" / _DESKTOP_NAME,
        Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
        / "systemd" / "user" / _SERVICE_NAME,
    ):
        try:
            if path.is_file():
                path.unlink()
                print(f"Removed {path}")
                removed += 1
        except OSError as exc:
            print(f"Could not remove {path}: {exc}", file=sys.stderr)

    if not removed:
        print("Nothing to remove.")
    print(
        "Your settings, recordings and transcripts were left untouched.\n"
        f"They live under {paths.config_dir()} and "
        f"{paths.default_recordings_dir().parent}."
    )
    return 0


def _copy_last() -> int:
    """Re-copy the newest archived transcript.

    Deliberately does not go through the running instance: it reads the archive
    and writes the clipboard itself, so it works from a shell, a keyboard
    shortcut or a script whether or not the app is up.

    Returns:
        0 when the text reached the clipboard, 1 when there was nothing to copy
        or the clipboard refused it.
    """
    from . import archive, clipboard, settings as settings_module

    settings = settings_module.get()
    entry = archive.last_transcript(settings)
    if entry is None:
        print("Nothing archived yet — nothing to copy.", file=sys.stderr)
        return 1

    text = str(entry.get("text", ""))
    if not clipboard.copy(text):
        print("The clipboard refused the text.", file=sys.stderr)
        return 1

    words = int(entry.get("word_count") or len(text.split()))
    print(f"Copied {words} words from {entry.get('timestamp', 'an earlier run')}.")
    return 0


def _history(limit: int, full: bool) -> int:
    """Print recent transcripts."""
    from . import archive
    from . import settings as settings_module

    entries = archive.recent(settings_module.get(), limit=max(1, limit))
    if not entries:
        print("Nothing archived yet.")
        return 0

    for entry in entries:
        stamp = str(entry.get("timestamp", "?"))
        words = entry.get("word_count", 0)
        kind = entry.get("kind", "transcript")
        text = str(entry.get("text", "")).strip()
        if not full:
            flat = " ".join(text.split())
            text = flat[:110] + "…" if len(flat) > 110 else flat
        marker = "" if kind == "transcript" else f" [{kind}]"
        print(f"\n{stamp}{marker}  ({words} words)")
        print(text)
    print()
    return 0


def _stats(limit: int) -> int:
    """Print aggregate speaking statistics from the transcript archive."""
    from . import archive, stats
    from . import settings as settings_module

    entries = archive.recent(settings_module.get(), limit=max(1, limit))
    if not entries:
        print("Nothing archived yet.")
        return 0

    rolled = stats.summarise(entries)
    if not rolled["recordings"]:
        print(
            f"None of the {rolled['skipped']} most recent transcripts carry "
            f"statistics yet — they are recorded from now on."
        )
        return 0

    def clock(seconds: float) -> str:
        total = int(seconds)
        return f"{total // 3600}h {total % 3600 // 60:02d}m"

    print(f"Across the last {rolled['recordings']} recording(s):")
    print(f"  recorded            {clock(rolled['recorded_seconds'])}")
    print(f"  actually speaking   {clock(rolled['speech_seconds'])}")
    print(f"  silence removed     {clock(rolled['silence_removed_seconds'])}")
    print(f"  uploaded            {clock(rolled['uploaded_seconds'])}")
    print(f"  words               {rolled['words']:,}")
    if rolled["words_per_minute_speaking"]:
        print(f"  speaking rate       {rolled['words_per_minute_speaking']:.0f} wpm")
        print(
            f"  including pauses    "
            f"{rolled['words_per_minute_recorded']:.0f} wpm"
        )
    if rolled["skipped"]:
        print(
            f"\n  {rolled['skipped']} older transcript(s) have no statistics "
            f"and are not counted."
        )
    return 0


def main_entry() -> int:
    """Console-script entry point declared in pyproject.toml."""
    return dispatch(sys.argv[1:])


def _paths() -> int:
    """Print every location the app uses."""
    from . import settings as settings_module

    current = settings_module.get()
    for name, value in (
        ("settings", paths.settings_file()),
        ("log", paths.log_file()),
        ("recordings", current.storage.recordings_dir),
        ("transcripts", current.storage.transcripts_dir),
        ("cache", paths.cache_dir()),
        ("icons", paths.icon_dir()),
    ):
        print(f"{name:<12} {value}")
    return 0
