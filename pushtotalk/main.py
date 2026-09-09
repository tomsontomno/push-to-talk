"""
Process startup: logging, the single-instance lock, signals, and the main loop.

Two decisions here are worth stating outright.

**The single-instance lock is an abstract unix socket**, not a PID file. The
kernel releases an abstract socket the moment the process dies, however it
dies, so there is no such thing as a stale lock — no "is this PID still alive?"
guessing, and no case where a hard kill leaves the app unable to start again.
The previous implementation read a PID file and *killed whatever it named*,
which is only correct as long as no unrelated process has since been given that
PID.

**The overlay needs X11, so GTK is asked for it.** GNOME's compositor does not
give ordinary Wayland clients the always-on-top, click-through window hints an
overlay needs. Under XWayland those hints work, and every other part of the app
is display-server agnostic. The variable is only set if the caller has not
chosen a backend themselves.

Design contract:
- {P} Called once per process, before GTK windows exist.
- {Q} ``run()`` returns a shell exit status: 0 on a clean exit, 1 on a startup
  failure that was logged with its cause, 2 when another instance holds the
  lock. Logs go to the state directory and to stdout for the journal.
"""

from __future__ import annotations

import contextlib
import logging
import os
import pathlib
import signal
import socket
import sys
import time
from logging.handlers import RotatingFileHandler

from . import paths

logger = logging.getLogger(__name__)

# Abstract unix sockets live in their own namespace, outside the filesystem,
# and are reclaimed automatically when the owning process exits.
_LOCK_ADDRESS = f"\0{paths.APP_ID}-{os.getuid()}"

_LOG_BYTES = 2 * 1024 * 1024
_LOG_BACKUPS = 3

_lock_socket: socket.socket | None = None


def setup_logging(verbose: bool = False) -> None:
    """Send logs to a rotating file and to stdout.

    The file records INFO by default. The previous build logged DEBUG there,
    including one line per input device every five seconds, which rotated the
    whole log away roughly once a day and destroyed the history exactly when a
    bug report needed it. ``--verbose`` turns DEBUG back on deliberately.

    Args:
        verbose: Log at DEBUG instead of INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S"
    ))
    root.addHandler(console)
    # Not every stream can be reconfigured (a pipe under systemd, for
    # example); journald still receives the lines either way.
    with contextlib.suppress(AttributeError, OSError):
        sys.stdout.reconfigure(line_buffering=True)

    try:
        paths.ensure_dir(paths.state_dir())
        handler = RotatingFileHandler(
            paths.log_file(), maxBytes=_LOG_BYTES, backupCount=_LOG_BACKUPS,
            encoding="utf-8",
        )
        handler.setLevel(level)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)s:%(lineno)d: %(message)s"
        ))
        root.addHandler(handler)
    except OSError as exc:
        logging.warning(
            "Logging to a file is unavailable (%s); console only", exc
        )

    # Third-party libraries are chatty at DEBUG and drown out our own lines.
    for noisy in ("urllib3", "google", "grpc", "httpx", "httpcore", "anthropic"):
        logging.getLogger(noisy).setLevel(max(level, logging.WARNING))


def acquire_lock() -> bool:
    """Claim the single-instance lock.

    Returns:
        True if this process now owns it, False if another instance does. The
        socket is held for the process lifetime and released by the kernel on
        exit, so there is never a stale lock to clean up.
    """
    global _lock_socket
    handle = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        handle.bind(_LOCK_ADDRESS)
    except OSError:
        handle.close()
        return False
    _lock_socket = handle
    _write_pid()
    return True


def _write_pid() -> None:
    """Record our PID so ``--replace`` can find the running instance.

    Advisory only: the lock is the socket. A missing or stale PID file costs
    nothing because a replace attempt confirms the lock afterwards either way.
    """
    try:
        paths.ensure_dir(paths.runtime_dir())
        paths.lock_file().write_text(str(os.getpid()), encoding="utf-8")
    except OSError as exc:
        logger.debug("Could not write the PID file: %s", exc)


def _running_pid() -> int | None:
    """Read the PID of the instance that holds the lock, if it recorded one."""
    try:
        raw = paths.lock_file().read_text(encoding="utf-8").strip()
        pid = int(raw)
    except (OSError, ValueError):
        return None
    return pid if pid > 0 and pid != os.getpid() else None


def _is_our_process(pid: int) -> bool:
    """True when ``pid`` really is another instance of this app, owned by us.

    A PID file can outlive the process that wrote it — a failed ``initialize()``
    returns without removing it, and the fallback lock location is not on
    tmpfs — while the kernel hands the number out again. Signalling whatever
    holds it now would kill an unrelated process of the user's, so the identity
    is checked rather than assumed.

    The match is case-insensitive because the check is against a *path*, and a
    checkout directory is spelled however its owner spelled it: a tree named
    ``PushToTalk`` does not contain the lowercase app id, so an exact match
    called a perfectly live instance stale.

    Requiring a Python interpreter as well keeps the substring from matching an
    editor that merely has a file from the project open.

    Deliberately *not* matched: a bare ``run.py``. Every second Python project
    has one — this machine runs another app's ``run.py`` right now — and after
    PID reuse that would signal it, which is the very thing this check exists to
    prevent. The app id, in any casing, is the only accepted evidence.
    """
    try:
        if os.stat(f"/proc/{pid}").st_uid != os.getuid():
            return False
        cmdline = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().lower()
        executable = os.path.basename(os.readlink(f"/proc/{pid}/exe"))
    except OSError:
        return False
    if not executable.startswith("python"):
        return False
    return paths.APP_ID.encode() in cmdline


def replace_running(timeout: float = 6.0) -> bool:
    """Ask a running instance to quit, then take the lock.

    Sends SIGTERM — never SIGKILL — so the other process saves any recording in
    progress before exiting.

    Args:
        timeout: How long to wait for the lock to become free.

    Returns:
        True once the lock is held by this process.
    """
    # A free lock proves there is nothing to take over from, whatever some
    # leftover PID file claims. Check before signalling anything.
    if acquire_lock():
        logger.debug("Nothing was running; took the lock directly")
        return True

    pid = _running_pid()
    if pid is None:
        return acquire_lock()

    if not _is_our_process(pid):
        # Reaching here means the lock itself is held — the early acquire_lock()
        # failed — so an instance really is running; only *which* pid it is
        # could not be confirmed. Deleting the PID file here would throw away a
        # live instance's record and leave nothing to signal next time, so wait
        # for the lock to free instead of guessing.
        logger.warning(
            "Could not confirm that pid %d in %s is this app; waiting for the "
            "lock instead of signalling it",
            pid, paths.lock_file(),
        )
        return _wait_for_lock(timeout)

    try:
        os.kill(pid, signal.SIGTERM)
        logger.info("Asked the running instance (pid %d) to exit", pid)
    except ProcessLookupError:
        logger.info("The recorded instance (pid %d) is already gone", pid)
    except PermissionError:
        logger.error("Not allowed to signal pid %d", pid)
        return False

    return _wait_for_lock(timeout)


def _wait_for_lock(timeout: float) -> bool:
    """Poll until the lock frees up, or give up after ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if acquire_lock():
            return True
        time.sleep(0.15)

    logger.error("The running instance did not exit within %.0fs", timeout)
    return False


def run(*, verbose: bool = False, replace: bool = False) -> int:
    """Start the application and run the GTK main loop.

    Args:
        verbose: Log at DEBUG.
        replace: Ask an already-running instance to exit and take over.

    Returns:
        A shell exit status.
    """
    # Must precede the GTK import: the backend is chosen at import time.
    os.environ.setdefault("GDK_BACKEND", "x11")

    setup_logging(verbose)

    if not (replace_running() if replace else acquire_lock()):
        logger.error(
            "%s is already running. Use --replace to take over, or quit it "
            "from the tray icon.", paths.APP_NAME,
        )
        return 2

    import gi

    gi.require_version("Gtk", "3.0")
    from gi.repository import GLib, Gtk

    GLib.set_prgname(paths.APP_ID)
    GLib.set_application_name(paths.APP_NAME)

    from . import __version__
    from .app import App

    logger.info("%s %s starting (pid %d)", paths.APP_NAME, __version__, os.getpid())

    application = App()
    try:
        application.initialize()
    except Exception as exc:
        logger.critical("Could not start: %s", exc, exc_info=True)
        _print_startup_help(exc)
        # Without this the PID file outlives the process — no microphone or an
        # unreadable keyboard is routine at login — and the next --replace
        # would signal whatever inherited the number.
        _release_pid()
        return 1

    def handle_signal(*_args) -> bool:
        logger.info("Signal received; shutting down")
        application.shutdown()
        return False

    GLib.unix_signal_add(GLib.PRIORITY_HIGH, signal.SIGINT, handle_signal)
    GLib.unix_signal_add(GLib.PRIORITY_HIGH, signal.SIGTERM, handle_signal)

    try:
        Gtk.main()
    except KeyboardInterrupt:
        logger.info("Interrupted; shutting down")
        application.shutdown()
    finally:
        _release_pid()

    logger.info("%s exited", paths.APP_NAME)
    return 0


def _print_startup_help(exc: Exception) -> None:
    """Point at ``doctor`` when startup fails, since it names the fix."""
    print(f"\n{paths.APP_NAME} could not start: {exc}\n", file=sys.stderr)
    print(f"Run '{paths.APP_ID} doctor' to see what is missing.\n", file=sys.stderr)


def _release_pid() -> None:
    """Remove our PID file. The socket lock is released by the kernel."""
    try:
        path = paths.lock_file()
        if not path.is_file():
            return
        if path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            path.unlink()
    except OSError as exc:
        logger.debug("Could not remove the PID file: %s", exc)


def main() -> int:
    """Entry point used by the console script and ``python -m pushtotalk``."""
    from .cli import dispatch

    return dispatch(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
