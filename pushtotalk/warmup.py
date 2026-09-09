"""
Pay the import cost while the user is still talking, not after.

Measured cold on this class of machine: ``scipy.signal`` takes about 4.2 s to
import and ``google.cloud.speech_v2`` about 2.3 s. Imported lazily on the first
transcription, those 6.5 s land squarely between the user releasing the hotkey
and their text appearing — more than a third of the entire latency budget, paid
once per launch, for work that has nothing to do with their audio.

So the app imports them on a background thread at startup and, because a
push-to-talk recording lasts at least the misclick window, they are almost
always resident before the first recording even ends. Nothing here changes
behaviour: every consumer still imports normally and would simply block if the
warm-up had not finished.

Design contract:
- {P} ``start()`` is called once during startup, from any thread.
- {Q} A daemon thread imports each target at most once. Failures are logged
  and never propagate — a warm-up is an optimisation, and a broken one must
  not stop the app from starting. ``wait()`` reports whether warming finished.
"""

from __future__ import annotations

import importlib
import logging
import threading
import time

logger = logging.getLogger(__name__)

# Ordered by (cost x likelihood of being needed). Silence detection runs on
# every recording; the speech client on every transcription.
_TARGETS: tuple[str, ...] = (
    "scipy.signal",
    "google.cloud.speech_v2",
    "soundfile",
)

_thread: threading.Thread | None = None
_done = threading.Event()
_lock = threading.Lock()


def start() -> None:
    """Begin warming imports in the background. Safe to call more than once."""
    global _thread
    with _lock:
        if _thread is not None:
            return
        _thread = threading.Thread(
            target=_run, name="ptt-warmup", daemon=True
        )
        _thread.start()


def _run() -> None:
    """Import each target, timing it, and record completion."""
    began = time.monotonic()
    for name in _TARGETS:
        started = time.monotonic()
        try:
            importlib.import_module(name)
        except ImportError as exc:
            # A missing optional dependency is reported by whoever actually
            # needs it, with the context to explain what stops working.
            logger.debug("Warm-up skipped %s: %s", name, exc)
            continue
        except Exception as exc:
            logger.warning("Warm-up of %s failed: %s", name, exc)
            continue
        logger.debug(
            "Warmed %s in %.0f ms", name, (time.monotonic() - started) * 1000
        )
    logger.info(
        "Background warm-up finished in %.1fs", time.monotonic() - began
    )
    _done.set()


def wait(timeout: float | None = None) -> bool:
    """Block until warming finishes.

    Args:
        timeout: Seconds to wait, or None to wait indefinitely.

    Returns:
        True if warming has completed, False if it is still running. Callers
        must treat False as "carry on anyway" — the imports will simply happen
        inline instead.
    """
    return _done.wait(timeout)


def is_ready() -> bool:
    """True once every warm-up target has been attempted."""
    return _done.is_set()


def reset_for_tests() -> None:
    """Forget that warming ran, so a test can exercise ``start()`` again."""
    global _thread
    with _lock:
        _thread = None
    _done.clear()
