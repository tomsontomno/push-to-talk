"""
Which speech provider to ask, and when to stop asking the one that keeps failing.

Google is the primary provider. When it is having a bad day the old behaviour
was to pay its full timeout on *every* chunk of *every* recording before falling
back — so a provider outage turned every dictation into a long wait, forever.

This module remembers. Three consecutive Google failures and Deepgram becomes
the primary for the next half hour; after that Google is tried again. The state
is visible so the tray can show which mode is in effect, because a user who
cannot tell why transcription suddenly feels different will assume the app is
broken.

Two distinctions do the work:

- **An empty result is not a failure.** If nobody spoke, both providers
  correctly return nothing. Counting that as a Google fault would flip the app
  into fallback mode because the user pressed the key by accident.
- **Only transport and service errors count.** A malformed request or a bad
  credential would fail identically on the fallback, so those do not trip it
  either — they are reported instead.

Design contract:
- {P} Any thread may call any function here.
- {Q} ``preferred_order()`` returns the providers to try, in order. State
  transitions are logged once, at the moment they happen, never per chunk.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

# Consecutive Google failures before Deepgram takes over as primary.
FAILURES_BEFORE_FALLBACK = 3

# How long Deepgram stays primary before Google is tried again.
FALLBACK_MINUTES = 30.0


class Mode(Enum):
    """Which provider is currently primary."""

    PRIMARY = "google"
    FALLBACK = "deepgram"


@dataclass(frozen=True)
class RouterState:
    """A snapshot, for the tray and the settings window."""

    mode: Mode
    consecutive_failures: int
    seconds_remaining: float
    reason: str

    @property
    def in_fallback(self) -> bool:
        return self.mode is Mode.FALLBACK


_lock = threading.Lock()
_failures = 0
_fallback_until = 0.0
_reason = ""


def preferred_order(*, google_available: bool, deepgram_available: bool,
                    primary: str = "google") -> list[str]:
    """Return the providers to try for the next chunk, in order.

    Args:
        google_available: True when Google credentials are configured.
        deepgram_available: True when Deepgram is enabled and holds a key.
        primary: Which provider the user wants asked first. Anything other
            than ``"deepgram"`` means Google, so an unexpected value degrades
            to the historical behaviour rather than to no provider at all.

    Returns:
        Provider names, best first. Empty when neither is usable.

    The failure window only ever demotes *Google*: it exists because Google's
    timeout is what used to be paid per chunk during an outage. With Deepgram
    chosen as primary there is nothing for it to do, and Google is already
    second.
    """
    if not deepgram_available:
        return ["google"] if google_available else []
    if not google_available:
        return ["deepgram"]

    if primary == "deepgram":
        return ["deepgram", "google"]
    if _in_fallback_window():
        return ["deepgram", "google"]
    return ["google", "deepgram"]


def _in_fallback_window() -> bool:
    """True while the fallback window is open, expiring it if it has passed."""
    global _fallback_until, _failures, _reason
    with _lock:
        if _fallback_until <= 0.0:
            return False
        if time.monotonic() < _fallback_until:
            return True
        _fallback_until = 0.0
        _failures = 0
        _reason = ""
    logger.info(
        "Fallback window expired — trying Google again as the primary provider"
    )
    return False


def record_success(provider: str) -> None:
    """Note that ``provider`` returned usable text.

    A Google success clears the failure count and ends fallback mode early:
    the provider is demonstrably working again, so there is no reason to keep
    routing around it for the rest of the window.
    """
    global _failures, _fallback_until, _reason
    if provider != "google":
        return
    with _lock:
        had_failures = _failures
        was_fallback = _fallback_until > 0.0
        _failures = 0
        _fallback_until = 0.0
        _reason = ""
    if was_fallback:
        logger.info("Google answered again — leaving fallback mode")
    elif had_failures:
        logger.debug("Google recovered after %d failure(s)", had_failures)


def record_failure(provider: str, detail: str) -> None:
    """Note that ``provider`` could not answer.

    Args:
        provider: Provider name.
        detail: Short reason, used in the log and the tray tooltip.

    Only Google failures are counted; a Deepgram failure has nowhere to fall
    back to, so there is no decision to make.
    """
    global _failures, _fallback_until, _reason
    if provider != "google":
        return

    with _lock:
        _failures += 1
        count = _failures
        already = _fallback_until > 0.0
        if count >= FAILURES_BEFORE_FALLBACK and not already:
            _fallback_until = time.monotonic() + FALLBACK_MINUTES * 60.0
            _reason = detail
            tripped = True
        else:
            tripped = False

    if tripped:
        logger.warning(
            "Google failed %d times in a row (%s) — using Deepgram as the "
            "primary provider for the next %.0f minutes",
            count, detail, FALLBACK_MINUTES,
        )
    else:
        logger.debug(
            "Google failure %d/%d: %s", count, FAILURES_BEFORE_FALLBACK, detail
        )


def state() -> RouterState:
    """Return the current routing state."""
    in_fallback = _in_fallback_window()
    with _lock:
        remaining = max(0.0, _fallback_until - time.monotonic()) if in_fallback else 0.0
        return RouterState(
            mode=Mode.FALLBACK if in_fallback else Mode.PRIMARY,
            consecutive_failures=_failures,
            seconds_remaining=remaining,
            reason=_reason,
        )


def describe() -> str:
    """One line describing the routing state, for a tooltip or status line."""
    current = state()
    if not current.in_fallback:
        if current.consecutive_failures:
            return (
                f"Google ({current.consecutive_failures} recent failure"
                f"{'s' if current.consecutive_failures != 1 else ''})"
            )
        return "Google"
    minutes = current.seconds_remaining / 60.0
    return (
        f"Deepgram — Google failed {FAILURES_BEFORE_FALLBACK} times "
        f"({current.reason or 'no detail'}); retrying it in {minutes:.0f} min"
    )


def reset() -> None:
    """Clear all routing state. Used by tests and by a manual provider reset."""
    global _failures, _fallback_until, _reason
    with _lock:
        _failures = 0
        _fallback_until = 0.0
        _reason = ""
