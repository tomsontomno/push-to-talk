"""
The single source of truth for everything the user can configure.

One validated document lives at ``$XDG_CONFIG_HOME/pushtotalk/settings.json``
and is written atomically. Secrets never enter it: API keys and Google
credentials are read from the environment (or a ``.env`` file) so the settings
file stays safe to copy, diff, and back up.

Reading a malformed document is *not* fatal. A file that cannot be parsed is
preserved beside the original as ``settings.json.corrupt-<timestamp>`` and the
defaults are used, because losing a config is recoverable while refusing to
start costs the user their push-to-talk key.

Design contract:
- {P} Callers hold no lock; the config directory is creatable.
- {Q} ``get()`` always returns a fully populated, range-checked ``Settings``.
  Every value read from disk is coerced to its declared type and clamped to a
  usable range; every rejection is logged with the offending value.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar
from collections.abc import Callable, Mapping, Sequence

from . import paths

logger = logging.getLogger(__name__)

# Bumped whenever the on-disk shape changes in a way that needs migration.
SCHEMA_VERSION = 9

# The synchronous Google recognize endpoint refuses audio over 60 seconds, and a
# chunk longer than this would fail rather than merely be slow. 58 leaves margin
# for encoder rounding while staying under the documented limit.
# Providers that may be asked first.
PROVIDERS = ("google", "deepgram")

MAX_CHUNK_SECONDS = 58.0

# Fastest playback offered. Past 2.0x, accuracy degrades sharply rather than
# gracefully — see SpeedSettings for the measurements behind this number.
MAX_SPEED = 2.0

# Defaults that were superseded, per schema version, as
# ``(section, key): (old_default, new_default)``.
#
# A settings file records a value whether the user chose it or it was simply the
# default at the time. Those two cases need opposite treatment when a default
# changes: a deliberate choice must survive the upgrade, while a stale default
# should follow it. Comparing against the *old default* separates them — a value
# that still equals what the app used to write was never chosen, so it moves;
# anything else was, so it stays.
def _superseded_defaults() -> dict[int, dict[tuple[str, str], tuple[Any, Any]]]:
    """Old default → new default, per schema version.

    A function rather than a module constant so it can reference the prompt
    text defined further down, without the whole file having to be ordered
    around this table.
    """
    return {
        3: {
            # Extended so that a whole "8" on the overlay has already passed it.
            ("audio", "misclick_seconds"): (6.0, 7.9),
            # Ask moved to a double press of the dictate key: one global shortcut
            # instead of two, and no letter key that moves between layouts.
            ("hotkeys", "ask"): ("<ctrl>+<shift>+a", ""),
        },
        9: {
            # Measured: Google answers under 8s in 96.7% of calls and the rest
            # take 60s+, with nothing in between. Waiting 25s for a stuck call
            # only delays the fallback.
            ("transcription", "provider_timeout_seconds"): (25.0, 12.0),
        },
        8: {
            # Measured at ~1.8x faster than 4 (median of interleaved repeats),
            # with no error at any level caused by concurrency. A value the user
            # picked themselves does not equal the old default, so it stays.
            ("transcription", "max_concurrent_chunks"): (4, 10),
        },
        6: {
            # Measured on six recordings: 2.0x costs roughly four times the word
            # error rate of 1.5x, to save a further 25% of upload time. Not a
            # trade worth making by default. A speed the user picked themselves
            # does not equal the old default, so it survives untouched.
            ("speed", "speed"): (2.0, 1.5),
        },
        5: {
            # The first Ask prompt asked for brevity but did not define it, and the
            # model answered a casual spoken question with a bulleted breakdown.
            # This one states the length outright and forbids markdown, because the
            # answer is pasted into whatever the user is typing in.
            ("ask", "system_prompt"): (_LEGACY_ASK_PROMPT_V4, DEFAULT_ASK_PROMPT),
        },
    }

# Keys dropped from the schema, per version. Removed on load so a settings file
# written by an older build does not keep a knob the app no longer honours.
_REMOVED_KEYS: dict[int, tuple[tuple[str, str], ...]] = {
    7: (
        # Declared, coerced and written to settings.json, but read by nothing:
        # there was no playback code and no sound to play. A switch that does
        # nothing is worse than no switch, so the key goes rather than gaining
        # an implementation nobody asked for.
        ("interface", "sound_feedback"),
    ),
    5: (
        # The billing-increment fit. Google Speech-to-Text v2 bills on a
        # one-second grid — measured via `total_billed_duration` — so there was
        # no boundary to dodge and nothing for it to save.
        ("speed", "quantum_fit_enabled"),
        ("speed", "quantum_seconds"),
        ("speed", "quantum_tolerance"),
        ("speed", "max_extra_speed"),
    ),
}

_LEGACY_ASK_PROMPT_V4 = (
    "You are answering a question that was spoken aloud and transcribed, so "
    "expect transcription noise and read through it. Answer the question "
    "itself — directly, in the language it was asked in. Lead with the answer, "
    "then only the context that changes what the reader would do. No preamble, "
    "no restating the question, no offers of further help. Plain prose; use a "
    "short list only when the answer really is a set of items. If the question "
    "is ambiguous, answer the most likely reading and say in one line what you "
    "assumed. The answer is pasted straight into whatever the user is typing "
    "in, so keep it tight."
)

T = TypeVar("T")


def _migrate_document(data: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Bring an older settings document up to the current schema.

    Args:
        data: The decoded document, of any schema version.

    Returns:
        ``(document, notes)`` — a copy with superseded defaults advanced, and a
        human-readable note for each value that moved. Values the user actually
        chose are left exactly as they are.
    """
    try:
        version = int(data.get("schema_version") or 0)
    except (TypeError, ValueError):
        version = 0
    if version >= SCHEMA_VERSION:
        return dict(data), []

    document = {
        key: (dict(value) if isinstance(value, Mapping) else value)
        for key, value in data.items()
    }
    notes: list[str] = []

    superseded = _superseded_defaults()
    for target in sorted(superseded):
        if version >= target:
            continue
        for (section, key), (old, new) in superseded[target].items():
            values = document.get(section)
            if not isinstance(values, dict) or key not in values:
                continue
            if values[key] != old:
                continue  # the user chose this; leave it alone
            values[key] = new
            notes.append(
                f"{section}.{key}: {old!r} was the old default and is now "
                f"{new!r}"
            )

    for target in sorted(_REMOVED_KEYS):
        if version >= target:
            continue
        for section, key in _REMOVED_KEYS[target]:
            values = document.get(section)
            if isinstance(values, dict) and key in values:
                del values[key]
                notes.append(f"{section}.{key}: no longer used, removed")

    if notes:
        logger.info(
            "Settings upgraded from schema %d to %d", version, SCHEMA_VERSION
        )
    return document, notes


# ─────────────────────────── coercion helpers ────────────────────────────
#
# Every helper has the same contract:
#   {P} `data` is a mapping decoded from JSON; `default` is already valid.
#   {Q} Returns a value of the declared type inside the declared range. A
#       present-but-unusable value is logged (never silently dropped) and the
#       default is returned instead.


def _note(notes: list[str], message: str) -> None:
    """Record a normalisation decision so the caller can surface it."""
    notes.append(message)
    logger.warning("settings: %s", message)


def _get_str(
    data: Mapping[str, Any], key: str, default: str, notes: list[str],
    *, choices: Sequence[str] | None = None,
) -> str:
    if key not in data:
        return default
    value = data[key]
    if not isinstance(value, str):
        _note(notes, f"{key}: expected text, got {value!r} — using {default!r}")
        return default
    value = value.strip()
    if choices is not None and value not in choices:
        _note(
            notes,
            f"{key}: {value!r} is not one of {list(choices)} — using {default!r}",
        )
        return default
    return value


def _get_bool(
    data: Mapping[str, Any], key: str, default: bool, notes: list[str]
) -> bool:
    if key not in data:
        return default
    value = data[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in _TRUTHY | _FALSY:
        return value.strip().lower() in _TRUTHY
    _note(notes, f"{key}: expected true/false, got {value!r} — using {default}")
    return default


_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _get_number(
    data: Mapping[str, Any], key: str, default: float, notes: list[str],
    *, low: float, high: float, cast: Callable[[float], T] = float,
) -> T:
    if key not in data:
        return cast(default)
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _note(notes, f"{key}: expected a number, got {value!r} — using {default}")
        return cast(default)
    if value < low or value > high:
        clamped = min(max(float(value), low), high)
        _note(notes, f"{key}: {value} outside [{low}, {high}] — clamped to {clamped}")
        return cast(clamped)
    # Round floats at the boundary. A spin button stepping by 0.05 accumulates
    # binary error, and a settings file reading "1.3999999999999995" looks
    # broken even though it behaves identically.
    if cast is float:
        return cast(round(float(value), 4))
    return cast(value)


def _get_path(
    data: Mapping[str, Any], key: str, default: Path, notes: list[str]
) -> Path:
    if key not in data:
        return default
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        _note(notes, f"{key}: expected a path, got {value!r} — using {default}")
        return default
    return Path(value).expanduser()


def _get_str_list(
    data: Mapping[str, Any], key: str, default: list[str], notes: list[str]
) -> list[str]:
    if key not in data:
        return list(default)
    value = data[key]
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",")]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        _note(notes, f"{key}: expected a list of text, got {value!r} — using {default}")
        return list(default)
    cleaned = [v.strip() for v in value if v and v.strip()]
    if not cleaned:
        _note(notes, f"{key}: list was empty — using {default}")
        return list(default)
    return cleaned


def _section(data: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """Return the sub-mapping at ``key``, or an empty mapping if absent/invalid."""
    value = data.get(key)
    return value if isinstance(value, Mapping) else {}


# ───────────────────────────── audio capture ─────────────────────────────


@dataclass(frozen=True)
class AudioSettings:
    """Microphone capture and the misclick guard."""

    # Substring of the input device name, or "" for the system default.
    input_device: str = ""
    sample_rate: int = 16000
    # A recording stopped before this many seconds is discarded outright.
    # 7.9 rather than a round 8: the overlay counts in whole seconds, so by the
    # time it reads "8" the recording has passed the threshold and is kept.
    # At exactly 8.0 a displayed 8 would be ambiguous.
    misclick_seconds: float = 7.9
    # Keep capturing for this long after the stop key. Nobody releases a key
    # exactly on the last syllable, and the press itself travels through evdev
    # and the GTK loop before anything happens — so without a tail the end of
    # the sentence is simply never recorded. Cheap insurance: half a second of
    # audio costs a fraction of a cent and is trimmed as silence anyway when
    # there is nothing in it.
    tail_seconds: float = 0.5
    # Hard ceiling so a forgotten hotkey cannot fill the disk.
    max_recording_minutes: float = 90.0
    # How often captured audio is forced out to disk.
    flush_seconds: float = 3.0
    # Continuous digital silence before the dead-mic alarm fires.
    dead_mic_alarm_seconds: float = 3.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], notes: list[str]) -> AudioSettings:
        return cls(
            input_device=_get_str(data, "input_device", "", notes),
            sample_rate=_get_number(
                data, "sample_rate", 16000, notes,
                low=8000, high=48000, cast=int,
            ),
            tail_seconds=_get_number(
                data, "tail_seconds", 0.5, notes, low=0.0, high=3.0
            ),
            misclick_seconds=_get_number(
                data, "misclick_seconds", 7.9, notes, low=0.0, high=60.0
            ),
            max_recording_minutes=_get_number(
                data, "max_recording_minutes", 90.0, notes, low=1.0, high=600.0
            ),
            flush_seconds=_get_number(
                data, "flush_seconds", 3.0, notes, low=0.5, high=30.0
            ),
            dead_mic_alarm_seconds=_get_number(
                data, "dead_mic_alarm_seconds", 3.0, notes, low=1.0, high=60.0
            ),
        )


# ──────────────────────────── silence trimming ───────────────────────────


@dataclass(frozen=True)
class SilenceSettings:
    """Noise-robust silence removal.

    Every threshold here is deliberately conservative: keeping a second of
    silence costs a fraction of a cent, while clipping a word costs the user
    the sentence they just spoke.
    """

    enabled: bool = True
    # Gaps shorter than this are speech rhythm, not silence — always kept.
    min_silence_seconds: float = 1.0
    # Audio kept on each side of a removed gap.
    keep_padding_seconds: float = 0.25
    # Refuse to trim at all if it would remove more than this fraction.
    max_trim_ratio: float = 0.6
    # Refuse to trim unless speech stands this many dB above the noise floor.
    min_snr_db: float = 8.0
    # Discard a recording in which no speech was detected at all.
    discard_when_silent: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], notes: list[str]) -> SilenceSettings:
        return cls(
            enabled=_get_bool(data, "enabled", True, notes),
            min_silence_seconds=_get_number(
                data, "min_silence_seconds", 1.0, notes, low=0.2, high=10.0
            ),
            keep_padding_seconds=_get_number(
                data, "keep_padding_seconds", 0.25, notes, low=0.0, high=2.0
            ),
            max_trim_ratio=_get_number(
                data, "max_trim_ratio", 0.6, notes, low=0.0, high=0.95
            ),
            min_snr_db=_get_number(
                data, "min_snr_db", 8.0, notes, low=3.0, high=40.0
            ),
            discard_when_silent=_get_bool(data, "discard_when_silent", True, notes),
        )


# ───────────────────────────── tempo / speed ─────────────────────────────


@dataclass(frozen=True)
class SpeedSettings:
    """Pitch-preserving speed-up applied before the audio is sent.

    Cost and upload time scale with duration, so the audio is played faster
    before it leaves the machine. The pitch is preserved, so it does not sound
    like a chipmunk — but accuracy is *not* unaffected past a point.

    Measured by transcribing the same six real recordings at each speed and
    comparing every reading against the 1.0x one (mean word error rate, worst
    single recording in brackets):

        1.33x   2.6%  ( 5.0%)   free
        1.50x   2.8%  ( 6.9%)   free
        1.75x   4.5%  ( 8.4%)   starting to cost
        2.00x  10.2%  (19.8%)   four times the error rate of 1.5x
        2.50x  17.3%  (27.6%)   unusable on harder audio
        3.00x  71%    (95%)     the model gives up completely

    Hence a default of 1.5 — a third off the audio for no measurable accuracy
    cost — and a ceiling of 2.0, because past it the failure is not a trade-off
    but a cliff. The same comparison found ffmpeg's WSOLA more accurate than
    Rubber Band at every speed tried, which is why it stays the default backend.
    """

    speed: float = 1.5

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], notes: list[str]) -> SpeedSettings:
        return cls(
            speed=_get_number(data, "speed", 1.5, notes, low=1.0, high=MAX_SPEED),
        )


# ───────────────────────────── transcription ─────────────────────────────


@dataclass(frozen=True)
class TranscriptionSettings:
    """Speech-to-text providers and their concurrency budget."""

    region: str = "eu"
    model: str = "chirp_3"
    language_codes: list[str] = field(default_factory=lambda: ["auto"])
    # Maximum length of one chunk *after* the speed-up, in seconds.
    #
    # The synchronous recognize endpoint rejects audio longer than 60 seconds
    # outright ("Audio can be of a maximum of 60 seconds"), and this value is
    # measured on exactly what gets sent. A larger value would therefore not
    # make transcription slower — it would make every chunk fail. Hence the hard
    # ceiling below, with 55 leaving margin for encoder rounding.
    chunk_max_seconds: float = 55.0
    api_timeout_seconds: float = 40.0
    api_retries: int = 2
    # Chunks in flight at once. Each worker encodes (CPU) and then waits on the
    # network, and the waiting dominates — so this is not bounded by the 8
    # threads this machine has.
    #
    # Measured, 29 chunks, three interleaved repeats, median wall-clock:
    #
    #     4 workers   6.41s
    #     8 workers   4.05s
    #    16 workers   3.48s
    #
    # No error at any level was caused by concurrency. The real ceiling is not
    # local at all: Google's EU endpoint enforces a Recognize-requests-per-minute
    # quota, and hammering it returns 429. That is a *rate* limit, not a
    # concurrency limit, so one recording cannot trip it — a 16-minute recording
    # is about a dozen chunks at the default chunk size. Only a very long
    # recording (a 150-minute one is ~100) sends enough requests to approach, and
    # the retry backoff plus the Deepgram fallback already cover that: when the
    # quota was exhausted during benchmarking the transcript still came back,
    # via the fallback provider.
    #
    # 10 rather than 16 because the gain above 8 is inside the noise, and a
    # smaller burst leaves more of the per-minute quota for the next recording.
    max_concurrent_chunks: int = 10
    # Transcribe chunks while the recording is still running, instead of
    # starting all the work at the moment the user wants to read the result.
    # A chunk that is complete does not need the rest of the recording, so a
    # 60-minute dictation can be almost entirely done by the time the key is
    # released. Falls back to the ordinary pipeline if anything goes wrong,
    # which costs time but never words.
    live_transcription: bool = True
    # Wall-clock budget for one Google chunk before Deepgram takes over.
    #
    # Measured over 299 single-chunk recordings: Google answers at p50 2.7s,
    # p90 4.5s, p95 5.3s — and then there is a cliff. p99 is 61s, the maximum
    # 71s, with *nothing at all* between 5.3s and 61s. A call that has not
    # answered in ten seconds is not slow, it is stuck, so waiting 25 for it
    # spends fifteen seconds on something that never arrives.
    #
    # 12 rather than 8 leaves headroom for a large chunk on a slow connection;
    # coverage is identical either way because of that gap. Worst case per
    # chunk drops from 100s to 48s.
    provider_timeout_seconds: float = 12.0
    # Which provider is asked first. Google reads mixed German/English
    # dictation more faithfully — Deepgram drops a passage where the language
    # changes mid-sentence, measured at 27–63% of the words in that chunk — but
    # it is roughly three times cheaper, so which one is right depends on what
    # the user is willing to trade. Both remain configured either way; the one
    # not chosen is the fallback.
    primary_provider: str = "google"
    deepgram_enabled: bool = True
    deepgram_model: str = "nova-3"
    # Race Deepgram against Google from the start instead of waiting for a
    # timeout. Costs a second request per chunk, returns the first good answer.
    race_providers: bool = False

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], notes: list[str]
    ) -> TranscriptionSettings:
        return cls(
            region=_get_str(data, "region", "eu", notes),
            model=_get_str(data, "model", "chirp_3", notes),
            language_codes=_get_str_list(
                data, "language_codes", ["auto"], notes
            ),
            chunk_max_seconds=_get_number(
                data, "chunk_max_seconds", 55.0, notes,
                low=5.0, high=MAX_CHUNK_SECONDS,
            ),
            api_timeout_seconds=_get_number(
                data, "api_timeout_seconds", 40.0, notes, low=5.0, high=300.0
            ),
            api_retries=_get_number(
                data, "api_retries", 2, notes, low=1, high=6, cast=int
            ),
            live_transcription=_get_bool(
                data, "live_transcription", True, notes
            ),
            max_concurrent_chunks=_get_number(
                data, "max_concurrent_chunks", 10, notes, low=1, high=16, cast=int
            ),
            provider_timeout_seconds=_get_number(
                data, "provider_timeout_seconds", 12.0, notes, low=5.0, high=180.0
            ),
            primary_provider=_get_str(
                data, "primary_provider", "google", notes,
                choices=PROVIDERS,
            ),
            deepgram_enabled=_get_bool(data, "deepgram_enabled", True, notes),
            deepgram_model=_get_str(data, "deepgram_model", "nova-3", notes),
            race_providers=_get_bool(data, "race_providers", False, notes),
        )


# ────────────────────────────────── ask ──────────────────────────────────


DEFAULT_ASK_PROMPT = (
    "You are answering a question someone spoke aloud, so expect transcription "
    "noise and read through it to the intended question.\n\n"
    "Answer in one to three sentences. This is a quick spoken question, not a "
    "request for a briefing — the person wants the answer and nothing else.\n\n"
    "Lead with the answer in the first sentence. Answer in the language the "
    "question was asked in. Write plain prose: no bullet lists, no bold "
    "headings, no numbered breakdowns, no markdown of any kind, since the text "
    "is pasted straight into whatever they are typing in. No preamble, no "
    "restating the question, no offers to elaborate.\n\n"
    "Go longer only if the question genuinely cannot be answered in three "
    "sentences — and then still keep it to a short paragraph. If the question "
    "is ambiguous, answer the most likely reading in one sentence and say what "
    "you assumed in a second."
)


DEFAULT_ASK_MODEL = "gemini-flash-lite-latest"

# Offered in the settings window; any model name can still be typed in.
ASK_MODELS = (
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
    "gemini-2.5-flash",
)

# Ask mode talks to one endpoint — Google's generative-language API — so a model
# name from a different provider is not a preference to respect, it is a
# guaranteed 404 on the next question. Settings written before Ask mode moved to
# Gemini carry exactly such a name, so the value is checked rather than trusted.
_ASK_MODEL_PREFIXES = ("gemini", "gemma", "learnlm")


def _ask_model(data: Mapping[str, Any], notes: list[str]) -> str:
    """Read the Ask model, rejecting a name no Gemini endpoint would accept.

    {P} ``data`` is the decoded ``ask`` section.
    {Q} Returns a model name beginning with a known Gemini-family prefix. A
    name from another provider — which earlier versions of this app persisted —
    is replaced with the default and reported, so the first question after an
    upgrade answers instead of returning a 404.
    """
    name = _get_str(data, "model", DEFAULT_ASK_MODEL, notes) or DEFAULT_ASK_MODEL
    if name.lower().startswith(_ASK_MODEL_PREFIXES):
        return name
    _note(
        notes,
        f"ask.model: {name!r} is not a Gemini model, which is the only kind "
        f"Ask mode can call — using {DEFAULT_ASK_MODEL!r}",
    )
    return DEFAULT_ASK_MODEL


@dataclass(frozen=True)
class AskSettings:
    """The second hotkey: speak a question, get an answer instead of a transcript.

    Defaults to Flash Lite, which answers a spoken question in about a second
    for a small fraction of a cent — the right trade for something triggered by
    a keystroke dozens of times a day.
    """

    enabled: bool = True
    model: str = DEFAULT_ASK_MODEL
    system_prompt: str = DEFAULT_ASK_PROMPT
    max_tokens: int = 2048
    temperature: float = 0.7
    timeout_seconds: float = 60.0
    # Show the answer in a window as well as copying it.
    show_window: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], notes: list[str]) -> AskSettings:
        prompt = _get_str(data, "system_prompt", DEFAULT_ASK_PROMPT, notes)
        return cls(
            enabled=_get_bool(data, "enabled", True, notes),
            model=_ask_model(data, notes),
            system_prompt=prompt or DEFAULT_ASK_PROMPT,
            max_tokens=_get_number(
                data, "max_tokens", 2048, notes, low=256, high=65536, cast=int
            ),
            temperature=_get_number(
                data, "temperature", 0.7, notes, low=0.0, high=2.0
            ),
            timeout_seconds=_get_number(
                data, "timeout_seconds", 60.0, notes, low=5.0, high=300.0
            ),
            show_window=_get_bool(data, "show_window", True, notes),
        )


# ───────────────────────────────  hotkeys  ───────────────────────────────


@dataclass(frozen=True)
class HotkeySettings:
    """Global shortcuts, read straight from the kernel via evdev.

    ``auto`` resolves ``transcribe`` to Ctrl+Shift plus whichever of the ISO
    ``<`` key or ``Z`` the physical keyboard has, so a German and a US layout
    both work without reconfiguration.

    There is deliberately **one** shortcut by default. A second global
    combination is a liability: it has to be memorable, it must not collide with
    anything in any application, and on a letter key it does not even land in
    the same place on a German and a US layout. So Ask mode is a *double press*
    of the same key instead.

    That cannot be confused with cancelling an accidental start, because the two
    happen on different timescales: a deliberate double tap lands inside
    ``ask_double_press_ms`` — a few hundred milliseconds — while noticing a
    mistake and pressing again takes the better part of a second at minimum. A
    separate key is still available for anyone who wants one: set ``ask``.
    """

    transcribe: str = "auto"
    # Empty means no separate Ask key; the double press is used instead.
    ask: str = ""
    # Window after a recording starts in which a second press switches it to Ask
    # mode. 0 disables the double press entirely.
    ask_double_press_ms: int = 450

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], notes: list[str]) -> HotkeySettings:
        return cls(
            transcribe=_get_str(data, "transcribe", "auto", notes) or "auto",
            ask=_get_str(data, "ask", "", notes),
            ask_double_press_ms=_get_number(
                data, "ask_double_press_ms", 450, notes,
                low=0, high=2000, cast=int,
            ),
        )


# ─────────────────────────────── interface ───────────────────────────────


OVERLAY_POSITIONS = (
    "Top Left", "Top Center", "Top Right",
    "Bottom Left", "Bottom Center", "Bottom Right",
)


@dataclass(frozen=True)
class InterfaceSettings:
    """On-screen overlay and desktop notifications."""

    show_overlay: bool = True
    overlay_position: str = "Top Center"
    overlay_scale: float = 1.0
    # Post a desktop notification when a transcription fails.
    notify_on_error: bool = True
    # How long the green confirmation pulses after the text hits the clipboard.
    # Long enough to notice out of the corner of your eye, short enough not to
    # sit on top of what you are doing.
    success_flash_seconds: float = 3.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], notes: list[str]) -> InterfaceSettings:
        return cls(
            show_overlay=_get_bool(data, "show_overlay", True, notes),
            overlay_position=_get_str(
                data, "overlay_position", "Top Center", notes,
                choices=OVERLAY_POSITIONS,
            ),
            overlay_scale=_get_number(
                data, "overlay_scale", 1.0, notes, low=0.6, high=2.5
            ),
            notify_on_error=_get_bool(data, "notify_on_error", True, notes),
            success_flash_seconds=_get_number(
                data, "success_flash_seconds", 3.0, notes, low=0.5, high=10.0
            ),
        )


# ──────────────────────────────── storage ────────────────────────────────


@dataclass(frozen=True)
class StorageSettings:
    """Where audio and transcripts live, and when audio may be reclaimed.

    Retention is **off by default**. Recordings are the only copy of what the
    user said; deleting them on a schedule the user never asked for is not a
    tidiness feature, it is data loss. When enabled, a recording is still only
    ever a candidate once its transcript is safely archived.
    """

    recordings_dir: Path = field(default_factory=paths.default_recordings_dir)
    transcripts_dir: Path = field(default_factory=paths.default_transcripts_dir)
    archive_transcripts: bool = True
    retention_enabled: bool = False
    retention_days: int = 90
    retention_max_gb: float = 20.0
    # Never reclaim a recording that has no archived transcript.
    keep_untranscribed: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], notes: list[str]) -> StorageSettings:
        return cls(
            recordings_dir=_get_path(
                data, "recordings_dir", paths.default_recordings_dir(), notes
            ),
            transcripts_dir=_get_path(
                data, "transcripts_dir", paths.default_transcripts_dir(), notes
            ),
            archive_transcripts=_get_bool(
                data, "archive_transcripts", True, notes
            ),
            retention_enabled=_get_bool(data, "retention_enabled", False, notes),
            retention_days=_get_number(
                data, "retention_days", 90, notes, low=1, high=3650, cast=int
            ),
            retention_max_gb=_get_number(
                data, "retention_max_gb", 20.0, notes, low=0.5, high=1000.0
            ),
            keep_untranscribed=_get_bool(data, "keep_untranscribed", True, notes),
        )


# ─────────────────────────────── the whole ───────────────────────────────


@dataclass(frozen=True)
class Settings:
    """Every user-facing knob, as one immutable value."""

    audio: AudioSettings = field(default_factory=AudioSettings)
    silence: SilenceSettings = field(default_factory=SilenceSettings)
    speed: SpeedSettings = field(default_factory=SpeedSettings)
    transcription: TranscriptionSettings = field(
        default_factory=TranscriptionSettings
    )
    ask: AskSettings = field(default_factory=AskSettings)
    hotkeys: HotkeySettings = field(default_factory=HotkeySettings)
    interface: InterfaceSettings = field(default_factory=InterfaceSettings)
    storage: StorageSettings = field(default_factory=StorageSettings)

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any]
    ) -> tuple[Settings, list[str]]:
        """Build settings from a decoded JSON document.

        Args:
            data: Any mapping. Missing sections fall back to defaults; present
                but unusable values are replaced and reported.

        Returns:
            ``(settings, notes)`` where ``notes`` lists every value that had to
            be corrected, in human-readable form.
        """
        notes: list[str] = []
        settings = cls(
            audio=AudioSettings.from_dict(_section(data, "audio"), notes),
            silence=SilenceSettings.from_dict(_section(data, "silence"), notes),
            speed=SpeedSettings.from_dict(_section(data, "speed"), notes),
            transcription=TranscriptionSettings.from_dict(
                _section(data, "transcription"), notes
            ),
            ask=AskSettings.from_dict(_section(data, "ask"), notes),
            hotkeys=HotkeySettings.from_dict(_section(data, "hotkeys"), notes),
            interface=InterfaceSettings.from_dict(
                _section(data, "interface"), notes
            ),
            storage=StorageSettings.from_dict(_section(data, "storage"), notes),
        )
        return settings, notes

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-safe document, including the schema version."""

        def encode(value: Any) -> Any:
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {k: encode(v) for k, v in value.items()}
            if isinstance(value, list):
                return [encode(v) for v in value]
            return value

        document = {"schema_version": SCHEMA_VERSION}
        document.update(encode(asdict(self)))
        return document


# ───────────────────────────── persistence ───────────────────────────────

_lock = threading.RLock()
_current: Settings | None = None
_listeners: list[Callable[[Settings], None]] = []


def get() -> Settings:
    """Return the live settings, loading them from disk on first use.

    Thread-safe. The returned object is frozen, so callers may hold it for the
    duration of an operation without observing a mid-flight edit.
    """
    global _current
    with _lock:
        if _current is None:
            _current, _ = load()
        return _current


def load() -> tuple[Settings, list[str]]:
    """Read settings from disk, falling back to defaults on any problem.

    Returns:
        ``(settings, notes)``. ``notes`` is empty when the file was clean.

    A file that cannot be decoded is renamed to ``settings.json.corrupt-<ts>``
    rather than deleted, so nothing the user wrote is destroyed. A file that
    cannot even be read (permissions, I/O error) leaves the original untouched
    and the defaults are used for this run only — it is never overwritten
    implicitly, so the next successful read still sees the user's document.
    """
    global _current
    path = paths.settings_file()

    if not path.is_file():
        with _lock:
            _current = _migrate_legacy()
        return _current, []

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.error(
            "Cannot read %s (%s) — using defaults for this run; the file is "
            "left untouched.", path, exc,
        )
        with _lock:
            _current = Settings()
        return _current, [f"settings file unreadable: {exc}"]

    try:
        data = json.loads(raw)
        if not isinstance(data, Mapping):
            raise ValueError(f"top level is {type(data).__name__}, expected object")
    except (json.JSONDecodeError, ValueError) as exc:
        backup = path.with_name(
            f"{path.name}.corrupt-{datetime.now():%Y%m%d_%H%M%S}"
        )
        try:
            path.rename(backup)
            detail = f"moved to {backup.name}"
        except OSError as rename_exc:
            detail = f"could not be moved aside: {rename_exc}"
        logger.error("Settings file is not valid JSON (%s) — %s", exc, detail)
        with _lock:
            _current = Settings()
        return _current, [f"settings file was corrupt ({exc}); {detail}"]

    data, migration_notes = _migrate_document(data)
    settings, notes = Settings.from_dict(data)
    notes = migration_notes + notes
    with _lock:
        _current = settings

    if notes:
        logger.warning("Settings loaded with %d correction(s)", len(notes))

    # Write back whenever the normalised document differs from the file, not
    # only when something was corrected. That keeps one invariant worth having:
    # the file always says exactly what the app is using. Otherwise a value that
    # was merely tidied — a clamped range, a rounded float, a dropped key —
    # stays on disk looking like it is in effect, and the same log lines appear
    # on every start forever. Re-saving is idempotent, so this converges in one
    # step rather than rewriting on every launch.
    if notes or settings.to_dict() != data:
        try:
            save(settings)
        except OSError as exc:
            logger.warning(
                "Normalised settings could not be written back to %s (%s); "
                "they apply to this run only.", path, exc,
            )
    return settings, notes


def save(settings: Settings) -> None:
    """Persist ``settings`` atomically and notify listeners.

    Args:
        settings: The document to write. Assumed already normalised (it came
            from ``Settings.from_dict`` or from frozen defaults).

    Postcondition:
        Either the file on disk holds exactly this document, or it still holds
        the previous one — never a truncated mixture. Listeners registered via
        ``subscribe`` run afterwards on the calling thread.

    Raises:
        OSError: If the document could not be written. The previous file is
            still intact in that case.
    """
    global _current
    path = paths.settings_file()
    paths.ensure_dir(path.parent)

    payload = json.dumps(settings.to_dict(), indent=2, ensure_ascii=False) + "\n"
    # Unique per write rather than per process: two saves sharing one temp path
    # would have the second truncate the file the first already fsynced, and a
    # settings file is not something to gamble on.
    handle_fd, name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f"{path.name}.", suffix=".tmp"
    )
    tmp = Path(name)
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        # Secrets live in .env, not here, so this follows the umask like any
        # other config file rather than staying at mkstemp's 0600.
        current_umask = os.umask(0o022)
        os.umask(current_umask)
        os.chmod(tmp, 0o644 & ~current_umask)
        tmp.replace(path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            logger.warning("Could not remove temp file %s: %s", tmp, cleanup_exc)
        raise

    with _lock:
        _current = settings
        listeners = list(_listeners)

    logger.info("Settings saved to %s", path)
    for listener in listeners:
        try:
            listener(settings)
        except Exception as exc:  # one bad listener must not break the rest
            logger.error(
                "Settings listener %r failed: %s", listener, exc, exc_info=True
            )


def update(**sections: Any) -> Settings:
    """Replace whole sections of the live settings and save.

    Args:
        **sections: Section name to new section value, e.g.
            ``update(speed=SpeedSettings(speed=1.75))``.

    Returns:
        The newly persisted settings.

    Raises:
        TypeError: If a section name is unknown.
        OSError: If saving failed (the live settings are then unchanged).
    """
    current = get()
    known = {f.name for f in current.__dataclass_fields__.values()}
    unknown = set(sections) - known
    if unknown:
        raise TypeError(f"Unknown settings section(s): {sorted(unknown)}")
    updated = replace(current, **sections)
    save(updated)
    return updated


def subscribe(listener: Callable[[Settings], None]) -> None:
    """Register a callback invoked after every successful save."""
    with _lock:
        _listeners.append(listener)


def reset_for_tests(settings: Settings | None = None) -> None:
    """Install ``settings`` (or defaults) as the live document without touching disk.

    Intended for tests, which must never write to the user's real config.
    """
    global _current
    with _lock:
        _current = settings if settings is not None else Settings()


# ───────────────────────────── legacy import ─────────────────────────────


def _migrate_legacy() -> Settings:
    """Build settings from a pre-XDG installation, if one is present.

    Reads the old ``.env`` knobs, ``~/.pushtotalk/prefs.json`` and
    ``overlay_position.json``. Nothing is deleted or moved; the old files stay
    exactly where they are. Returns plain defaults when nothing to migrate is
    found.
    """
    notes: list[str] = []
    data: dict[str, Any] = {}

    env_speed = os.environ.get("PTT_SPEED", "").strip()
    if env_speed:
        try:
            data.setdefault("speed", {})["speed"] = float(env_speed)
        except ValueError:
            notes.append(f"PTT_SPEED={env_speed!r} is not a number — ignored")

    env_region = os.environ.get("PTT_REGION", "").strip()
    env_langs = os.environ.get("PTT_LANGUAGE_CODES", "").strip()
    if env_region or env_langs:
        section: dict[str, Any] = {}
        if env_region:
            section["region"] = env_region
        if env_langs:
            section["language_codes"] = env_langs
        data["transcription"] = section

    env_hotkey = os.environ.get("PTT_HOTKEY", "").strip()
    if env_hotkey:
        data["hotkeys"] = {"transcribe": env_hotkey}

    storage: dict[str, Any] = {}
    env_rec = os.environ.get("PTT_RECORDINGS_DIR", "").strip()
    if env_rec:
        storage["recordings_dir"] = env_rec
    env_tr = os.environ.get("PTT_TRANSCRIPTS_DIR", "").strip()
    if env_tr:
        storage["transcripts_dir"] = env_tr
    env_archive = os.environ.get("PTT_ARCHIVE", "").strip().lower()
    if env_archive:
        storage["archive_transcripts"] = env_archive not in _FALSY
    if storage:
        data["storage"] = storage

    legacy_prefs = paths.LEGACY_HOME / "prefs.json"
    if legacy_prefs.is_file():
        try:
            prefs = json.loads(legacy_prefs.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            notes.append(f"could not read {legacy_prefs}: {exc}")
            logger.warning("Legacy prefs unreadable (%s) — skipping", exc)
        else:
            if isinstance(prefs, Mapping):
                interface: dict[str, Any] = {}
                if "show_overlay" in prefs:
                    interface["show_overlay"] = prefs["show_overlay"]
                if "overlay_position" in prefs:
                    interface["overlay_position"] = prefs["overlay_position"]
                if interface:
                    data["interface"] = interface

    if not data:
        logger.info("No previous configuration found — starting from defaults")
        return Settings()

    settings, coercion_notes = Settings.from_dict(data)
    for note in notes + coercion_notes:
        logger.warning("migration: %s", note)
    logger.info(
        "Imported settings from the previous installation "
        "(old files left in place at %s)", paths.LEGACY_HOME,
    )
    try:
        save(settings)
    except OSError as exc:
        logger.error(
            "Imported settings could not be written to %s (%s) — they are "
            "active for this run and will be re-imported next start.",
            paths.settings_file(), exc,
        )
    return settings
