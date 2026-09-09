"""
Speech-to-text: Google Cloud Chirp first, Deepgram as the safety net.

Each chunk is encoded and uploaded by its own worker, so the first chunk is
already in flight while the last is still being encoded. Chunks are independent
— one failing does not cost the others — and a chunk that Google cannot handle
is retried on Deepgram before it is given up on.

A failed chunk never pollutes the transcript. Older builds spliced a
``[TRANSCRIPTION_ERROR]`` marker into the text, which then went to the
clipboard and got pasted into whatever the user was writing. Here, failures are
counted and reported through the result object; the text contains only words
that were actually recognised.

Design contract:
- {P} ``prepared`` came from ``pipeline.prepare()``; credentials for at least
  one provider are configured.
- {Q} ``transcribe()`` returns every successfully recognised chunk joined in
  recording order, plus an exact account of what failed. It raises only when
  *no* chunk could be transcribed at all.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass, field
from pathlib import Path

from . import credentials, router
from .pipeline import PreparedRecording, Segment
from .settings import Settings
from .text_cleanup import collapse_repetitions

logger = logging.getLogger(__name__)

_client_lock = threading.Lock()
_client = None
_client_region: str | None = None


class TranscriptionError(RuntimeError):
    """Raised when a recording could not be transcribed by any provider."""


class NoSpeechDetected(TranscriptionError):
    """Raised when every provider answered, and none of them heard any words.

    Distinct from a failure on purpose. "Google returned nothing and Deepgram
    returned nothing" is not an error worth a paragraph — it means nobody spoke,
    and the honest thing to show is a short line saying so.
    """


class _ProviderEmpty(Exception):
    """Internal: a provider answered normally but recognised no words."""


@dataclass
class ChunkOutcome:
    """What happened to one chunk."""

    index: int
    text: str
    provider: str
    seconds: float
    error: str | None = None
    # True when the providers answered but heard nothing, as opposed to failing.
    empty: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.text.strip())


@dataclass
class TranscriptionResult:
    """The transcript, plus everything worth telling the user about it."""

    text: str
    outcomes: list[ChunkOutcome] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    @property
    def chunk_count(self) -> int:
        return len(self.outcomes)

    @property
    def failed(self) -> list[ChunkOutcome]:
        return [outcome for outcome in self.outcomes if not outcome.ok]

    @property
    def complete(self) -> bool:
        """True when every chunk produced text."""
        return bool(self.outcomes) and not self.failed

    @property
    def providers(self) -> dict[str, int]:
        """Chunks answered per provider, for the log and the status line."""
        counts: dict[str, int] = {}
        for outcome in self.outcomes:
            if outcome.ok:
                counts[outcome.provider] = counts.get(outcome.provider, 0) + 1
        return counts

    @property
    def word_count(self) -> int:
        return len(self.text.split())


# ── client management ────────────────────────────────────────────────────


def get_client(region: str):
    """Return a cached Google Speech client for ``region``.

    Args:
        region: Google Cloud region, e.g. ``"eu"``.

    Returns:
        A ``SpeechClient`` bound to that region's endpoint.

    Raises:
        TranscriptionError: If the client cannot be constructed, with the
            underlying reason attached so misconfigured credentials are
            obvious rather than mysterious.
    """
    global _client, _client_region
    with _client_lock:
        if _client is not None and _client_region == region:
            return _client
        # Load secrets before constructing the client. google-auth resolves
        # credentials at construction time, so a client built first silently
        # falls back to whatever `gcloud` ADC happens to be lying around —
        # which then fails later with an opaque reauth error instead of using
        # the service account this app is configured with.
        credentials.load()
        try:
            from google.api_core.client_options import ClientOptions
            from google.cloud.speech_v2 import SpeechClient

            _client = SpeechClient(
                client_options=ClientOptions(
                    api_endpoint=f"{region}-speech.googleapis.com"
                )
            )
        except ImportError as exc:
            raise TranscriptionError(
                f"google-cloud-speech is not installed: {exc}"
            ) from exc
        except Exception as exc:
            raise TranscriptionError(
                f"Could not create the Google Speech client for region "
                f"{region!r}: {exc}"
            ) from exc
        _client_region = region
        logger.info("Google Speech client ready (region=%s)", region)
        return _client


def reset_client() -> None:
    """Drop the cached client, so the next call picks up new credentials."""
    global _client, _client_region
    with _client_lock:
        _client = None
        _client_region = None


def prewarm(settings: Settings) -> None:
    """Build the Google client ahead of the first recording.

    Authentication and channel setup cost a noticeable fraction of a second and
    have nothing to do with the user's audio, so they are paid at startup.
    Failures are logged only: a warm-up must never stop the app from running,
    and the real attempt will report the same problem with proper context.
    """
    if not credentials.google_project():
        logger.debug("No Google project configured; skipping client warm-up")
        return
    try:
        get_client(settings.transcription.region)
    except TranscriptionError as exc:
        logger.warning("Speech client warm-up failed: %s", exc)


# ── the public entry point ───────────────────────────────────────────────


def _wall_clock_budget(settings: Settings, total: int, workers: int) -> float:
    """Longest the whole recording may take before chunks are declared stuck.

    Derived from the per-chunk timeouts rather than picked: one chunk can spend
    the encode timeout, then every Google attempt, then the Deepgram fallback
    at double the provider timeout. Multiplied by the number of waves the pool
    needs, plus a margin for start-up. Generous on purpose — this is a
    last-resort brake against a hang, not a performance target.
    """
    config = settings.transcription
    per_chunk = (
        config.api_timeout_seconds
        + config.provider_timeout_seconds * max(1, config.api_retries)
        + config.provider_timeout_seconds * 2
    )
    waves = math.ceil(total / max(1, workers))
    return per_chunk * waves + 30.0


def transcribe(
    prepared: PreparedRecording,
    settings: Settings,
) -> TranscriptionResult:
    """Encode and transcribe every chunk of a prepared recording.

    Args:
        prepared: Output of ``pipeline.prepare()``.
        settings: Live settings.

    Returns:
        A ``TranscriptionResult`` whose ``text`` joins every recognised chunk in
        recording order.

    Raises:
        TranscriptionError: If no chunk could be transcribed. The message
            summarises the distinct failures rather than only the last one.
    """
    if not prepared.segments:
        raise TranscriptionError("nothing to transcribe: the recording was empty")

    began = time.monotonic()
    total = len(prepared.segments)

    def run_one(segment: Segment) -> ChunkOutcome:
        return _encode_and_transcribe(prepared, segment, settings)

    workers = min(settings.transcription.max_concurrent_chunks, total)
    outcomes: list[ChunkOutcome] = []
    deadline = _wall_clock_budget(settings, total, workers)
    logger.info(
        "Transcribing %d chunk(s) with %d worker(s), budget %.0fs",
        total, workers, deadline,
    )
    # Deliberately not a `with` block: its __exit__ joins every worker, so one
    # wedged request would hold the whole app open — which is exactly why a
    # shutdown once had to be killed rather than completing.
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ptt-chunk")
    futures: dict[Future, Segment] = {}
    try:
        futures = {
            pool.submit(run_one, segment): segment
            for segment in prepared.segments
        }
        done: set[Future] = set()
        try:
            for future in as_completed(futures, timeout=deadline):
                done.add(future)
                segment = futures[future]
                try:
                    outcomes.append(future.result())
                except Exception as exc:
                    logger.error(
                        "Chunk %d failed unexpectedly: %s", segment.index, exc,
                        exc_info=True,
                    )
                    outcomes.append(ChunkOutcome(
                        index=segment.index, text="", provider="none",
                        seconds=segment.seconds, error=str(exc),
                    ))
        except FuturesTimeoutError:
            # Every provider call is individually bounded, so arriving here
            # means something below them stopped responding entirely. Report the
            # chunks that never came back instead of waiting for a reply that is
            # not coming: a partial transcript the user can see beats an app
            # that sits silent until it is killed.
            for future, segment in futures.items():
                if future in done:
                    continue
                future.cancel()
                logger.error(
                    "Chunk %d did not finish within the %.0fs budget",
                    segment.index, deadline,
                )
                outcomes.append(ChunkOutcome(
                    index=segment.index, text="", provider="none",
                    seconds=segment.seconds,
                    error=f"timed out after {deadline:.0f}s",
                ))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    outcomes.sort(key=lambda outcome: outcome.index)
    good = [outcome for outcome in outcomes if outcome.ok]

    if not good:
        if all(outcome.empty for outcome in outcomes):
            raise NoSpeechDetected("nothing said")
        reasons = sorted({
            outcome.error for outcome in outcomes
            if outcome.error and not outcome.empty
        })
        raise TranscriptionError("; ".join(reasons) or "no provider could answer")

    text = collapse_repetitions(
        " ".join(outcome.text.strip() for outcome in good)
    )
    elapsed = time.monotonic() - began

    result = TranscriptionResult(
        text=text, outcomes=outcomes, elapsed_seconds=elapsed
    )
    logger.info(
        "Transcribed %d/%d chunk(s) in %.1fs via %s: %d words",
        len(good), total, elapsed,
        ", ".join(f"{name}x{count}" for name, count in result.providers.items())
        or "none",
        result.word_count,
    )
    return result


def _encode_and_transcribe(
    prepared: PreparedRecording, segment: Segment, settings: Settings
) -> ChunkOutcome:
    """Encode one segment and send it to the providers.

    Encoding happens inside the worker so it overlaps with the uploads of
    chunks that are already ahead of it.
    """
    try:
        path = prepared.encode(
            segment, timeout=settings.transcription.api_timeout_seconds
        )
    except Exception as exc:
        logger.error("Could not encode chunk %d: %s", segment.index, exc)
        return ChunkOutcome(
            index=segment.index, text="", provider="none",
            seconds=segment.seconds, error=f"encoding failed: {exc}",
        )

    try:
        text, provider = _transcribe_file(path, settings)
    except _ProviderEmpty:
        return ChunkOutcome(
            index=segment.index, text="", provider="none",
            seconds=segment.seconds, error="nothing said", empty=True,
        )
    except Exception as exc:
        return ChunkOutcome(
            index=segment.index, text="", provider="none",
            seconds=segment.seconds, error=str(exc),
        )

    cleaned = collapse_repetitions(text)
    if len(cleaned) != len(text):
        logger.warning(
            "Chunk %d: collapsed a repetition loop (%d -> %d chars)",
            segment.index, len(text), len(cleaned),
        )
    return ChunkOutcome(
        index=segment.index, text=cleaned, provider=provider,
        seconds=segment.seconds,
    )


def _transcribe_file(path: Path, settings: Settings) -> tuple[str, str]:
    """Transcribe one encoded chunk.

    Returns:
        ``(text, provider_name)``.

    Raises:
        _ProviderEmpty: Every provider answered and none heard any words.
        TranscriptionError: Every provider failed, with each reason listed.
    """
    if settings.transcription.race_providers and _deepgram_available(settings):
        return _race(path, settings)
    return _sequential(path, settings)


def _deepgram_available(settings: Settings) -> bool:
    """True when Deepgram is both enabled and holds a key."""
    return bool(
        settings.transcription.deepgram_enabled and credentials.deepgram_key()
    )


def _sequential(path: Path, settings: Settings) -> tuple[str, str]:
    """Try each provider in the order the router recommends.

    The order matters more than it looks: while Google is in its failure window
    the router leaves it out of the front of the queue entirely, so a provider
    outage stops costing a timeout per chunk.

    Raises:
        _ProviderEmpty: Every provider that ran answered with no words.
        TranscriptionError: Every provider that ran failed.
    """
    order = router.preferred_order(
        google_available=bool(credentials.google_project()),
        deepgram_available=_deepgram_available(settings),
        primary=settings.transcription.primary_provider,
    )
    if not order:
        raise TranscriptionError(
            "no speech provider is configured — see `pushtotalk doctor`"
        )

    problems: list[str] = []
    empties: list[str] = []

    for provider in order:
        try:
            text = _call_provider(provider, path, settings)
        except _ProviderEmpty:
            empties.append(provider)
            # Silence is not the provider's fault, so the router must not
            # count it — otherwise a few misfired hotkeys would trip fallback.
            continue
        except Exception as exc:
            problems.append(f"{provider}: {exc}")
            router.record_failure(provider, str(exc)[:80])
            continue
        router.record_success(provider)
        return text, provider

    if problems:
        raise TranscriptionError(" / ".join(problems))
    raise _ProviderEmpty(f"no words heard by: {', '.join(empties)}")


def _call_provider(provider: str, path: Path, settings: Settings) -> str:
    """Call one provider, retrying Google's transient failures.

    Returns:
        Recognised text, guaranteed non-blank.

    Raises:
        _ProviderEmpty: The provider answered with no words.
        Exception: Whatever the provider raised, after retries are exhausted.
    """
    config = settings.transcription
    attempts = config.api_retries if provider == "google" else 1
    last: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            text = (
                _call_google(path, settings) if provider == "google"
                else _call_deepgram(path, settings)
            )
        except Exception as exc:
            last = exc
            logger.warning(
                "%s attempt %d/%d for %s failed: %s",
                provider, attempt, attempts, path.name, exc,
            )
            if _is_permanent(exc) or attempt == attempts:
                break
            time.sleep(min(2.0 * attempt, 5.0))
            continue

        if text.strip():
            return text
        # A provider that answers "no words" will answer the same on a retry,
        # so there is nothing to gain by asking again.
        logger.info("%s heard nothing in %s", provider, path.name)
        raise _ProviderEmpty(provider)

    raise last if last is not None else TranscriptionError(
        f"{provider} did not answer"
    )


def _race(path: Path, settings: Settings) -> tuple[str, str]:
    """Ask both providers at once and keep the first usable answer.

    Costs one extra request per chunk and buys back the whole fallback timeout
    when the primary provider is slow.

    Raises:
        _ProviderEmpty: Both answered with no words.
        TranscriptionError: Both failed.
    """
    problems: list[str] = []
    empties: list[str] = []

    # Deliberately not a `with` block. ``Executor.__exit__`` is
    # ``shutdown(wait=True)``, so the winner's transcript could not be returned
    # until the *loser's* request had also finished — and the loser is given
    # twice the provider timeout. That made racing slower than simply asking one
    # provider, which is the opposite of what the feature is for. The losing
    # request is abandoned instead of awaited; its thread ends on its own.
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="ptt-race")
    try:
        pending: dict[Future, str] = {}
        if credentials.google_project():
            pending[pool.submit(_call_google, path, settings)] = "google"
        if _deepgram_available(settings):
            pending[pool.submit(_call_deepgram, path, settings)] = "deepgram"
        if not pending:
            raise TranscriptionError("no speech provider is configured")

        for future in as_completed(pending):
            provider = pending[future]
            try:
                text = future.result()
            except Exception as exc:
                problems.append(f"{provider}: {exc}")
                router.record_failure(provider, str(exc)[:80])
                continue
            if text.strip():
                router.record_success(provider)
                return text, provider
            empties.append(provider)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    if problems:
        raise TranscriptionError(" / ".join(problems))
    raise _ProviderEmpty(f"no words heard by: {', '.join(empties)}")


def _is_permanent(exc: Exception) -> bool:
    """True for errors that retrying cannot fix.

    Authentication, permission and argument errors will fail identically on
    every attempt, so burning the retry budget on them only delays the
    fallback.
    """
    try:
        from google.api_core import exceptions as gexc
    except ImportError:
        return False
    return isinstance(exc, (
        gexc.Unauthenticated, gexc.PermissionDenied, gexc.InvalidArgument,
        gexc.NotFound,
    ))


def _call_google(path: Path, settings: Settings) -> str:
    """Send one chunk to Google Cloud Speech-to-Text v2.

    Raises:
        TranscriptionError: If the request could not be built or sent.
        google.api_core.exceptions.GoogleAPIError: Propagated so the caller can
            distinguish permanent from transient failures.
    """
    from google.cloud.speech_v2.types import cloud_speech

    config = settings.transcription
    client = get_client(config.region)
    project = credentials.google_project()
    if not project:
        raise TranscriptionError("GOOGLE_CLOUD_PROJECT is not set")

    try:
        content = path.read_bytes()
    except OSError as exc:
        raise TranscriptionError(f"cannot read chunk {path.name}: {exc}") from exc

    request = cloud_speech.RecognizeRequest(
        recognizer=f"projects/{project}/locations/{config.region}/recognizers/_",
        config=cloud_speech.RecognitionConfig(
            auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
            language_codes=list(config.language_codes),
            model=config.model,
        ),
        content=content,
    )

    response = client.recognize(
        request=request, timeout=config.provider_timeout_seconds
    )
    parts = [
        result.alternatives[0].transcript
        for result in response.results
        if result.alternatives
    ]
    return " ".join(part for part in parts if part)


def _call_deepgram(path: Path, settings: Settings) -> str:
    """Send one chunk to Deepgram.

    Raises:
        DeepgramError: On any API or network failure.
    """
    from .deepgram_fallback import transcribe_with_deepgram

    return transcribe_with_deepgram(
        path,
        api_key=credentials.deepgram_key(),
        model=settings.transcription.deepgram_model,
        timeout=settings.transcription.provider_timeout_seconds * 2,
    )
