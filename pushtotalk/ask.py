"""
Ask mode: speak a question on the second hotkey, get an answer instead of a transcript.

The capture path is identical to dictation — same recorder, same silence
trimming, same transcription. Only the last step differs: instead of putting
the transcript on the clipboard, the transcript becomes a question and the
answer goes there. That reuse is the point; there is no second audio pipeline
to keep working.

Answers come from Gemini Flash Lite over plain REST. Two reasons for that
shape: the model is cheap enough that the cost of a question rounds to nothing
(a typical one is a few hundred tokens, well under a hundredth of a cent), and
the REST call needs only ``requests``, which the Deepgram fallback already
depends on — so Ask mode adds no new package to install.

One measured detail worth keeping: ``thinkingConfig`` is **not** sent.
``gemini-flash-lite-latest`` rejects it with a 400, and the model reports zero
thinking tokens regardless, so there is nothing to gain by asking.

Design contract:
- {P} ``question`` is a non-empty transcript; a Gemini API key is available.
- {Q} Returns an ``Answer`` carrying the model's text, or raises ``AskError``
  with a message fit to show the user. Nothing is written to disk and the API
  key never appears in a log line or an exception message.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from . import credentials
from .settings import AskSettings

logger = logging.getLogger(__name__)

_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

# Finish reasons that mean "the model stopped for a policy reason", as opposed
# to finishing normally or running out of room.
_BLOCKED_REASONS = {
    "SAFETY": "the safety filter blocked the answer",
    "BLOCKLIST": "the answer hit a blocked-term list",
    "PROHIBITED_CONTENT": "the answer was withheld as prohibited content",
    "SPII": "the answer was withheld because it looked like personal data",
    "RECITATION": "the answer was withheld as a long quotation",
}


class AskError(RuntimeError):
    """Raised when a question could not be answered."""


@dataclass(frozen=True)
class Turn:
    """One exchange in a conversation."""

    question: str
    answer: str

    def as_text(self, you: str = "You", them: str = "AI") -> str:
        """Render as speaker-labelled plain text, for copying out."""
        return f"{you}: {self.question}\n\n{them}: {self.answer}"


@dataclass(frozen=True)
class Answer:
    """A model response to a spoken question."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    elapsed_seconds: float
    # True when the answer was cut short by the token budget.
    truncated: bool = False

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def is_configured() -> bool:
    """True when Ask mode has a key to work with."""
    return bool(credentials.gemini_key())


def ask(
    question: str,
    settings: AskSettings,
    history: list[Turn] | None = None,
) -> Answer:
    """Send a question to Gemini and return the answer.

    Args:
        question: The question. Must contain non-whitespace text.
        settings: Ask configuration — model, system prompt, budget, timeout.
        history: Earlier turns of this conversation, oldest first. Passed back
            so a follow-up like "and in Python?" is answerable at all — without
            it every question would be read in isolation.

    Returns:
        An ``Answer``. ``truncated`` is True when the budget ran out mid-answer;
        the partial text is still returned, because a cut-off answer is more
        use than none.

    Raises:
        AskError: On a missing key, a network failure, an API error, a policy
            block, or an empty response. The message is written to be shown to
            the user directly and never contains the key.
    """
    if not question or not question.strip():
        raise AskError("nothing was said, so there is no question to ask")

    key = credentials.gemini_key()
    if not key:
        raise AskError(
            "Ask mode needs a Gemini API key — add GEMINI_API_KEY to your .env"
        )

    try:
        import requests
    except ImportError as exc:
        raise AskError(f"the requests library is not installed: {exc}") from exc

    contents: list[dict] = []
    for turn in history or []:
        contents.append({"role": "user", "parts": [{"text": turn.question}]})
        contents.append({"role": "model", "parts": [{"text": turn.answer}]})
    contents.append({"role": "user", "parts": [{"text": question.strip()}]})

    payload = {
        "systemInstruction": {"parts": [{"text": settings.system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": settings.max_tokens,
            "temperature": settings.temperature,
        },
    }

    began = time.monotonic()
    try:
        response = requests.post(
            _ENDPOINT.format(model=settings.model),
            # The key goes in a header, never the query string. As a `?key=`
            # parameter it becomes part of the request line, and requests bakes
            # the full URL into its exception messages — so an ordinary
            # unreachable-host error carries the secret in `__cause__`, and any
            # `exc_info=True` log of it writes the key to a file on disk.
            headers={"x-goog-api-key": key},
            json=payload,
            timeout=settings.timeout_seconds,
        )
    except requests.exceptions.Timeout as exc:
        raise AskError(
            f"Gemini did not answer within {settings.timeout_seconds:.0f}s"
        ) from exc
    except requests.exceptions.RequestException as exc:
        # Still never interpolate the response or URL: keeping the message
        # shape independent of the transport is what makes the guarantee hold
        # even if the key ever moves back into the URL.
        raise AskError(f"could not reach Gemini: {type(exc).__name__}") from exc

    elapsed = time.monotonic() - began

    if response.status_code != 200:
        raise AskError(_describe_http_error(response))

    try:
        document = response.json()
    except ValueError as exc:
        raise AskError("Gemini returned a response that was not JSON") from exc

    return _read_answer(document, settings, elapsed)


def _describe_http_error(response) -> str:
    """Turn a non-200 into a message worth showing, without leaking the key."""
    detail = ""
    try:
        error = response.json().get("error", {})
        detail = str(error.get("message", ""))[:200]
    except ValueError:
        detail = ""

    status = response.status_code
    if status == 400 and "API key" in detail:
        return "Gemini rejected the API key — check GEMINI_API_KEY"
    if status in (401, 403):
        return "Gemini rejected the credentials — check GEMINI_API_KEY"
    if status == 404:
        return (
            "Gemini does not know the model in your settings"
            + (f" ({detail})" if detail else "")
        )
    if status == 429:
        return "Gemini rate limit reached — try again in a moment"
    if status >= 500:
        return f"Gemini is having trouble (HTTP {status}) — try again"
    return f"Gemini returned HTTP {status}" + (f": {detail}" if detail else "")


def _read_answer(document: dict, settings: AskSettings,
                 elapsed: float) -> Answer:
    """Extract the answer from a successful response.

    Raises:
        AskError: If the prompt or the answer was blocked, or no text came back.
    """
    feedback = document.get("promptFeedback") or {}
    blocked = feedback.get("blockReason")
    if blocked:
        raise AskError(f"Gemini would not answer that question ({blocked})")

    candidates = document.get("candidates") or []
    if not candidates:
        raise AskError("Gemini returned no answer at all")

    candidate = candidates[0]
    finish = str(candidate.get("finishReason", "") or "")
    if finish in _BLOCKED_REASONS:
        raise AskError(
            f"Gemini would not answer that question — {_BLOCKED_REASONS[finish]}"
        )

    parts = (candidate.get("content") or {}).get("parts") or []
    text = "".join(
        part.get("text", "") for part in parts if isinstance(part, dict)
    ).strip()

    usage = document.get("usageMetadata") or {}
    input_tokens = int(usage.get("promptTokenCount") or 0)
    output_tokens = int(usage.get("candidatesTokenCount") or 0)
    model = str(document.get("modelVersion") or settings.model)
    truncated = finish == "MAX_TOKENS"

    if not text:
        if truncated:
            raise AskError(
                "the answer budget ran out before any text was produced — "
                "raise the answer budget in Settings"
            )
        raise AskError(
            "Gemini returned an empty answer"
            + (f" (finish reason: {finish})" if finish else "")
        )

    if truncated:
        logger.warning(
            "The answer was cut off at the %d token budget", settings.max_tokens
        )

    logger.info(
        "Ask answered in %.1fs with %d words (%d in / %d out tokens, %s)",
        elapsed, len(text.split()), input_tokens, output_tokens, model,
    )
    return Answer(
        text=text, model=model, input_tokens=input_tokens,
        output_tokens=output_tokens, elapsed_seconds=elapsed,
        truncated=truncated,
    )


def estimated_cost(answer: Answer) -> float:
    """Rough cost of one answer in US dollars.

    Uses Flash Lite list pricing. Only ever shown as an order of magnitude —
    the point is to make clear that a question costs a fraction of a cent, not
    to bill anybody.
    """
    return (
        answer.input_tokens / 1_000_000 * 0.10
        + answer.output_tokens / 1_000_000 * 0.40
    )
