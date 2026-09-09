"""
Deepgram, used when Google cannot answer.

A deliberately small REST client: one request, one transcript, no streaming and
no diarization. It exists so that a Google outage, a quota wall or a regional
hiccup costs a second of latency instead of the user's recording.

Design contract:
- {P} ``audio_path`` names a readable audio file in a format Deepgram accepts;
  ``api_key`` is non-empty.
- {Q} Returns the recognised text (possibly empty if the audio held no speech),
  or raises ``DeepgramError`` describing exactly which stage failed. Nothing is
  written to disk and the key is never logged.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_API_URL = "https://api.deepgram.com/v1/listen"

_CONTENT_TYPES = {
    ".flac": "audio/flac",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
}


class DeepgramError(RuntimeError):
    """Raised when the Deepgram fallback cannot produce a transcript."""


def transcribe_with_deepgram(
    audio_path: Path,
    *,
    api_key: str,
    model: str = "nova-3",
    timeout: float = 60.0,
    language: str = "multi",
) -> str:
    """Transcribe one audio file through Deepgram's REST API.

    Args:
        audio_path: File to upload. Read once, never modified.
        api_key: Deepgram API key. Must be non-empty.
        model: Deepgram model name.
        timeout: Seconds to wait for the whole request.
        language: ``"multi"`` lets Deepgram detect the language itself, which
            matches this app's mixed-language use.

    Returns:
        The transcript, which may be an empty string when the audio held no
        recognisable speech.

    Raises:
        DeepgramError: If the key is missing, the file cannot be read, the
            request fails, or the response is not in the documented shape.
    """
    if not api_key:
        raise DeepgramError("DEEPGRAM_API_KEY is not set")

    try:
        import requests
    except ImportError as exc:
        raise DeepgramError(f"the requests library is not installed: {exc}") from exc

    try:
        payload = audio_path.read_bytes()
    except OSError as exc:
        raise DeepgramError(f"cannot read {audio_path.name}: {exc}") from exc

    content_type = _CONTENT_TYPES.get(audio_path.suffix.lower(), "audio/flac")
    logger.info(
        "Deepgram: uploading %s (%.0f KB, %s, model=%s)",
        audio_path.name, len(payload) / 1024, content_type, model,
    )

    try:
        response = requests.post(
            _API_URL,
            params={
                "model": model,
                "language": language,
                "punctuate": "true",
                "diarize": "false",
                "smart_format": "true",
                # Deepgram keeps a fraction of submitted audio by default, for
                # model improvement and support. This recording is the user's
                # private dictation, so opt every request out: with this set,
                # audio is held only for as long as the request needs it.
                "mip_opt_out": "true",
            },
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": content_type,
            },
            data=payload,
            timeout=timeout,
        )
    except requests.exceptions.Timeout as exc:
        raise DeepgramError(f"request timed out after {timeout:.0f}s") from exc
    except requests.exceptions.RequestException as exc:
        raise DeepgramError(f"request failed: {exc}") from exc

    if response.status_code != 200:
        detail = response.text.strip()[:200] if response.text else ""
        raise DeepgramError(f"HTTP {response.status_code}: {detail}")

    try:
        data = response.json()
    except ValueError as exc:
        raise DeepgramError(f"response was not JSON: {exc}") from exc

    try:
        channels = data["results"]["channels"]
        alternative = channels[0]["alternatives"][0]
        transcript = alternative.get("transcript", "")
    except (KeyError, IndexError, TypeError) as exc:
        raise DeepgramError(
            f"unexpected response shape ({exc}); Deepgram may have changed "
            f"its API"
        ) from exc

    if not isinstance(transcript, str):
        raise DeepgramError(
            f"transcript field was {type(transcript).__name__}, expected text"
        )

    detected = alternative.get("languages")
    if detected:
        logger.info("Deepgram detected language(s): %s", detected)
    logger.info(
        "Deepgram returned %d chars (%d words)",
        len(transcript), len(transcript.split()),
    )
    return transcript
