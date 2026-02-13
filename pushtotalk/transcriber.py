"""
Google Cloud Speech-to-Text V2 transcription with Chirp 3.

Handles chunked audio transcription with parallel processing,
retries, and graceful error handling.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

from google.api_core.client_options import ClientOptions
from google.api_core.exceptions import GoogleAPIError
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech

from .config import get_config

logger = logging.getLogger(__name__)

# Module-level client (reused across calls)
_client: Optional[SpeechClient] = None


def _get_client() -> SpeechClient:
    """Get or create a reusable Speech client."""
    global _client
    config = get_config()

    if _client is None:
        _client = SpeechClient(
            client_options=ClientOptions(
                api_endpoint=f"{config.region}-speech.googleapis.com",
            )
        )
        logger.info(
            f"Speech client created (region={config.region}, "
            f"project={config.google_cloud_project})"
        )

    return _client


def transcribe_chunks(chunk_paths: List[Path]) -> str:
    """
    Transcribe a list of audio chunk files and concatenate the results.

    Uses parallel processing for speed. Each chunk is retried independently.
    Failed chunks are marked with [TRANSCRIPTION_ERROR] but don't block others.

    Args:
        chunk_paths: Ordered list of audio file paths to transcribe.

    Returns:
        Concatenated transcription text.
    """
    if not chunk_paths:
        return ""

    config = get_config()
    results: List[Tuple[int, str]] = []

    logger.info(
        f"Transcribing {len(chunk_paths)} chunk(s) "
        f"(max {config.max_concurrent_chunks} concurrent)"
    )

    with ThreadPoolExecutor(max_workers=config.max_concurrent_chunks) as executor:
        # Submit all chunks
        future_to_index = {
            executor.submit(_transcribe_single_chunk, path): i
            for i, path in enumerate(chunk_paths)
        }

        # Collect results as they complete
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                text = future.result()
                results.append((index, text))
                logger.info(f"Chunk {index} transcribed: {len(text)} chars")
            except Exception as e:
                logger.error(f"Chunk {index} FAILED after all retries: {e}")
                results.append((index, "[TRANSCRIPTION_ERROR]"))

    # Sort by original order and concatenate
    results.sort(key=lambda x: x[0])
    full_text = " ".join(text for _, text in results if text)

    # Clean up spacing
    full_text = " ".join(full_text.split())

    logger.info(f"Full transcription: {len(full_text)} chars")
    return full_text


def _transcribe_single_chunk(chunk_path: Path) -> str:
    """
    Transcribe a single audio chunk with retries.

    Args:
        chunk_path: Path to the audio file (FLAC, WAV, OGG, etc.)

    Returns:
        Transcribed text.

    Raises:
        Exception: If all retries are exhausted.
    """
    config = get_config()
    last_error: Optional[Exception] = None

    for attempt in range(1, config.api_retries + 1):
        try:
            return _call_recognize_api(chunk_path)

        except GoogleAPIError as e:
            last_error = e
            wait = 2 ** attempt  # Exponential backoff: 2, 4, 8 seconds
            logger.warning(
                f"API error on attempt {attempt}/{config.api_retries} "
                f"for {chunk_path.name}: {e}. Retrying in {wait}s..."
            )
            time.sleep(wait)

        except Exception as e:
            last_error = e
            wait = 2 ** attempt
            logger.warning(
                f"Unexpected error on attempt {attempt}/{config.api_retries} "
                f"for {chunk_path.name}: {e}. Retrying in {wait}s..."
            )
            time.sleep(wait)

    raise RuntimeError(
        f"All {config.api_retries} retries failed for {chunk_path.name}: {last_error}"
    )


def _call_recognize_api(chunk_path: Path) -> str:
    """
    Call the Google Cloud Speech-to-Text V2 Recognize API.

    Uses Chirp 3 model with auto language detection.
    """
    config = get_config()
    client = _get_client()

    # Read audio file
    with open(chunk_path, "rb") as f:
        audio_content = f.read()

    chunk_size_kb = len(audio_content) / 1024
    logger.debug(f"Sending {chunk_path.name} ({chunk_size_kb:.0f} KB) to API")

    # Build recognition config
    recognition_config = cloud_speech.RecognitionConfig(
        auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
        language_codes=config.language_codes,
        model="chirp_3",
    )

    # Build request
    recognizer = (
        f"projects/{config.google_cloud_project}"
        f"/locations/{config.region}"
        f"/recognizers/_"
    )

    request = cloud_speech.RecognizeRequest(
        recognizer=recognizer,
        config=recognition_config,
        content=audio_content,
    )

    # Call API
    response = client.recognize(request=request, timeout=config.api_timeout)

    # Extract text from all results
    texts = []
    for result in response.results:
        if result.alternatives:
            texts.append(result.alternatives[0].transcript)
            if result.language_code:
                logger.debug(f"Detected language: {result.language_code}")

    return " ".join(texts)


def reset_client() -> None:
    """Reset the client (e.g., after config change)."""
    global _client
    _client = None
    logger.info("Speech client reset")
