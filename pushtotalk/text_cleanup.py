"""
Post-processing for ASR output: collapse pathological repetition loops.

Chirp / Speech-to-Text (like every neural ASR model) can fall into a
degenerate decoding loop on a single chunk and emit the same short phrase
hundreds of times — e.g. a 27 s chunk that returned the 7-word block
``"ich weiß nicht, ob das bei vielen,"`` ~490× (17 165 chars). The model runs
until it hits the request deadline, so the symptom is both a garbage transcript
*and* a chunk that takes the full API timeout to return.

This module detects and collapses that runaway repetition. It is intentionally
conservative: only a block that repeats clearly more often than natural speech
ever would is collapsed, and ordinary emphatic repetition ("no no no") is left
untouched.

Design contract:
- {P} `text` is any string (an ASR transcript, possibly carrying a repeat loop).
- {Q} Returns a string in which every run of a *consecutively* repeated
  word-block (period 1..`max_period_words`) whose repeat count meets the
  pathological threshold is shrunk to `keep` copies. All other words keep their
  original content and order; runs of whitespace collapse to single spaces
  (matching transcriber's existing join). Pure function, no I/O, O(n ·
  max_period_words) work.
"""

import logging

logger = logging.getLogger(__name__)

# How many leading words of a repeated block to retain when collapsing a
# pathological run. Two copies preserve the phrase (and its possibly-real first
# utterance) while killing the explosion.
_KEEP_COPIES = 2

# Longest repeating unit (in words) we look for. A loop in practice is a short
# phrase; 12 words is comfortably above any real hallucination cycle and keeps
# the scan cheap.
_MAX_PERIOD_WORDS = 12

# Minimum consecutive repeats before a run counts as pathological. A single
# word can legitimately repeat a few times in speech (stutter, emphasis), so it
# needs a higher bar than a multi-word phrase, which almost never repeats
# verbatim more than twice in genuine speech.
_MIN_REPEATS_SINGLE_WORD = 6
_MIN_REPEATS_MULTI_WORD = 3


def _min_repeats_for_period(period: int) -> int:
    """Pathological-repeat threshold for a block of `period` words."""
    return _MIN_REPEATS_SINGLE_WORD if period == 1 else _MIN_REPEATS_MULTI_WORD


def collapse_repetitions(
    text: str,
    *,
    max_period_words: int = _MAX_PERIOD_WORDS,
    keep: int = _KEEP_COPIES,
) -> str:
    """Collapse runaway consecutive repetition in an ASR transcript.

    Args:
        text: Transcript text (any language). Empty / whitespace-only input is
            returned unchanged.
        max_period_words: Longest repeating unit, in words, to detect.
        keep: Number of copies of a repeated block to retain when collapsing.

    Returns:
        The de-looped transcript. Identical to the input (modulo whitespace
        normalisation) when no pathological run is present.

    Invariant: every word emitted comes from the input in its original order;
    the function only ever *drops* surplus copies of a detected loop.
    """
    if not text or not text.strip():
        return text

    words: list[str] = text.split()
    n = len(words)
    out: list[str] = []
    i = 0
    dropped = 0

    while i < n:
        # Find, among all periods, the one whose consecutive repetition starting
        # at `i` covers the most words. A losing period mismatches within a
        # rep or two, so this stays cheap on normal text; the winning period
        # consumes its whole run via the `i += ...` jump below (no re-scan).
        best_period = 0
        best_reps = 1
        max_period = min(max_period_words, (n - i) // 2)
        for period in range(1, max_period + 1):
            block = words[i : i + period]
            reps = 1
            j = i + period
            while words[j : j + period] == block:
                reps += 1
                j += period
            if reps >= 2 and reps * period > best_reps * best_period:
                best_period = period
                best_reps = reps

        if best_period and best_reps >= _min_repeats_for_period(best_period):
            kept = min(keep, best_reps)
            out.extend(words[i : i + kept * best_period])
            dropped += (best_reps - kept) * best_period
            i += best_reps * best_period
        else:
            out.append(words[i])
            i += 1

    if dropped:
        logger.warning(
            "Collapsed a repetition loop in transcription: dropped %d of %d "
            "repeated words (likely an ASR decoding loop)",
            dropped,
            n,
        )

    return " ".join(out)
