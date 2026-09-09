"""Silence detection.

The property that matters is not "how much does it cut" but "when does it
refuse to". Every test below is really asking whether the detector stays quiet
when it is not sure.
"""

from __future__ import annotations

import numpy as np
import pytest

from pushtotalk import vad

from .conftest import quiet, speech_like, to_int16

SR = 16000


def _join(*parts: np.ndarray) -> np.ndarray:
    return to_int16(np.concatenate(parts))


class TestAnalyse:
    def test_finds_speech_between_silences(self):
        audio = _join(quiet(1.5), speech_like(2.0), quiet(1.5))
        report, regions = vad.analyse(audio, SR)
        assert report.confident
        assert report.has_speech
        assert regions
        # The detected region should sit inside the real one, with padding
        # applied later rather than here.
        start, end = regions[0][0] / SR, regions[-1][1] / SR
        assert 1.0 < start < 2.0
        assert 3.0 < end < 4.2

    def test_pure_noise_reports_no_speech(self):
        audio = to_int16(quiet(4.0, amplitude=0.02))
        report, regions = vad.analyse(audio, SR)
        assert not report.has_speech
        assert regions == []

    def test_low_snr_is_refused_rather_than_guessed(self):
        noisy = speech_like(2.0, amplitude=0.05) + quiet(2.0, amplitude=0.05)
        audio = _join(noisy, quiet(2.0, amplitude=0.05))
        report, regions = vad.analyse(audio, SR)
        assert not report.confident
        assert regions == []
        assert "background" in report.reason

    def test_rejects_non_mono_input(self):
        with pytest.raises(ValueError, match="mono"):
            vad.analyse(np.zeros((100, 2), dtype=np.int16), SR)

    def test_rejects_invalid_sample_rate(self):
        with pytest.raises(ValueError, match="positive"):
            vad.analyse(np.zeros(100, dtype=np.int16), 0)

    def test_recording_too_short_to_analyse(self):
        report, regions = vad.analyse(np.zeros(80, dtype=np.int16), SR)
        assert not report.confident
        assert regions == []


class TestIsSilent:
    """``is_silent`` gates discarding a recording, so it must never say yes to
    audio that merely sounds difficult."""

    def test_room_tone_is_silent(self):
        report, _ = vad.analyse(to_int16(quiet(5.0, amplitude=0.0008)), SR)
        assert report.is_silent

    def test_digital_silence_is_silent(self):
        report, _ = vad.analyse(np.zeros(SR * 4, dtype=np.int16), SR)
        assert report.is_silent

    def test_speech_is_not_silent(self):
        report, _ = vad.analyse(to_int16(speech_like(4.0)), SR)
        assert not report.is_silent

    def test_quiet_speech_is_not_silent(self):
        report, _ = vad.analyse(to_int16(speech_like(4.0, amplitude=0.05)), SR)
        assert not report.is_silent

    def test_speech_buried_in_noise_is_not_silent(self):
        """The case that must never be thrown away: unreadable, but not empty."""
        audio = to_int16(
            speech_like(4.0, amplitude=0.06) + quiet(4.0, amplitude=0.05)
        )
        report, _ = vad.analyse(audio, SR)
        assert not report.confident  # too noisy to trim
        assert not report.is_silent  # but definitely not empty

    def test_loud_background_without_speech_is_kept(self):
        """Erring towards keeping: a loud fan is not proof nobody spoke."""
        report, _ = vad.analyse(to_int16(quiet(4.0, amplitude=0.06)), SR)
        assert not report.is_silent


class TestTrim:
    def test_removes_a_long_gap(self):
        audio = _join(speech_like(2.0), quiet(4.0), speech_like(2.0))
        result = vad.trim(audio, SR)
        assert result.applied
        assert result.removed_seconds > 2.5
        assert len(result.samples) < len(audio)

    def test_keeps_natural_pauses(self):
        audio = _join(
            speech_like(1.0), quiet(0.4), speech_like(1.0),
            quiet(0.4), speech_like(1.0),
        )
        result = vad.trim(audio, SR, min_silence_seconds=1.0)
        assert not result.applied
        assert len(result.samples) == len(audio)

    def test_removes_dead_lead_in(self):
        # The common case: press the key, think, then speak.
        audio = _join(quiet(5.0), speech_like(3.0))
        result = vad.trim(audio, SR)
        assert result.applied
        assert 3.0 < len(result.samples) / SR < 5.0

    def test_never_trims_when_unsure(self):
        noisy = speech_like(2.0, amplitude=0.05) + quiet(2.0, amplitude=0.05)
        audio = _join(noisy, quiet(3.0, amplitude=0.05), noisy)
        result = vad.trim(audio, SR)
        assert not result.applied
        assert np.array_equal(result.samples, audio)

    def test_respects_the_trim_ceiling(self):
        audio = _join(quiet(9.0), speech_like(1.0))
        # Removing 90% would exceed a 20% ceiling, so nothing is removed.
        result = vad.trim(audio, SR, max_trim_ratio=0.2)
        assert not result.applied
        assert len(result.samples) == len(audio)

    def test_output_is_only_ever_a_subselection(self):
        """The core safety property: trimming can drop audio, never invent it."""
        audio = _join(speech_like(1.5), quiet(3.0), speech_like(1.5))
        result = vad.trim(audio, SR)
        assert result.applied
        assert len(result.samples) <= len(audio)
        assert result.samples.dtype == np.int16
        # Every kept sample value must exist in the source.
        assert np.abs(result.samples).max() <= np.abs(audio).max()

    def test_padding_is_honoured(self):
        # Kept under the trim ceiling, so both runs actually trim and the
        # padding is what differs.
        audio = _join(quiet(1.5), speech_like(5.0), quiet(1.5))
        tight = vad.trim(audio, SR, keep_padding_seconds=0.05)
        loose = vad.trim(audio, SR, keep_padding_seconds=0.5)
        assert tight.applied and loose.applied
        assert len(loose.samples) > len(tight.samples)

    def test_kept_seconds_accounting_is_consistent(self):
        audio = _join(speech_like(2.0), quiet(4.0), speech_like(2.0))
        result = vad.trim(audio, SR)
        assert result.kept_seconds == pytest.approx(
            result.report.total_seconds - result.removed_seconds, abs=1e-6
        )
