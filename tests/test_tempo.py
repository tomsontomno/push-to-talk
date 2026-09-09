"""The atempo filter chain used for the pitch-preserving speed-up."""

from __future__ import annotations

import math

import pytest

from pushtotalk.tempo import atempo_chain


class TestAtempoChain:
    @pytest.mark.parametrize("speed", [1.0, 1.02, 1.5, 2.0, 2.5, 3.0, 4.0])
    def test_stages_multiply_back_to_the_requested_speed(self, speed):
        chain = atempo_chain(speed)
        factors = [float(part.split("=")[1]) for part in chain.split(",")]
        assert math.prod(factors) == pytest.approx(speed, rel=1e-5)

    @pytest.mark.parametrize("speed", [2.0001, 2.5, 3.0, 4.0])
    def test_no_stage_exceeds_the_conservative_limit(self, speed):
        """Older ffmpeg caps a single atempo at 2.0."""
        factors = [
            float(part.split("=")[1]) for part in atempo_chain(speed).split(",")
        ]
        assert all(factor <= 2.0 + 1e-9 for factor in factors)

    def test_rejects_non_positive_speed(self):
        with pytest.raises(ValueError, match="positive"):
            atempo_chain(0.0)
