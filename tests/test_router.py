"""Provider routing.

The whole point is that a provider outage stops costing a timeout per chunk, so
the tests are about *when* the switch happens — and, just as importantly, when it
must not.
"""

from __future__ import annotations

import pytest

from pushtotalk import router


@pytest.fixture(autouse=True)
def clean_router():
    router.reset()
    yield
    router.reset()


def fail_google(times: int, detail: str = "503 unavailable") -> None:
    for _ in range(times):
        router.record_failure("google", detail)


class TestOrdering:
    def test_google_first_while_healthy(self):
        assert router.preferred_order(
            google_available=True, deepgram_available=True
        ) == ["google", "deepgram"]

    def test_only_what_is_configured(self):
        assert router.preferred_order(
            google_available=True, deepgram_available=False
        ) == ["google"]
        assert router.preferred_order(
            google_available=False, deepgram_available=True
        ) == ["deepgram"]
        assert router.preferred_order(
            google_available=False, deepgram_available=False
        ) == []

    def test_switches_after_three_failures(self):
        fail_google(2)
        assert router.preferred_order(
            google_available=True, deepgram_available=True
        )[0] == "google"

        fail_google(1)
        assert router.preferred_order(
            google_available=True, deepgram_available=True
        )[0] == "deepgram"

    def test_google_is_still_a_last_resort_in_fallback(self):
        """Demoted, not removed — if Deepgram also fails, try Google anyway."""
        fail_google(3)
        assert router.preferred_order(
            google_available=True, deepgram_available=True
        ) == ["deepgram", "google"]

    def test_no_fallback_without_deepgram(self):
        fail_google(5)
        assert router.preferred_order(
            google_available=True, deepgram_available=False
        ) == ["google"]


class TestStateTransitions:
    def test_success_resets_the_count(self):
        fail_google(2)
        router.record_success("google")
        assert router.state().consecutive_failures == 0
        fail_google(2)
        assert not router.state().in_fallback

    def test_success_ends_fallback_early(self):
        fail_google(3)
        assert router.state().in_fallback
        router.record_success("google")
        assert not router.state().in_fallback

    def test_deepgram_outcomes_do_not_move_google(self):
        router.record_failure("deepgram", "timeout")
        router.record_failure("deepgram", "timeout")
        router.record_failure("deepgram", "timeout")
        assert not router.state().in_fallback
        assert router.state().consecutive_failures == 0

    def test_deepgram_success_does_not_clear_google_failures(self):
        fail_google(2)
        router.record_success("deepgram")
        assert router.state().consecutive_failures == 2

    def test_window_expires(self, monkeypatch):
        fail_google(3)
        assert router.state().in_fallback

        real = router.time.monotonic
        later = real() + router.FALLBACK_MINUTES * 60.0 + 1.0
        monkeypatch.setattr(router.time, "monotonic", lambda: later)

        assert not router.state().in_fallback
        assert router.preferred_order(
            google_available=True, deepgram_available=True
        )[0] == "google"

    def test_window_does_not_extend_on_further_failures(self, monkeypatch):
        """The window is half an hour from the third failure, not rolling."""
        fail_google(3)
        first = router.state().seconds_remaining

        real = router.time.monotonic
        monkeypatch.setattr(router.time, "monotonic", lambda: real() + 60.0)
        fail_google(5)
        later = router.state().seconds_remaining

        assert later < first  # counting down, not reset


class TestDescribe:
    def test_healthy(self):
        assert router.describe() == "Google"

    def test_counts_recent_failures(self):
        fail_google(1)
        assert "1 recent failure" in router.describe()

    def test_explains_fallback_and_when_it_ends(self):
        fail_google(3, "429 quota exceeded")
        text = router.describe()
        assert "Deepgram" in text
        assert "429 quota exceeded" in text
        assert "min" in text


class TestPrimaryProvider:
    """Which provider is asked first is the user's call, not the router's."""

    def test_deepgram_first_when_chosen(self):
        assert router.preferred_order(
            google_available=True, deepgram_available=True, primary="deepgram"
        ) == ["deepgram", "google"]

    def test_google_first_by_default(self):
        assert router.preferred_order(
            google_available=True, deepgram_available=True
        ) == ["google", "deepgram"]

    def test_the_other_one_is_still_the_fallback(self):
        """Choosing a primary must not switch the other provider off."""
        order = router.preferred_order(
            google_available=True, deepgram_available=True, primary="deepgram"
        )
        assert "google" in order

    def test_an_unknown_value_falls_back_to_google_first(self):
        """A typo in settings must not leave the app with no provider."""
        assert router.preferred_order(
            google_available=True, deepgram_available=True, primary="whisper"
        ) == ["google", "deepgram"]

    def test_a_missing_provider_still_wins_over_the_preference(self):
        assert router.preferred_order(
            google_available=True, deepgram_available=False, primary="deepgram"
        ) == ["google"]
        assert router.preferred_order(
            google_available=False, deepgram_available=True, primary="google"
        ) == ["deepgram"]

    def test_the_failure_window_does_not_demote_deepgram(self):
        """That window exists to stop paying Google's timeout, nothing else."""
        for _ in range(router.FAILURES_BEFORE_FALLBACK):
            router.record_failure("google", "503")
        assert router.state().in_fallback
        assert router.preferred_order(
            google_available=True, deepgram_available=True, primary="deepgram"
        ) == ["deepgram", "google"]
