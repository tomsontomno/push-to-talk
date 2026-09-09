"""Provider dispatch: telling "nobody spoke" apart from "it broke"."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest

from pushtotalk import router, transcriber
from pushtotalk.settings import Settings
from pushtotalk.transcriber import (
    NoSpeechDetected,
    TranscriptionError,
    _ProviderEmpty,
    _sequential,
)


@pytest.fixture(autouse=True)
def clean_router():
    router.reset()
    yield
    router.reset()


@pytest.fixture
def both_providers(monkeypatch):
    """Both providers configured, so ordering decisions are exercised."""
    monkeypatch.setattr(
        transcriber.credentials, "google_project", lambda: "test-project"
    )
    monkeypatch.setattr(
        transcriber.credentials, "deepgram_key", lambda: "test-key"
    )
    return Settings()


def stub_calls(monkeypatch, google, deepgram):
    """Replace both provider calls. Each value is a string or an Exception."""
    calls = []

    def make(name, outcome):
        def call(_path, _settings):
            calls.append(name)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        return call

    monkeypatch.setattr(transcriber, "_call_google", make("google", google))
    monkeypatch.setattr(transcriber, "_call_deepgram", make("deepgram", deepgram))
    return calls


PATH = Path("/tmp/chunk_000.flac")


class TestEmptyVersusFailure:
    def test_both_empty_is_not_an_error(self, both_providers, monkeypatch):
        """The case that used to print three reasons and overflow the overlay."""
        stub_calls(monkeypatch, google="", deepgram="")
        with pytest.raises(_ProviderEmpty):
            _sequential(PATH, both_providers)

    def test_an_empty_result_does_not_count_against_google(
        self, both_providers, monkeypatch
    ):
        """Otherwise a few misfired hotkeys would trip fallback mode."""
        stub_calls(monkeypatch, google="", deepgram="")
        for _ in range(5):
            with pytest.raises(_ProviderEmpty):
                _sequential(PATH, both_providers)
        assert router.state().consecutive_failures == 0
        assert not router.state().in_fallback

    def test_a_real_failure_does_count(self, both_providers, monkeypatch):
        stub_calls(
            monkeypatch,
            google=RuntimeError("503 unavailable"),
            deepgram=RuntimeError("also down"),
        )
        for _ in range(3):
            with pytest.raises(TranscriptionError):
                _sequential(PATH, both_providers)
        assert router.state().in_fallback

    def test_deepgram_rescues_an_empty_google(self, both_providers, monkeypatch):
        stub_calls(monkeypatch, google="", deepgram="das hier")
        text, provider = _sequential(PATH, both_providers)
        assert text == "das hier"
        assert provider == "deepgram"

    def test_google_is_skipped_first_while_in_fallback(
        self, both_providers, monkeypatch
    ):
        for _ in range(3):
            router.record_failure("google", "503")
        calls = stub_calls(monkeypatch, google="from google", deepgram="from deepgram")

        text, provider = _sequential(PATH, both_providers)
        assert provider == "deepgram"
        assert text == "from deepgram"
        assert calls == ["deepgram"]  # Google not called at all

    def test_no_provider_configured_is_an_error(self, monkeypatch):
        monkeypatch.setattr(transcriber.credentials, "google_project", lambda: "")
        monkeypatch.setattr(transcriber.credentials, "deepgram_key", lambda: "")
        with pytest.raises(TranscriptionError, match="no speech provider"):
            _sequential(PATH, Settings())


class TestRetries:
    def test_google_retries_a_transient_failure(self, both_providers, monkeypatch):
        attempts = []

        def flaky(_path, _settings):
            attempts.append(1)
            if len(attempts) < 2:
                raise RuntimeError("temporary")
            return "recovered"

        monkeypatch.setattr(transcriber, "_call_google", flaky)
        monkeypatch.setattr(transcriber, "_call_deepgram", lambda p, s: "")
        monkeypatch.setattr(transcriber.time, "sleep", lambda _s: None)

        text, provider = _sequential(PATH, both_providers)
        assert (text, provider) == ("recovered", "google")
        assert len(attempts) == 2

    def test_an_empty_answer_is_not_retried(self, both_providers, monkeypatch):
        """A provider that heard nothing will hear nothing again."""
        calls = stub_calls(monkeypatch, google="", deepgram="")
        with pytest.raises(_ProviderEmpty):
            _sequential(PATH, both_providers)
        assert calls.count("google") == 1

    def test_a_permanent_error_is_not_retried(self, both_providers, monkeypatch):
        calls = stub_calls(
            monkeypatch, google=RuntimeError("bad"), deepgram="fallback text"
        )
        monkeypatch.setattr(transcriber, "_is_permanent", lambda _exc: True)
        text, _provider = _sequential(PATH, both_providers)
        assert text == "fallback text"
        assert calls.count("google") == 1


class TestTranscribeResult:
    def _prepared(self, tmp_path, monkeypatch, chunks=2):
        """A prepared recording whose encode step is a no-op."""
        import numpy as np

        from pushtotalk.pipeline import PreparedRecording, Segment
        from pushtotalk.vad import SpeechReport

        prepared = PreparedRecording(
            source=tmp_path / "recording_20260101_120000.wav",
            segments=[
                Segment(index=i, samples=np.zeros(16000, dtype=np.int16),
                        sample_rate=16000)
                for i in range(chunks)
            ],
            speed=2.0,
            speech=SpeechReport(True, 8.0, 10.0, -60.0, -20.0, "ok"),
            trimmed_seconds=2.0,
            workdir=tmp_path / "wd",
        )
        monkeypatch.setattr(
            PreparedRecording, "encode", lambda self, seg, **kw: PATH
        )
        return prepared

    def test_all_empty_raises_no_speech_detected(
        self, tmp_path, monkeypatch, both_providers
    ):
        prepared = self._prepared(tmp_path, monkeypatch)
        stub_calls(monkeypatch, google="", deepgram="")
        with pytest.raises(NoSpeechDetected, match="nothing said"):
            transcriber.transcribe(prepared, both_providers)

    def test_all_failed_raises_a_transcription_error(
        self, tmp_path, monkeypatch, both_providers
    ):
        prepared = self._prepared(tmp_path, monkeypatch)
        stub_calls(
            monkeypatch,
            google=RuntimeError("network down"),
            deepgram=RuntimeError("network down"),
        )
        monkeypatch.setattr(transcriber.time, "sleep", lambda _s: None)
        with pytest.raises(TranscriptionError) as caught:
            transcriber.transcribe(prepared, both_providers)
        assert not isinstance(caught.value, NoSpeechDetected)

    def test_a_partial_result_still_returns_text(
        self, tmp_path, monkeypatch, both_providers
    ):
        """One bad chunk must not cost the words from the others."""
        prepared = self._prepared(tmp_path, monkeypatch, chunks=3)
        seen = []

        def sometimes(_path, _settings):
            seen.append(1)
            if len(seen) == 1:
                raise RuntimeError("one bad chunk")
            return "hallo"

        monkeypatch.setattr(transcriber, "_call_google", sometimes)
        monkeypatch.setattr(transcriber, "_call_deepgram", lambda p, s: "")
        monkeypatch.setattr(transcriber.time, "sleep", lambda _s: None)

        single = replace(
            both_providers,
            transcription=replace(
                both_providers.transcription, max_concurrent_chunks=1,
                api_retries=1,
            ),
        )
        result = transcriber.transcribe(prepared, single)
        assert "hallo" in result.text
        assert not result.complete
        assert len(result.failed) == 1


class TestHangGuard:
    """A provider that never answers must not swallow the recording.

    This is the failure that lost a real 2-minute dictation: the pipeline
    prepared its chunks, something below the provider calls stopped responding,
    and `as_completed` waited with no timeout — no log line, no error, no
    fallback, and a shutdown that had to be killed rather than completing.
    """

    def _prepared(self, tmp_path, monkeypatch, chunks=2):
        import numpy as np

        from pushtotalk.pipeline import PreparedRecording, Segment
        from pushtotalk.vad import SpeechReport

        prepared = PreparedRecording(
            source=tmp_path / "recording_20260101_120000.wav",
            segments=[
                Segment(index=i, samples=np.zeros(16000, dtype=np.int16),
                        sample_rate=16000)
                for i in range(chunks)
            ],
            speed=1.5,
            speech=SpeechReport(True, 8.0, 10.0, -60.0, -20.0, "ok"),
            trimmed_seconds=2.0,
            workdir=tmp_path / "wd",
        )
        monkeypatch.setattr(
            PreparedRecording, "encode", lambda self, seg, **kw: PATH
        )
        return prepared

    def _impatient(self, base):
        """Settings whose budget is a fraction of a second."""
        return replace(
            base,
            transcription=replace(
                base.transcription,
                api_timeout_seconds=0.05,
                provider_timeout_seconds=0.05,
                api_retries=1,
                max_concurrent_chunks=2,
            ),
        )

    def test_a_wedged_chunk_is_reported_not_awaited(
        self, tmp_path, monkeypatch, both_providers
    ):
        import threading

        never = threading.Event()
        monkeypatch.setattr(
            transcriber, "_call_google", lambda p, s: never.wait(30) or ""
        )
        monkeypatch.setattr(transcriber, "_call_deepgram", lambda p, s: "")
        monkeypatch.setattr(
            transcriber, "_wall_clock_budget", lambda s, t, w: 0.4
        )
        prepared = self._prepared(tmp_path, monkeypatch, chunks=2)

        began = time.monotonic()
        with pytest.raises(TranscriptionError) as caught:
            transcriber.transcribe(prepared, self._impatient(both_providers))
        elapsed = time.monotonic() - began

        never.set()
        assert elapsed < 10, f"waited {elapsed:.1f}s — the brake did not engage"
        assert "timed out" in str(caught.value)

    def test_finished_chunks_survive_a_wedged_one(
        self, tmp_path, monkeypatch, both_providers
    ):
        """A partial transcript beats silence."""
        import threading

        never = threading.Event()
        seen = []

        def one_hangs(_path, _settings):
            seen.append(1)
            if len(seen) == 1:
                return "erster teil"
            never.wait(30)
            return ""

        monkeypatch.setattr(transcriber, "_call_google", one_hangs)
        monkeypatch.setattr(transcriber, "_call_deepgram", lambda p, s: "")
        monkeypatch.setattr(
            transcriber, "_wall_clock_budget", lambda s, t, w: 0.4
        )
        prepared = self._prepared(tmp_path, monkeypatch, chunks=2)

        settings = replace(
            self._impatient(both_providers),
            transcription=replace(
                self._impatient(both_providers).transcription,
                max_concurrent_chunks=1,
            ),
        )
        result = transcriber.transcribe(prepared, settings)
        never.set()

        assert "erster teil" in result.text
        assert not result.complete
        assert any("timed out" in (o.error or "") for o in result.failed)

    def test_the_budget_grows_with_the_work(self):
        from pushtotalk.settings import Settings

        cfg = Settings()
        small = transcriber._wall_clock_budget(cfg, 1, 1)
        large = transcriber._wall_clock_budget(cfg, 100, 10)
        assert small > cfg.transcription.provider_timeout_seconds
        assert large > small


class TestDeepgramPrivacy:
    """Submitted audio is private dictation, not training material."""

    def test_every_request_opts_out_of_data_retention(self, monkeypatch, tmp_path):
        """Deepgram retains a fraction of audio by default; this turns it off."""
        import requests

        from pushtotalk.deepgram_fallback import transcribe_with_deepgram

        sent = {}

        class Response:
            status_code = 200

            @staticmethod
            def json():
                return {"results": {"channels": [
                    {"alternatives": [{"transcript": "hallo"}]}
                ]}}

        def fake_post(url, **kwargs):
            sent.update(kwargs)
            return Response()

        monkeypatch.setattr(requests, "post", fake_post)
        audio = tmp_path / "chunk_000.flac"
        audio.write_bytes(b"fake flac")

        transcribe_with_deepgram(audio, api_key="k", timeout=5)
        assert sent["params"]["mip_opt_out"] == "true"
