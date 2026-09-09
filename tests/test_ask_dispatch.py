"""The seam between a question, the worker that answers it, and the window.

A spoken question and a typed follow-up take different routes to the same
request, and only one of them has a recording and a reserved job slot behind it.
Getting that wrong leaks a slot or leaves the window waiting forever, and neither
shows up in a lint pass — so the invariant is tested directly: **every dispatch
posts exactly one result, and only a spoken question releases a job.**

``App`` is built with ``__new__`` and given just the attributes these methods
touch. Constructing it for real would claim the single-instance lock, grab the
keyboard and put an icon in the tray.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from pushtotalk import app as app_module
from pushtotalk import result_window
from pushtotalk.app import ACTION_ASK, App, _Job
from pushtotalk.settings import Settings


class FakeWindow:
    """Records what the answer window was asked to do."""

    def __init__(self, warm: bool = False, turns: list | None = None):
        self._warm = warm
        self.turns = turns or []
        self.token = 0
        self.begun: list[tuple[str, bool, str]] = []
        self.resolved: list[str] = []
        self.failed: list[str] = []

    def is_warm(self) -> bool:
        return self._warm

    def begin_pending(self, question, *, follow_up, source=""):
        self.begun.append((question, follow_up, source))
        self.token += 1
        return self.token

    def resolve_pending(self, token, answer, footnote=""):
        self.resolved.append((token, answer))

    def fail_pending(self, token, message):
        self.failed.append((token, message))


class FakeAnswer:
    model = "gemini-flash-lite-latest"
    text = "an answer"
    word_count = 2
    input_tokens = 10
    output_tokens = 3
    elapsed_seconds = 0.4
    truncated = False


@pytest.fixture
def instance(monkeypatch):
    """An App with only the attributes the Ask path touches."""
    application = App.__new__(App)
    application._settings = Settings()
    application._lock = threading.Lock()
    application._in_flight = set()
    application._active_jobs = 0
    application._recording_action = None
    application._tray = None
    application._overlay = None
    application._answers = FakeWindow()
    application._statuses = []
    monkeypatch.setattr(
        App, "_set_status",
        lambda self, text, colour: self._statuses.append(text),
    )
    monkeypatch.setattr(App, "_notify_failure", lambda self, message: None)
    monkeypatch.setattr(App, "_show_overlay", lambda self: False)
    monkeypatch.setattr(App, "_copy", lambda self, text: True)
    # Archiving is exercised in test_conversation.py; keep this off disk.
    monkeypatch.setattr(
        app_module.archive, "archive_transcript",
        lambda *a, **kw: None,
    )
    return application


def stub_ask(monkeypatch, answer=None, error=None):
    """Replace ``ask.ask`` and capture the history it was handed."""
    seen = {}

    def fake_ask(question, settings, history=None):
        seen["question"] = question
        seen["history"] = list(history or [])
        if error is not None:
            raise error
        return answer or FakeAnswer()

    monkeypatch.setattr(app_module.ask, "ask", fake_ask)
    return seen


def run_synchronously(monkeypatch):
    """Make the worker thread and the idle hop run inline, in order."""
    monkeypatch.setattr(
        app_module.threading, "Thread",
        lambda target, args=(), name=None, daemon=None: _Inline(target, args),
    )
    monkeypatch.setattr(
        app_module.GLib, "idle_add",
        lambda function, *args: function(*args),
    )


class _Inline:
    def __init__(self, target, args):
        self._target, self._args = target, args

    def start(self):
        self._target(*self._args)


JOB = _Job(path=Path("/tmp/recording_20260727_120000.wav"), action=ACTION_ASK,
           started=0.0)


class TestSpokenQuestion:
    def test_a_cold_window_starts_a_new_conversation(self, instance, monkeypatch):
        run_synchronously(monkeypatch)
        seen = stub_ask(monkeypatch)
        instance._in_flight.add(str(JOB.path))
        instance._active_jobs = 1

        instance._start_spoken_ask(JOB, "what is a monad", None)

        assert instance._answers.begun == [
            ("what is a monad", False, "recording_20260727_120000.wav")
        ]
        assert seen["history"] == []
        assert instance._answers.resolved == [(1, "an answer")]
        assert instance._active_jobs == 0, "the job slot must be released"
        assert str(JOB.path) not in instance._in_flight

    def test_a_warm_window_threads_the_question_in(self, instance, monkeypatch):
        run_synchronously(monkeypatch)
        seen = stub_ask(monkeypatch)
        instance._answers = FakeWindow(
            warm=True,
            turns=[result_window.Turn(question="what is a monad",
                                      answer="a wrapper")],
        )

        instance._start_spoken_ask(JOB, "and in Python?", None)

        assert instance._answers.begun[0][1] is True, "should be a follow-up"
        assert [turn.question for turn in seen["history"]] == ["what is a monad"]

    def test_with_the_window_disabled_nothing_is_threaded(
        self, instance, monkeypatch
    ):
        run_synchronously(monkeypatch)
        seen = stub_ask(monkeypatch)
        from dataclasses import replace
        instance._settings = replace(
            instance._settings,
            ask=replace(instance._settings.ask, show_window=False),
        )
        window = instance._answers = FakeWindow(warm=True, turns=[
            result_window.Turn(question="old", answer="older")
        ])

        instance._start_spoken_ask(JOB, "a question", None)

        assert window.begun == [], "a hidden window must not be driven"
        assert seen["history"] == []

    def test_a_failure_releases_the_job_and_clears_the_window(
        self, instance, monkeypatch
    ):
        run_synchronously(monkeypatch)
        stub_ask(monkeypatch, error=app_module.ask.AskError("gemini is down"))
        instance._in_flight.add(str(JOB.path))
        instance._active_jobs = 1

        instance._start_spoken_ask(JOB, "a question", None)

        assert instance._answers.failed == [(1, "gemini is down")]
        assert instance._answers.resolved == []
        assert instance._active_jobs == 0
        assert str(JOB.path) not in instance._in_flight

    def test_an_unexpected_error_still_reports_once(self, instance, monkeypatch):
        """A worker that died quietly would leak the slot and hang the window."""
        run_synchronously(monkeypatch)
        stub_ask(monkeypatch, error=ValueError("something odd"))
        instance._active_jobs = 1

        instance._start_spoken_ask(JOB, "a question", None)

        assert len(instance._answers.failed) == 1
        assert instance._active_jobs == 0


class TestTypedFollowUp:
    def test_it_sends_the_history_and_touches_no_job_slot(
        self, instance, monkeypatch
    ):
        run_synchronously(monkeypatch)
        seen = stub_ask(monkeypatch)
        instance._active_jobs = 3  # unrelated work in flight

        instance._on_typed_follow_up(
            "and in Python?",
            [result_window.Turn(question="what is a monad", answer="a wrapper")],
            7,
        )

        assert [turn.question for turn in seen["history"]] == ["what is a monad"]
        assert instance._answers.resolved == [(7, "an answer")]
        assert instance._active_jobs == 3, "a typed question reserved no slot"

    def test_the_window_is_not_told_to_begin_again(self, instance, monkeypatch):
        """The window already showed the question before calling back."""
        run_synchronously(monkeypatch)
        stub_ask(monkeypatch)
        instance._on_typed_follow_up("a question", [], 0)
        assert instance._answers.begun == []

    def test_a_failure_is_reported_without_releasing_anything(
        self, instance, monkeypatch
    ):
        run_synchronously(monkeypatch)
        stub_ask(monkeypatch, error=app_module.ask.AskError("rate limited"))
        instance._active_jobs = 2

        instance._on_typed_follow_up("a question", [], 0)

        assert instance._answers.failed == [(0, "rate limited")]
        assert instance._active_jobs == 2


class TestOverlappingRequests:
    """Ask requests are not serialised, so a reply must say what it answers.

    A second recording can be finished and sent while the first Gemini call is
    still in flight — nothing gates on that, since `_trigger` only guards the
    *recording*. Before tokens, the first reply was pinned to whichever turn
    happened to be last, so the window showed one question with another's
    answer, archived that pairing, and replayed it to the model as history.
    """

    def test_a_late_reply_is_not_pinned_to_a_later_question(
        self, instance, monkeypatch
    ):
        replies = {}

        def deferred_ask(question, settings, history=None):
            answer = type("A", (FakeAnswer,), {"text": f"answer to {question}"})
            replies[question] = answer
            return answer

        monkeypatch.setattr(app_module.ask, "ask", deferred_ask)
        run_synchronously(monkeypatch)
        window = instance._answers

        instance._start_spoken_ask(JOB, "question A", None)
        instance._start_spoken_ask(JOB, "question B", None)

        first_token, second_token = window.begun and (1, 2)
        assert [answer for _t, answer in window.resolved] == [
            "answer to question A", "answer to question B",
        ]
        # Each reply carries its own token, so neither can claim the other's turn.
        assert [token for token, _a in window.resolved] == [
            first_token, second_token,
        ]

    def test_a_late_failure_carries_its_own_token(self, instance, monkeypatch):
        run_synchronously(monkeypatch)
        stub_ask(monkeypatch, error=app_module.ask.AskError("timed out"))
        window = instance._answers

        instance._start_spoken_ask(JOB, "question A", None)
        instance._start_spoken_ask(JOB, "question B", None)

        assert [token for token, _m in window.failed] == [1, 2]
