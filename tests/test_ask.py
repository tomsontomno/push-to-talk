"""Ask mode: response parsing and error mapping.

The API is mocked throughout. What matters here is that every shape Gemini can
return becomes either a usable answer or a message a person can act on — and
that the API key never reaches a log line or an exception.
"""

from __future__ import annotations

import json

import pytest

from pushtotalk import ask
from pushtotalk.settings import AskSettings


class FakeResponse:
    """Stands in for a ``requests.Response``."""

    def __init__(self, status_code: int, payload: dict | None = None,
                 text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text or (json.dumps(payload) if payload else "")

    def json(self):
        if self._payload is None:
            raise ValueError("not JSON")
        return self._payload


def good_payload(text: str = "Zwölf.", finish: str = "STOP",
                 prompt_tokens: int = 37, output_tokens: int = 114) -> dict:
    return {
        "candidates": [{
            "content": {"parts": [{"text": text}]},
            "finishReason": finish,
        }],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": output_tokens,
        },
        "modelVersion": "gemini-flash-lite-latest",
    }


@pytest.fixture
def configured(monkeypatch):
    """A key is present, so ``ask`` gets as far as the request."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-a-real-one")
    return AskSettings()


def stub_post(monkeypatch, response=None, raiser=None):
    """Replace ``requests.post`` and capture what was sent."""
    import requests

    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        if raiser is not None:
            raise raiser
        return response

    monkeypatch.setattr(requests, "post", fake_post)
    return captured


class TestConversationHistory:
    """Gemini can only answer "and in Python?" if it sees what came before."""

    def test_a_lone_question_sends_one_turn(self, configured, monkeypatch):
        sent = stub_post(monkeypatch, FakeResponse(200, good_payload()))
        ask.ask("what is a monad", configured)
        assert [part["role"] for part in sent["json"]["contents"]] == ["user"]

    def test_history_is_replayed_as_alternating_roles(
        self, configured, monkeypatch
    ):
        sent = stub_post(monkeypatch, FakeResponse(200, good_payload()))
        ask.ask(
            "and in Python?", configured,
            history=[
                ask.Turn(question="what is a monad", answer="a wrapper"),
                ask.Turn(question="give an example", answer="Maybe"),
            ],
        )
        contents = sent["json"]["contents"]
        assert [part["role"] for part in contents] == [
            "user", "model", "user", "model", "user",
        ]
        assert contents[0]["parts"][0]["text"] == "what is a monad"
        assert contents[1]["parts"][0]["text"] == "a wrapper"
        assert contents[-1]["parts"][0]["text"] == "and in Python?"

    def test_an_empty_history_matches_no_history(self, configured, monkeypatch):
        sent = stub_post(monkeypatch, FakeResponse(200, good_payload()))
        ask.ask("hello", configured, history=[])
        assert len(sent["json"]["contents"]) == 1

    def test_a_turn_renders_as_labelled_text(self):
        turn = ask.Turn(question="wie geht es", answer="gut")
        assert turn.as_text(you="DU", them="KI") == "DU: wie geht es\n\nKI: gut"


class TestRequestShape:
    def test_sends_system_prompt_and_question(self, configured, monkeypatch):
        sent = stub_post(monkeypatch, FakeResponse(200, good_payload()))
        ask.ask("  Wie viele Zeitzonen hat Frankreich?  ", configured)

        body = sent["json"]
        assert body["systemInstruction"]["parts"][0]["text"] == configured.system_prompt
        assert body["contents"][0]["parts"][0]["text"] == (
            "Wie viele Zeitzonen hat Frankreich?"
        )
        assert body["generationConfig"]["maxOutputTokens"] == configured.max_tokens
        assert configured.model in sent["url"]

    def test_does_not_send_thinking_config(self, configured, monkeypatch):
        """flash-lite-latest rejects thinkingConfig with a 400, and reports zero
        thinking tokens anyway."""
        sent = stub_post(monkeypatch, FakeResponse(200, good_payload()))
        ask.ask("test", configured)
        assert "thinkingConfig" not in sent["json"]["generationConfig"]

    def test_key_travels_in_a_header_never_the_url(self, configured, monkeypatch):
        """As `?key=` it becomes part of the request line.

        requests bakes the full URL into its exception messages, so an ordinary
        unreachable-host error would carry the secret in ``__cause__`` and any
        ``exc_info=True`` log of it would write the key to disk.
        """
        sent = stub_post(monkeypatch, FakeResponse(200, good_payload()))
        ask.ask("test", configured)
        assert sent["headers"]["x-goog-api-key"] == "test-key-not-a-real-one"
        assert "params" not in sent or not sent.get("params")
        assert "test-key-not-a-real-one" not in sent["url"]

    def test_the_key_is_absent_from_a_chained_transport_error(
        self, configured, monkeypatch
    ):
        """The leak path the header move closes: requests' own message."""
        import traceback

        import requests

        stub_post(
            monkeypatch,
            raiser=requests.exceptions.ConnectionError(
                "HTTPSConnectionPool(host='generativelanguage.googleapis.com', "
                "port=443): Max retries exceeded with url: "
                "/v1beta/models/x:generateContent"
            ),
        )
        with pytest.raises(ask.AskError) as caught:
            ask.ask("test", configured)
        rendered = "".join(traceback.format_exception(
            type(caught.value), caught.value, caught.value.__traceback__
        ))
        assert "test-key-not-a-real-one" not in rendered


class TestSuccess:
    def test_returns_the_answer(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(200, good_payload("Zwölf Zonen.")))
        answer = ask.ask("Wie viele?", configured)

        assert answer.text == "Zwölf Zonen."
        assert answer.word_count == 2
        assert answer.input_tokens == 37
        assert answer.output_tokens == 114
        assert answer.model == "gemini-flash-lite-latest"
        assert not answer.truncated

    def test_joins_multiple_parts(self, configured, monkeypatch):
        payload = good_payload()
        payload["candidates"][0]["content"]["parts"] = [
            {"text": "First. "}, {"text": "Second."}
        ]
        stub_post(monkeypatch, FakeResponse(200, payload))
        assert ask.ask("q", configured).text == "First. Second."

    def test_truncated_answer_is_still_returned(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(
            200, good_payload("A long answer cut off mid", finish="MAX_TOKENS")
        ))
        answer = ask.ask("q", configured)
        assert answer.truncated
        assert answer.text.startswith("A long answer")

    def test_cost_is_a_tiny_fraction_of_a_cent(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(200, good_payload()))
        answer = ask.ask("q", configured)
        assert ask.estimated_cost(answer) < 0.0001


class TestFailures:
    def test_empty_question_is_refused_without_a_request(self, configured):
        with pytest.raises(ask.AskError, match="no question"):
            ask.ask("   ", configured)

    def test_missing_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        with pytest.raises(ask.AskError, match="GEMINI_API_KEY"):
            ask.ask("q", AskSettings())

    @pytest.mark.parametrize("status,fragment", [
        (401, "credentials"),
        (403, "credentials"),
        (429, "rate limit"),
        (500, "trouble"),
        (503, "trouble"),
    ])
    def test_http_errors_become_readable(self, configured, monkeypatch,
                                         status, fragment):
        stub_post(monkeypatch, FakeResponse(status, {"error": {"message": "x"}}))
        with pytest.raises(ask.AskError, match=fragment):
            ask.ask("q", configured)

    def test_bad_key_message_is_specific(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(
            400, {"error": {"message": "API key not valid"}}
        ))
        with pytest.raises(ask.AskError, match="API key"):
            ask.ask("q", configured)

    def test_unknown_model(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(
            404, {"error": {"message": "models/nope is not found"}}
        ))
        with pytest.raises(ask.AskError, match="does not know the model"):
            ask.ask("q", configured)

    def test_timeout(self, configured, monkeypatch):
        import requests

        stub_post(monkeypatch, raiser=requests.exceptions.Timeout())
        with pytest.raises(ask.AskError, match="did not answer within"):
            ask.ask("q", configured)

    def test_connection_error_does_not_leak_the_url(self, configured, monkeypatch):
        """The key rides in the query string, so the URL must never be echoed."""
        import requests

        stub_post(monkeypatch, raiser=requests.exceptions.ConnectionError(
            "failed to connect to https://...?key=test-key-not-a-real-one"
        ))
        with pytest.raises(ask.AskError) as caught:
            ask.ask("q", configured)
        assert "test-key-not-a-real-one" not in str(caught.value)

    def test_blocked_prompt(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(
            200, {"promptFeedback": {"blockReason": "SAFETY"}}
        ))
        with pytest.raises(ask.AskError, match="would not answer"):
            ask.ask("q", configured)

    def test_blocked_answer(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(
            200, {"candidates": [{"finishReason": "SAFETY", "content": {}}]}
        ))
        with pytest.raises(ask.AskError, match="safety filter"):
            ask.ask("q", configured)

    def test_no_candidates(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(200, {}))
        with pytest.raises(ask.AskError, match="no answer at all"):
            ask.ask("q", configured)

    def test_empty_text(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(
            200, good_payload("", finish="STOP")
        ))
        with pytest.raises(ask.AskError, match="empty answer"):
            ask.ask("q", configured)

    def test_budget_exhausted_before_any_text(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(
            200, good_payload("", finish="MAX_TOKENS")
        ))
        with pytest.raises(ask.AskError, match="budget ran out"):
            ask.ask("q", configured)

    def test_non_json_response(self, configured, monkeypatch):
        stub_post(monkeypatch, FakeResponse(200, None, text="<html>"))
        with pytest.raises(ask.AskError, match="not JSON"):
            ask.ask("q", configured)


class TestIsConfigured:
    def test_true_with_gemini_key(self, monkeypatch):
        monkeypatch.setenv("GEMINI_API_KEY", "x")
        assert ask.is_configured()

    def test_accepts_the_google_api_key_alias(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "x")
        assert ask.is_configured()

    def test_false_without_a_key(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        assert not ask.is_configured()
