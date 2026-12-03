"""Tests for the dependency-free Gemini REST client used in the in-browser build."""

from unittest import mock

import pytest

import ai_engine
from ai_engine import GeminiRestError, RestGenAIClient, classify_error


class _Resp:
    def __init__(self, status, payload, reason="OK"):
        self.status_code = status
        self._payload = payload
        self.ok = 200 <= status < 300
        self.reason = reason

    def json(self):
        return self._payload


def test_success_builds_request_and_joins_text_parts():
    payload = {"candidates": [{"content": {"parts": [
        {"text": "thinking...", "thought": True}, {"text": '{"a": '}, {"text": "1}"}]}}]}
    with mock.patch("requests.post", return_value=_Resp(200, payload)) as post:
        client = RestGenAIClient("secret-key", timeout_s=7, base_url="https://example.test/")
        out = client.models.generate_content(
            model="gemma-4-26b-a4b-it", contents="hello",
            config={"temperature": 0.2, "max_output_tokens": 100, "response_mime_type": "application/json"})
    assert out.text == '{"a": 1}'
    url = post.call_args.args[0]
    kwargs = post.call_args.kwargs
    assert url == "https://example.test/v1beta/models/gemma-4-26b-a4b-it:generateContent"
    assert kwargs["headers"]["x-goog-api-key"] == "secret-key"
    assert "secret-key" not in url  # key goes in a header, never the URL
    assert kwargs["timeout"] == 7
    assert kwargs["json"]["generationConfig"] == {
        "temperature": 0.2, "maxOutputTokens": 100, "responseMimeType": "application/json"}
    assert kwargs["json"]["contents"][0]["parts"][0]["text"] == "hello"


@pytest.mark.parametrize("status,api_status,expected", [
    (400, "INVALID_ARGUMENT", "bad_request"),
    (401, "UNAUTHENTICATED", "auth"),
    (429, "RESOURCE_EXHAUSTED", "quota"),
    (503, "UNAVAILABLE", "transient"),
    (404, "NOT_FOUND", "not_found"),
])
def test_http_errors_are_classified(status, api_status, expected):
    payload = {"error": {"code": status, "status": api_status, "message": "nope"}}
    with mock.patch("requests.post", return_value=_Resp(status, payload, reason="err")):
        client = RestGenAIClient("k", base_url="https://example.test")
        with pytest.raises(GeminiRestError) as ei:
            client.models.generate_content(model="m", contents="x", config={})
    assert ei.value.code == status
    assert classify_error(ei.value) == expected


def test_invalid_key_message_is_auth():
    payload = {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "API key not valid. Please pass a valid API key."}}
    with mock.patch("requests.post", return_value=_Resp(400, payload)):
        with pytest.raises(GeminiRestError) as ei:
            RestGenAIClient("k", base_url="https://e.test").models.generate_content(model="m", contents="x")
    assert classify_error(ei.value) == "auth"


def test_network_errors_become_transient():
    import requests

    with mock.patch("requests.post", side_effect=requests.exceptions.ConnectionError("boom secret")):
        with pytest.raises(ConnectionError) as ei:
            RestGenAIClient("secret").models.generate_content(model="m", contents="x")
    assert classify_error(ei.value) == "transient"
    assert "secret" not in str(ei.value)


def test_repr_hides_key():
    client = RestGenAIClient("super-secret-key")
    assert "super-secret-key" not in repr(client)
    assert "super-secret-key" not in repr(client.models)


def test_cached_client_falls_back_to_rest_when_sdk_missing():
    ai_engine._cached_genai_client.cache_clear()
    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "google" or name.startswith("google."):
            raise ImportError("no sdk")
        return real_import(name, *args, **kwargs)

    try:
        with mock.patch("builtins.__import__", side_effect=fake_import):
            client = ai_engine.get_genai_client("k", timeout_seconds=5)
        assert isinstance(client, RestGenAIClient)
    finally:
        ai_engine._cached_genai_client.cache_clear()


def test_engine_end_to_end_with_rest_client():
    """A full GemmaEngine analysis succeeds through the REST client."""
    body = ('{"issue_summary": "s", "beginner_explanation": "b", "problem_hypotheses": ["h"], '
            '"relevant_files": [{"file_path": "src/a.py", "why_relevant": "w"}]}')
    payload = {"candidates": [{"content": {"parts": [{"text": body}]}}]}
    with mock.patch("requests.post", return_value=_Resp(200, payload)):
        engine = ai_engine.GemmaEngine(api_key="k", client=RestGenAIClient("k", base_url="https://e.test"))
        result = engine.analyze_issue(
            repo_name="o/r", issue_meta={"number": 1, "title": "t", "body": "uses src/a.py"},
            readme_summary="", file_tree=["src/a.py"],
            evidence_list=[{"path": "src/a.py", "snippet": "1 | x", "confidence_type": "inferred",
                            "start_line": 1, "end_line": 1}],
            use_demo_fallback=False)
    assert result.issue_summary == "s"
    assert [f.file_path for f in result.relevant_files] == ["src/a.py"]
