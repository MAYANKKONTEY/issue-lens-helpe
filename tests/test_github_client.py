"""Unit tests for github_client (all HTTP is mocked; no network access)."""

import base64
import json
import time
from unittest import mock

import pytest
import requests
from requests.structures import CaseInsensitiveDict

import github_client
from github_client import (
    GitHubAPIError,
    GitHubClient,
    GitHubNetworkError,
    InvalidGitHubURLError,
    RateLimitExceededError,
    ResourceNotFoundError,
    parse_github_url,
)

TOKEN = "ghp_SUPERSECRETTOKEN1234567890"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def make_response(status=200, json_body=None, content=None, headers=None, url="https://api.github.com/x"):
    resp = requests.Response()
    resp.status_code = status
    if json_body is not None:
        content = json.dumps(json_body).encode()
    resp._content = content if content is not None else b""
    resp._content_consumed = True
    resp.headers = CaseInsensitiveDict(headers or {})
    resp.url = url
    resp.encoding = "utf-8"
    return resp


class Router:
    """Fake Session.request: dispatch by URL substring, record calls."""

    def __init__(self, routes):
        # routes: list of (substring, response | Exception | callable | list)
        self.routes = routes
        self.calls = []

    def __call__(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        for key, value in self.routes:
            if key in url:
                if isinstance(value, list):
                    value = value.pop(0) if len(value) > 1 else value[0]
                if callable(value) and not isinstance(value, requests.Response):
                    value = value(method, url, **kwargs)
                if isinstance(value, BaseException):
                    raise value
                return value
        raise AssertionError(f"Unexpected request: {method} {url}")

    def urls(self):
        return [c[1] for c in self.calls]


@pytest.fixture
def no_env(monkeypatch):
    for name in ("GITHUB_TOKEN", "GITHUB_API_BASE", "GITHUB_RAW_BASE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def make_client(no_env, sleeps):
    def _make(routes, token=None, **kwargs):
        client = GitHubClient(token=token, sleep=sleeps.append, **kwargs)
        router = Router(routes)
        client.session.request = router
        return client, router
    return _make


# ---------------------------------------------------------------------------
# URL parsing
# ---------------------------------------------------------------------------

VALID_URLS = [
    ("https://github.com/pallets/flask/issues/5000", ("pallets", "flask", 5000)),
    ("http://github.com/pallets/flask/issues/5000", ("pallets", "flask", 5000)),
    ("https://www.github.com/pallets/flask/issues/5000", ("pallets", "flask", 5000)),
    ("github.com/pallets/flask/issues/5000", ("pallets", "flask", 5000)),
    ("www.github.com/pallets/flask/issues/7", ("pallets", "flask", 7)),
    ("  https://github.com/pallets/flask/issues/5000/  ", ("pallets", "flask", 5000)),
    ("https://github.com/pallets/flask/issues/5000?q=1", ("pallets", "flask", 5000)),
    ("https://github.com/pallets/flask/issues/5000#issuecomment-123", ("pallets", "flask", 5000)),
    ("https://github.com/pallets/flask.git/issues/42", ("pallets", "flask", 42)),
    ("https://GitHub.com/pallets/flask/issues/1", ("pallets", "flask", 1)),
    ("pallets/flask#5000", ("pallets", "flask", 5000)),
    ("my-org/my_repo.js#12", ("my-org", "my_repo.js", 12)),
    ("https://github.com/psf/requests", ("psf", "requests", None)),
    ("https://github.com/psf/requests/", ("psf", "requests", None)),
    ("https://github.com/psf/requests.git", ("psf", "requests", None)),
    ("https://github.com/psf/requests/issues", ("psf", "requests", None)),
    ("https://github.com/psf/requests/tree/main/src", ("psf", "requests", None)),
    ("psf/requests", ("psf", "requests", None)),
]


@pytest.mark.parametrize("url,expected", VALID_URLS)
def test_parse_valid_urls(url, expected):
    result = parse_github_url(url)
    assert (result["owner"], result["repo"], result["issue_number"]) == expected
    assert result["is_issue"] is (expected[2] is not None)
    assert set(result) == {"owner", "repo", "issue_number", "is_issue"}


INVALID_URLS = [
    "",
    "   ",
    None,
    "https://gitlab.com/owner/repo/issues/1",
    "https://gist.github.com/owner/abcdef",
    "https://api.github.com/repos/owner/repo/issues/1",
    "https://github.com.evil.com/owner/repo/issues/1",
    "https://github.com/onlyowner",
    "github.com/onlyowner",
    "https://github.com/",
    "https://github.com/owner/repo/issues/abc",
    "https://github.com/owner/repo/issues/0",
    "https://github.com/owner/repo/issues/-3",
    "https://github.com/own_er/repo/issues/1",
    "https://github.com/-owner/repo/issues/1",
    "https://github.com/" + "a" * 40 + "/repo/issues/1",
    "https://github.com/owner/re$po/issues/1",
    "https://github.com/settings/profile",
    "owner/repo#0",
    "owner/repo#abc",
    "ftp://github.com/owner/repo/issues/1",
    "javascript:alert(1)",
]


@pytest.mark.parametrize("url", INVALID_URLS)
def test_parse_invalid_urls(url):
    with pytest.raises(InvalidGitHubURLError):
        parse_github_url(url)


@pytest.mark.parametrize("url", [
    "https://github.com/pallets/flask/pull/5001",
    "https://github.com/pallets/flask/pull/5001/files",
    "github.com/pallets/flask/pull/5001",
])
def test_parse_pull_request_url_friendly_error(url):
    with pytest.raises(InvalidGitHubURLError) as info:
        parse_github_url(url)
    msg = str(info.value).lower()
    assert "pull request" in msg and "issue" in msg


def test_invalid_url_error_is_value_error():
    assert issubclass(InvalidGitHubURLError, ValueError)


def test_parse_issue_url_and_repo_url_helpers():
    assert GitHubClient.parse_issue_url("pallets/flask#3") == ("pallets", "flask", 3)
    assert GitHubClient.parse_repo_url("https://github.com/psf/requests") == ("psf", "requests")
    with pytest.raises(ValueError):
        GitHubClient.parse_issue_url("https://github.com/psf/requests")


# ---------------------------------------------------------------------------
# configuration / auth
# ---------------------------------------------------------------------------

def test_env_base_overrides(monkeypatch):
    monkeypatch.setenv("GITHUB_API_BASE", "http://localhost:8765/api/")
    monkeypatch.setenv("GITHUB_RAW_BASE", "http://localhost:8765/raw")
    client = GitHubClient(token="x")
    assert client.BASE_URL == "http://localhost:8765/api"
    assert client.RAW_BASE_URL == "http://localhost:8765/raw"
    # Class defaults are untouched
    assert GitHubClient.BASE_URL == "https://api.github.com"


def test_default_bases(no_env):
    client = GitHubClient()
    assert client.BASE_URL == "https://api.github.com"
    assert client.RAW_BASE_URL == "https://raw.githubusercontent.com"
    assert client.token is None
    assert "Authorization" not in client.session.headers


def test_auth_headers(no_env):
    client = GitHubClient(token=f"  {TOKEN}  ")
    h = client.session.headers
    assert h["Authorization"] == f"Bearer {TOKEN}"
    assert h["X-GitHub-Api-Version"] == "2022-11-28"
    assert h["Accept"] == "application/vnd.github+json"
    assert TOKEN not in repr(client)


def test_token_from_env(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    monkeypatch.delenv("GITHUB_API_BASE", raising=False)
    assert GitHubClient().token == TOKEN


def test_timeout_is_connect_read_tuple(make_client):
    client, router = make_client([("/repos/o/r", make_response(json_body={"name": "r"}))])
    client.fetch_repo_metadata("o", "r")
    assert router.calls[0][2]["timeout"] == (5, 15)


def test_context_manager_closes_session(no_env):
    client = GitHubClient()
    with mock.patch.object(client.session, "close") as close:
        with client as entered:
            assert entered is client
        close.assert_called_once()


def test_uses_api_base_override_for_requests(make_client):
    client, router = make_client(
        [("/repos/o/r", make_response(json_body={"name": "r"}))], api_base="http://fake:1/api"
    )
    client.fetch_repo_metadata("o", "r")
    assert router.urls()[0] == "http://fake:1/api/repos/o/r"


# ---------------------------------------------------------------------------
# error handling
# ---------------------------------------------------------------------------

def test_403_rate_limit_unauthenticated(make_client):
    reset = int(time.time()) + 600
    client, _ = make_client([("/repos/o/r", make_response(
        403,
        json_body={"message": "API rate limit exceeded for 1.2.3.4."},
        headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset), "X-RateLimit-Limit": "60"},
    ))])
    with pytest.raises(RateLimitExceededError) as info:
        client.fetch_repo_metadata("o", "r")
    msg = str(info.value)
    assert "resets in ~10 min" in msg.lower() or "resets in ~11 min" in msg.lower()
    assert "GITHUB_TOKEN" in msg
    assert info.value.reset_time == reset
    assert info.value.status_code == 403
    assert client.rate_limit.remaining == 0


def test_403_rate_limit_authenticated_does_not_suggest_token(make_client):
    reset = int(time.time()) + 120
    client, _ = make_client([("/repos/o/r", make_response(
        403, json_body={"message": "API rate limit exceeded"},
        headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset)},
    ))], token=TOKEN)
    with pytest.raises(RateLimitExceededError) as info:
        client.fetch_repo_metadata("o", "r")
    assert "GITHUB_TOKEN" not in str(info.value)
    assert TOKEN not in str(info.value)


def test_secondary_rate_limit_message(make_client):
    client, _ = make_client([("/repos/o/r", make_response(
        403, json_body={"message": "You have exceeded a secondary rate limit."},
        headers={"Retry-After": "60"},
    ))])
    with pytest.raises(RateLimitExceededError) as info:
        client.fetch_repo_metadata("o", "r")
    assert "secondary" in str(info.value).lower()
    assert info.value.reset_time is not None


def test_429_is_rate_limit_and_not_retried(make_client, sleeps):
    client, router = make_client([("/repos/o/r", make_response(429, json_body={"message": "slow down"}))])
    with pytest.raises(RateLimitExceededError):
        client.fetch_repo_metadata("o", "r")
    assert len(router.calls) == 1
    assert sleeps == []


def test_403_forbidden_is_not_rate_limit(make_client):
    client, router = make_client([("/repos/o/r", make_response(
        403, json_body={"message": "Repository access blocked"},
        headers={"X-RateLimit-Remaining": "55"},
    ))])
    with pytest.raises(GitHubAPIError) as info:
        client.fetch_repo_metadata("o", "r")
    assert not isinstance(info.value, RateLimitExceededError)
    assert info.value.status_code == 403
    assert "denied" in str(info.value).lower()
    assert "blocked" in str(info.value).lower()
    assert len(router.calls) == 1


def test_403_html_proxy_page_not_rate_limit(make_client):
    client, _ = make_client([("/repos/o/r", make_response(403, content=b"<html>Forbidden</html>"))])
    with pytest.raises(GitHubAPIError) as info:
        client.fetch_repo_metadata("o", "r")
    assert not isinstance(info.value, RateLimitExceededError)


def test_401_bad_token_message_has_no_token(make_client):
    client, _ = make_client(
        [("/repos/o/r", make_response(401, json_body={"message": "Bad credentials"}))], token=TOKEN
    )
    with pytest.raises(GitHubAPIError) as info:
        client.fetch_repo_metadata("o", "r")
    assert info.value.status_code == 401
    assert TOKEN not in str(info.value)


def test_error_body_echoing_token_is_redacted(make_client):
    client, _ = make_client(
        [("/repos/o/r", make_response(422, json_body={"message": f"bad thing {TOKEN}"}))], token=TOKEN
    )
    with pytest.raises(GitHubAPIError) as info:
        client.fetch_repo_metadata("o", "r")
    assert TOKEN not in str(info.value)
    assert "***" in str(info.value)


def test_network_error_message_has_no_token(make_client):
    client, _ = make_client(
        [("/repos/o/r", requests.exceptions.ConnectionError(f"boom {TOKEN}"))], token=TOKEN
    )
    with pytest.raises(GitHubNetworkError) as info:
        client.fetch_repo_metadata("o", "r")
    assert TOKEN not in str(info.value)
    assert TOKEN not in repr(info.value)


def test_repo_404_message(make_client):
    client, _ = make_client([("/repos/o/r", make_response(404, json_body={"message": "Not Found"}))])
    with pytest.raises(ResourceNotFoundError) as info:
        client.fetch_repo_metadata("o", "r")
    assert "Repository 'o/r' was not found" in str(info.value)
    assert info.value.status_code == 404


def test_issue_404_message(make_client):
    client, _ = make_client([("/issues/9", make_response(404, json_body={"message": "Not Found"}))])
    with pytest.raises(ResourceNotFoundError) as info:
        client.fetch_issue("o", "r", 9)
    assert "Issue #9" in str(info.value)


def test_issue_410_deleted(make_client):
    client, _ = make_client([("/issues/9", make_response(410, json_body={"message": "Gone"}))])
    with pytest.raises(ResourceNotFoundError) as info:
        client.fetch_issue("o", "r", 9)
    assert info.value.status_code == 410
    assert "deleted" in str(info.value)


def test_non_json_success_raises_api_error(make_client):
    client, _ = make_client([("/repos/o/r", make_response(200, content=b"<html>proxy</html>"))])
    with pytest.raises(GitHubAPIError):
        client.fetch_repo_metadata("o", "r")


# ---------------------------------------------------------------------------
# retries
# ---------------------------------------------------------------------------

def test_retry_on_503_then_success(make_client, sleeps):
    client, router = make_client([("/repos/o/r", [
        make_response(503),
        make_response(502),
        make_response(json_body={"name": "r", "default_branch": "dev"}),
    ])])
    meta = client.fetch_repo_metadata("o", "r")
    assert meta.default_branch == "dev"
    assert len(router.calls) == 3
    assert len(sleeps) == 2
    assert 0.5 <= sleeps[0] <= 0.75 and 1.0 <= sleeps[1] <= 1.25
    assert sum(sleeps) <= GitHubClient.MAX_TOTAL_RETRY_WAIT


def test_retry_gives_up_after_max_attempts(make_client, sleeps):
    client, router = make_client([("/repos/o/r", make_response(500))])
    with pytest.raises(GitHubAPIError) as info:
        client.fetch_repo_metadata("o", "r")
    assert info.value.status_code == 500
    assert len(router.calls) == 3


def test_retry_on_timeout_then_success(make_client, sleeps):
    client, router = make_client([("/repos/o/r", [
        requests.exceptions.ReadTimeout("slow"),
        make_response(json_body={"name": "r"}),
    ])])
    assert client.fetch_repo_metadata("o", "r").name == "r"
    assert len(router.calls) == 2


def test_timeout_exhausted_raises_network_error(make_client, sleeps):
    client, router = make_client([("/repos/o/r", requests.exceptions.ConnectTimeout("slow"))])
    with pytest.raises(GitHubNetworkError):
        client.fetch_repo_metadata("o", "r")
    assert len(router.calls) == 3


def test_no_retry_on_404(make_client, sleeps):
    client, router = make_client([("/repos/o/r", make_response(404))])
    with pytest.raises(ResourceNotFoundError):
        client.fetch_repo_metadata("o", "r")
    assert len(router.calls) == 1
    assert sleeps == []


def test_retry_after_small_is_respected(make_client, sleeps):
    client, router = make_client([("/repos/o/r", [
        make_response(503, headers={"Retry-After": "2"}),
        make_response(json_body={"name": "r"}),
    ])])
    client.fetch_repo_metadata("o", "r")
    assert sleeps == [2.0]


def test_retry_after_large_is_not_waited(make_client, sleeps):
    client, router = make_client([("/repos/o/r", [
        make_response(503, headers={"Retry-After": "120"}),
        make_response(json_body={"name": "r"}),
    ])])
    with pytest.raises(GitHubAPIError):
        client.fetch_repo_metadata("o", "r")
    assert sleeps == []
    assert len(router.calls) == 1


# ---------------------------------------------------------------------------
# issues
# ---------------------------------------------------------------------------

ISSUE = {
    "title": "Crash on start",
    "body": "Steps...",
    "state": "open",
    "html_url": "https://github.com/o/r/issues/5",
    "user": {"login": "alice"},
    "created_at": "2024-01-01T00:00:00Z",
    "updated_at": "2024-01-02T00:00:00Z",
    "labels": [{"name": "bug"}, {"name": "good first issue"}],
    "comments": 8,
}


def _comment(login, body, typ="User"):
    return {"user": {"login": login, "type": typ}, "body": body}


def test_fetch_issue_skips_bots_and_caps_comments(make_client):
    comments = [
        _comment("dependabot[bot]", "bump"),
        _comment("ci", "CI report", typ="Bot"),
        _comment("bob", "x" * 5000),
        _comment("carol", "  "),
        _comment("dave", "two"),
        _comment("erin", "three"),
        _comment("frank", "four"),
        _comment("gina", "five"),
        _comment("hank", "six"),
    ]
    client, router = make_client([
        ("/issues/5/comments", make_response(json_body=comments)),
        ("/issues/5", make_response(json_body=ISSUE)),
    ])
    issue = client.fetch_issue("o", "r", 5)
    assert issue.title == "Crash on start"
    assert issue.labels == ["bug", "good first issue"]
    assert issue.updated_at == "2024-01-02T00:00:00Z"
    assert issue.is_pull_request is False
    assert len(issue.top_comments) == 5
    assert issue.top_comments[0] == "x" * 1000
    assert issue.top_comments[1:] == ["two", "three", "four", "five"]
    assert all("bump" not in c and "CI report" not in c for c in issue.top_comments)


def test_fetch_issue_comments_failure_does_not_fail(make_client):
    client, _ = make_client([
        ("/issues/5/comments", make_response(500)),
        ("/issues/5", make_response(json_body=ISSUE)),
    ])
    issue = client.fetch_issue("o", "r", 5)
    assert issue.top_comments == []
    assert issue.comments_count == 8


def test_fetch_issue_comments_rate_limited_does_not_fail(make_client):
    client, _ = make_client([
        ("/issues/5/comments", make_response(403, headers={"X-RateLimit-Remaining": "0"})),
        ("/issues/5", make_response(json_body=ISSUE)),
    ])
    assert client.fetch_issue("o", "r", 5).top_comments == []


def test_fetch_issue_no_comments_skips_request(make_client):
    client, router = make_client([("/issues/5", make_response(json_body={**ISSUE, "comments": 0}))])
    client.fetch_issue("o", "r", 5)
    assert len(router.calls) == 1


def test_fetch_issue_detects_pull_request(make_client):
    pr = {**ISSUE, "comments": 0, "pull_request": {"url": "https://api.github.com/repos/o/r/pulls/5"}}
    client, _ = make_client([("/issues/5", make_response(json_body=pr))])
    issue = client.fetch_issue("o", "r", 5)
    assert issue.is_pull_request is True


def test_fetch_issue_truncates_large_body(make_client):
    big = {**ISSUE, "comments": 0, "body": "a" * 50_000}
    client, _ = make_client([("/issues/5", make_response(json_body=big))])
    issue = client.fetch_issue("o", "r", 5)
    assert issue.body.startswith("a" * 20_000)
    assert len(issue.body) < 20_100
    assert "truncated" in issue.body


def test_fetch_issue_null_fields(make_client):
    data = {"title": None, "body": None, "state": None, "user": None, "labels": None, "comments": None}
    client, _ = make_client([("/issues/5", make_response(json_body=data))])
    issue = client.fetch_issue("o", "r", 5)
    assert issue.title == "Issue #5"
    assert issue.body == ""
    assert issue.author == "unknown"
    assert issue.labels == []


def test_fetch_issue_rejects_bad_number(make_client):
    client, router = make_client([])
    with pytest.raises(ValueError):
        client.fetch_issue("o", "r", 0)
    assert router.calls == []


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------

def test_fetch_readme_decodes_and_missing_returns_empty(make_client):
    content = base64.b64encode("# Hello\nWorld".encode()).decode()
    client, _ = make_client([("/repos/o/r/readme", make_response(json_body={"content": content}))])
    assert client.fetch_readme("o", "r") == "# Hello\nWorld"
    client2, _ = make_client([("/readme", make_response(404))])
    assert client2.fetch_readme("o", "r") == ""


# ---------------------------------------------------------------------------
# file tree
# ---------------------------------------------------------------------------

def _tree(paths, truncated=False):
    return {
        "tree": [{"path": p, "type": "blob"} for p in paths] + [{"path": "src", "type": "tree"}],
        "truncated": truncated,
    }


def test_file_tree_filters_and_sorts(make_client):
    paths = [
        "src/z.py", "src/a.py", "README.md", "node_modules/x/index.js", "dist/app.js",
        "img/logo.png", "static/app.min.js", "styles/site.min.css", "pkg/lib/site-packages/m.py",
        ".github/workflows/ci.yml", "Cargo.lock",
    ]
    client, router = make_client([("/git/trees/dev", make_response(json_body=_tree(paths)))])
    result = client.fetch_file_tree("o", "r", default_branch="dev")
    assert result == ["README.md", "src/a.py", "src/z.py"]
    assert client.last_tree_truncated is False
    assert router.calls[0][2]["params"] == {"recursive": "1"}


def test_file_tree_truncated_flag(make_client):
    client, _ = make_client([("/git/trees/main", make_response(json_body=_tree(["a.py"], truncated=True)))])
    assert client.fetch_file_tree("o", "r") == ["a.py"]
    assert client.last_tree_truncated is True


def test_file_tree_max_items_keeps_shallow_paths(make_client):
    paths = ["a/b/c/deep.py", "z.py", "m/mid.py", "a.py"]
    client, _ = make_client([("/git/trees/main", make_response(json_body=_tree(paths)))])
    result = client.fetch_file_tree("o", "r", max_items=3)
    assert result == ["a.py", "m/mid.py", "z.py"]
    assert client.last_tree_truncated is True


def test_file_tree_falls_back_to_master_only_from_main(make_client):
    client, router = make_client([
        ("/git/trees/main", make_response(404)),
        ("/git/trees/master", make_response(json_body=_tree(["x.py"]))),
    ])
    assert client.fetch_file_tree("o", "r") == ["x.py"]
    assert any("/git/trees/master" in u for u in router.urls())


def test_file_tree_explicit_branch_no_master_fallback(make_client):
    client, router = make_client([("/git/trees/", make_response(404))])
    assert client.fetch_file_tree("o", "r", default_branch="develop") == []
    assert len(router.calls) == 1
    assert client.last_tree_error


def test_file_tree_rate_limit_propagates(make_client):
    client, _ = make_client([("/git/trees/main", make_response(403, headers={"X-RateLimit-Remaining": "0"}))])
    with pytest.raises(RateLimitExceededError):
        client.fetch_file_tree("o", "r")


def test_file_tree_other_errors_return_empty(make_client):
    client, _ = make_client([("/git/trees/main", make_response(403, json_body={"message": "blocked"}))])
    assert client.fetch_file_tree("o", "r") == []
    assert "403" in client.last_tree_error


def test_file_tree_resets_flags_between_calls(make_client):
    client, _ = make_client([("/git/trees/main", [
        make_response(json_body=_tree(["a.py"], truncated=True)),
        make_response(json_body=_tree(["a.py"])),
    ])])
    client.fetch_file_tree("o", "r")
    assert client.last_tree_truncated is True
    client.fetch_file_tree("o", "r")
    assert client.last_tree_truncated is False


# ---------------------------------------------------------------------------
# file content
# ---------------------------------------------------------------------------

def test_file_content_quotes_path_and_uses_ref(make_client):
    client, router = make_client([("raw.githubusercontent.com", make_response(content=b"print('hi')\n"))])
    text = client.fetch_file_content("o", "r", "docs/my file#1 é.py", ref="dev")
    assert text == "print('hi')\n"
    url = router.urls()[0]
    assert url == "https://raw.githubusercontent.com/o/r/dev/docs/my%20file%231%20%C3%A9.py"
    assert router.calls[0][2].get("stream") is True


def test_file_content_branch_kwarg_and_default_head(make_client):
    client, router = make_client([("raw.githubusercontent.com", make_response(content=b"x"))])
    client.fetch_file_content("o", "r", "a.py", branch="feature/x")
    client.fetch_file_content("o", "r", "a.py")
    assert router.urls()[0] == "https://raw.githubusercontent.com/o/r/feature/x/a.py"
    assert router.urls()[1] == "https://raw.githubusercontent.com/o/r/HEAD/a.py"


def test_file_content_raw_base_override(make_client):
    client, router = make_client([("fake-raw", make_response(content=b"x"))], raw_base="http://fake-raw:9/")
    client.fetch_file_content("o", "r", "a.py", ref="main")
    assert router.urls()[0] == "http://fake-raw:9/o/r/main/a.py"


def test_file_content_binary_returns_none(make_client):
    client, _ = make_client([("raw.githubusercontent.com", make_response(content=b"\x89PNG\x00\x00data"))])
    assert client.fetch_file_content("o", "r", "a.dat", ref="main") is None


def test_file_content_is_bounded(make_client):
    big = b"a" * (GitHubClient.MAX_FILE_BYTES * 3)
    client, _ = make_client([("raw.githubusercontent.com", make_response(content=big))])
    text = client.fetch_file_content("o", "r", "a.txt", ref="main")
    assert len(text) == GitHubClient.MAX_FILE_BYTES


def test_file_content_truncation_mid_utf8_char_still_decodes(make_client):
    big = "é".encode() * GitHubClient.MAX_FILE_BYTES
    client, _ = make_client([("raw.githubusercontent.com", make_response(content=big))])
    text = client.fetch_file_content("o", "r", "a.txt", ref="main")
    assert text is not None and text.startswith("éé")


def test_file_content_404_returns_none_without_fallback(make_client):
    client, router = make_client([("raw.githubusercontent.com", make_response(404))])
    assert client.fetch_file_content("o", "r", "missing.py", ref="main") is None
    assert len(router.calls) == 1


def test_file_content_falls_back_to_contents_api_on_non_404(make_client):
    encoded = base64.b64encode(b"hello\n").decode()
    client, router = make_client([
        ("raw.githubusercontent.com", make_response(403)),
        ("/contents/", make_response(json_body={"type": "file", "size": 6, "content": encoded})),
    ])
    assert client.fetch_file_content("o", "r", "dir/a b.py", ref="dev") == "hello\n"
    api_call = router.calls[-1]
    assert api_call[1] == "https://api.github.com/repos/o/r/contents/dir/a%20b.py"
    assert api_call[2]["params"] == {"ref": "dev"}


def test_file_content_falls_back_on_network_error(make_client):
    encoded = base64.b64encode(b"ok").decode()
    client, _ = make_client([
        ("raw.githubusercontent.com", requests.exceptions.ConnectionError("down")),
        ("/contents/", make_response(json_body={"type": "file", "content": encoded})),
    ])
    assert client.fetch_file_content("o", "r", "a.py", ref="main") == "ok"


def test_file_content_contents_api_directory_returns_none(make_client):
    client, _ = make_client([
        ("raw.githubusercontent.com", make_response(500)),
        ("/contents/", make_response(json_body=[{"name": "x"}])),
    ])
    assert client.fetch_file_content("o", "r", "dir", ref="main") is None


def test_file_content_empty_path(make_client):
    client, router = make_client([])
    assert client.fetch_file_content("o", "r", "", ref="main") is None
    assert router.calls == []


# ---------------------------------------------------------------------------
# rate limit status
# ---------------------------------------------------------------------------

def test_get_rate_limit_status(make_client):
    body = {"resources": {"core": {"limit": 5000, "remaining": 4999, "reset": 1700000000}}}
    client, _ = make_client([("/rate_limit", make_response(json_body=body))], token=TOKEN)
    status = client.get_rate_limit_status()
    assert status["limit"] == 5000
    assert status["remaining"] == 4999
    assert status["authenticated"] is True
    assert status["reset_time"].endswith("UTC")


def test_get_rate_limit_status_failure_falls_back(make_client):
    client, _ = make_client([("/rate_limit", requests.exceptions.ConnectionError("x"))])
    status = client.get_rate_limit_status()
    assert status["reset_time"] == "Unknown"
    assert status["authenticated"] is False


def test_rate_limit_headers_tracked(make_client):
    client, _ = make_client([("/repos/o/r", make_response(
        json_body={"name": "r"},
        headers={"X-RateLimit-Limit": "5000", "X-RateLimit-Remaining": "42", "X-RateLimit-Reset": "123"},
    ))])
    client.fetch_repo_metadata("o", "r")
    assert client.rate_limit.remaining == 42
    assert client.rate_limit["limit"] == 5000


def test_public_aliases_exist():
    for name in ("get_repository", "get_issue", "get_readme", "get_file_tree", "get_file_content"):
        assert callable(getattr(GitHubClient, name))
    assert github_client.GitHubRateLimitError is RateLimitExceededError
    assert github_client.GitHubResourceNotFoundError is ResourceNotFoundError
