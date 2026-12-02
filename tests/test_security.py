"""Security regression tests (secrets, private repos, URL handling, rendering, abuse limits)."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import pytest

import github_client
import pipeline
from github_client import GitHubClient, RepoMetadata
from sample_data import SAMPLE_ISSUES

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


class _Resp:
    def __init__(self, status: int, data: Any) -> None:
        self.status_code = status
        self._data = data
        self.headers: Dict[str, str] = {}
        self.text = json.dumps(data)

    def json(self) -> Any:
        return self._data

    def iter_content(self, chunk_size: int = 1):
        yield self.text.encode()

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN", "GEMMA_MODEL", "DEBUG",
                "MAX_ANALYSES_PER_HOUR", "MAX_ANALYSES_PER_SESSION_PER_HOUR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ALLOW_USER_KEYS", "true")
    monkeypatch.setattr(
        github_client.GitHubClient,
        "get_rate_limit_status",
        lambda self: {"limit": 60, "remaining": 59, "reset_time": "12:00:00 UTC", "authenticated": False},
    )
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


# ---------------------------------------------------------------------------
# Private repositories must never be analyzed (server token could read them,
# and results land in the shared, link-shareable cache).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", [
    {"private": True},
    {"private": False, "visibility": "internal"},
    {"visibility": "private"},
])
def test_repo_metadata_reports_private(payload):
    c = GitHubClient(token="ghp_SERVER")
    data = {"name": "r", "full_name": "corp/r", "default_branch": "main", **payload}
    c.session.request = lambda m, u, **k: _Resp(200, data)
    assert c.fetch_repo_metadata("corp", "r").private is True


def test_public_repo_metadata_is_not_private():
    c = GitHubClient(token="ghp_SERVER")
    c.session.request = lambda m, u, **k: _Resp(200, {"name": "r", "private": False, "visibility": "public"})
    assert c.fetch_repo_metadata("o", "r").private is False


def test_pipeline_refuses_private_repository(monkeypatch):
    fetched: List[str] = []

    class PrivateRepoClient:
        def __init__(self, token=None, **kw):
            pass

        def close(self):
            pass

        def fetch_repo_metadata(self, owner, repo):
            return RepoMetadata(owner=owner, name=repo, full_name=f"{owner}/{repo}", description="",
                                default_branch="main", language="Python", stars=0, forks=0, open_issues=0,
                                html_url=f"https://github.com/{owner}/{repo}", private=True)

        def fetch_issue(self, *a, **k):  # pragma: no cover - must not be reached
            fetched.append("issue")
            raise AssertionError("private issue must not be fetched")

    monkeypatch.setattr(pipeline, "GitHubClient", PrivateRepoClient)
    with pytest.raises(pipeline.PipelineError) as exc:
        pipeline.run_analysis("https://github.com/corp/secret/issues/1", gemini_api_key=None,
                              github_token="ghp_SERVER", use_demo_fallback=False)
    assert exc.value.kind == "not_found"
    assert "private" in exc.value.user_message.lower()
    assert fetched == []


# ---------------------------------------------------------------------------
# Dot segments are normalized away by urllib3, so a "../" path would let the
# authenticated request escape /repos/{owner}/{repo}/... on api.github.com.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["../../../user", "a/../../x", "./a", "a/./b", "a//..//b", "..\\..\\user"])
def test_file_fetch_rejects_dot_segments(path):
    c = GitHubClient(token="ghp_SERVER")
    urls: List[str] = []

    def fake(method, url, **kw):
        urls.append(url)
        return _Resp(200, {"type": "file", "content": ""})

    c.session.request = fake
    assert c.fetch_file_content("o", "r", path, branch="main") is None
    assert urls == []


def test_file_fetch_rejects_dot_segment_ref():
    c = GitHubClient(token="ghp_SERVER")
    urls: List[str] = []
    c.session.request = lambda m, u, **k: urls.append(u) or _Resp(200, {})
    assert c.fetch_file_content("o", "r", "src/a.py", branch="../../../user") is None
    assert c.fetch_file_tree("o", "r", branch="../../user") == []
    assert urls == []


def test_normal_paths_still_fetch():
    c = GitHubClient(token="ghp_SERVER")
    urls: List[str] = []

    class Raw(_Resp):
        def iter_content(self, chunk_size=1):
            yield b"print('hi')\n"

    c.session.request = lambda m, u, **k: urls.append(u) or Raw(200, {})
    assert c.fetch_file_content("o", "r", "src/..hidden/a..b.py", branch="feature/x") == "print('hi')\n"
    assert urls and urls[0].endswith("/o/r/feature/x/src/..hidden/a..b.py")


# ---------------------------------------------------------------------------
# AI / issue text rendering: no external images (tracking) or non-GitHub links
# ---------------------------------------------------------------------------


def _app_module():
    import importlib.util
    import types

    # Import only the pure helpers from app.py without executing the page.
    src = open(APP, encoding="utf-8").read()
    start = src.index("_MD_SPECIAL =")
    end = src.index("def field(")
    mod = types.ModuleType("app_helpers")
    mod.__dict__.update({"re": __import__("re"), "pipeline": pipeline, "Any": Any, "Optional": __import__("typing").Optional})
    exec(compile(src[start:end], APP, "exec"), mod.__dict__)
    assert importlib.util  # keep import used
    return mod


@pytest.mark.parametrize("payload, forbidden", [
    ("see ![x](https://attacker.example/p.png?d=1)", "](https://attacker.example"),
    ("[Fix here](https://evil.example/login)", "](https://evil.example"),
    ("[Fix here](javascript:alert(1))", "](javascript:"),
    ("[a] [ref]\n\n[ref]: https://evil.example/x", "]: https://evil.example"),
    ("![x][img]\n[img]: https://attacker.example/p.png", "]: https://attacker.example"),
    ("[x](<https://evil.example/a b>)", "](<"),
    ("<img src=x onerror=alert(1)>", "<img"),
])
def test_ai_text_neutralizes_links_and_images(payload, forbidden):
    h = _app_module()
    out = h.ai_text(payload)
    assert forbidden not in out, out


def test_ai_text_keeps_github_links_and_code():
    h = _app_module()
    out = h.ai_text("See [the file](https://github.com/o/r/blob/main/a.py#L3) and `x[0](y)` and **bold**")
    assert "[the file](https://github.com/o/r/blob/main/a.py#L3)" in out
    # Inside code the link syntax is broken with an invisible zero-width space: same visible text.
    assert "`x[0](y)`" in out.replace("\u200b", "") and "**bold**" in out


def test_ai_text_bare_urls_are_not_autolinked_but_github_ones_are():
    h = _app_module()
    out = h.ai_text("go to https://evil.example/x or www.evil.example, see https://github.com/o/r/issues/1")
    assert "https://evil.example" not in out and "www.evil" not in out
    assert "https://github.com/o/r/issues/1" in out
    assert out.replace("\u200b", "").startswith("go to https://evil.example/x or www.evil.example")


def test_ai_text_is_fast_on_adversarial_input():
    import time

    h = _app_module()
    for payload in ("](" * 4000, "![" * 4000, "\n[" * 4000, "](<" + " " * 8000, "https://" * 1000, "`" * 8000):
        t = time.perf_counter()
        h.ai_text(payload)
        assert time.perf_counter() - t < 0.5


def _bundle_with(text: str) -> pipeline.AnalysisBundle:
    b = pipeline.load_demo_bundle(next(iter(SAMPLE_ISSUES)))
    b.mode = "live"
    b.analysis = b.analysis.model_copy(update={"issue_summary": text, "beginner_explanation": text})
    checklist = list(b.analysis.contribution_checklist)
    if checklist:
        checklist[0] = checklist[0].model_copy(update={"details": text})
        b.analysis = b.analysis.model_copy(update={"contribution_checklist": checklist})
    return b


def _texts(at: AppTest) -> List[str]:
    vals: List[str] = []
    for coll in (at.markdown, at.caption, at.info, at.warning):
        vals.extend(str(getattr(e, "value", "")) for e in coll)
    vals.extend(str(c.proto.help or "") for c in at.checkbox)
    return vals


def test_rendered_ai_output_has_no_external_images_or_links(monkeypatch):
    evil = "Click ![p](https://attacker.example/t.png) or [login](https://evil.example/oauth)"
    monkeypatch.setattr(pipeline, "run_analysis", lambda url, **kw: _bundle_with(evil))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input(key="issue_input").input("acme/widgets#1")
    at.button[0].click().run()
    assert not at.exception
    joined = "\n".join(_texts(at))
    assert "Click" in joined
    assert "](https://attacker.example" not in joined
    assert "](https://evil.example" not in joined


def test_user_key_inputs_are_length_capped():
    at = AppTest.from_file(APP, default_timeout=60).run()
    for key in ("user_gemini_key", "user_github_token"):
        assert at.text_input(key=key).max_chars and at.text_input(key=key).max_chars <= 512


# ---------------------------------------------------------------------------
# Abuse: the per-session limit resets with every new browser session, so a
# process-wide cap must protect the server keys.
# ---------------------------------------------------------------------------


def test_global_hourly_cap_applies_across_sessions(monkeypatch):
    monkeypatch.setenv("MAX_ANALYSES_PER_HOUR", "2")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-server")
    calls: List[str] = []

    def fake(url, **kw):
        calls.append(url)
        b = pipeline.load_demo_bundle("psf/requests#4200")
        b.mode, b.issue_key = "live", url
        return b

    monkeypatch.setattr(pipeline, "run_analysis", fake)
    for n in range(1, 4):  # a brand-new session each time (page reload / scripted client)
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.text_input(key="issue_input").input(f"acme/widgets#{n}")
        at.button[0].click().run()
        assert not at.exception
    assert calls == ["acme/widgets#1", "acme/widgets#2"]
    assert at.error
    msg = at.error[0].value.lower()
    assert "busy" in msg or "limit" in msg


def test_global_cap_does_not_block_users_with_their_own_keys(monkeypatch):
    monkeypatch.setenv("MAX_ANALYSES_PER_HOUR", "1")
    calls: List[str] = []

    def fake(url, **kw):
        calls.append(url)
        b = pipeline.load_demo_bundle("psf/requests#4200")
        b.mode, b.issue_key = "live", url
        return b

    monkeypatch.setattr(pipeline, "run_analysis", fake)
    for n in range(1, 3):
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.text_input(key="user_gemini_key").input("AIza-user-key")
        at.text_input(key="user_github_token").input("ghp_user")
        at.text_input(key="issue_input").input(f"acme/widgets#{n}")
        at.button[0].click().run()
        assert not at.exception
    assert calls == ["acme/widgets#1", "acme/widgets#2"]


def test_global_limiter_is_thread_safe():
    lim = pipeline.GlobalRateLimiter(limit=50, window_s=3600)
    import threading

    results: List[bool] = []

    def worker():
        for _ in range(20):
            results.append(lim.try_acquire()[0])

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 50
