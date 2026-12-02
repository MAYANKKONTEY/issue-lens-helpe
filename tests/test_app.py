"""UI tests for app.py using Streamlit's AppTest (no network: pipeline/GitHub are patched)."""

from __future__ import annotations

import os
from typing import Any, List

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import github_client  # noqa: E402
import pipeline  # noqa: E402
from sample_data import SAMPLE_ISSUES  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
XSS = "<img src=x onerror=alert(1)>"
TABS = ["Overview", "Files & Evidence", "Roadmap", "Tests", "PR Checklist", "Export", "About"]


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN", "GEMMA_MODEL", "DEBUG"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ALLOW_USER_KEYS", "true")
    # Sidebar quota widget must never hit the network in tests.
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


def malicious_bundle(key: str = "evil/repo#13") -> pipeline.AnalysisBundle:
    b = pipeline.load_demo_bundle(next(iter(SAMPLE_ISSUES)))
    b.mode = "live"
    b.warnings = [f"warning {XSS}"]
    b.issue_key = key
    b.issue = dict(b.issue, title=f"Crash {XSS}", author=XSS, labels=[XSS, "bug"],
                   html_url="javascript:alert(1)")
    b.repo = dict(b.repo, full_name=f"evil/{XSS}", language=XSS, html_url="https://evil.example.com")
    b.evidence = [dict(e, path=f"src/{XSS}.py", why_relevant=XSS, url="javascript:alert(2)",
                       explicit_mention=True, verified_keywords=["parse_widget"], match_lines=[3, 4],
                       fetch_error="HTTPError") for e in b.evidence]
    b.analysis = b.analysis.model_copy(update={
        "issue_summary": f"Summary {XSS}",
        "beginner_explanation": XSS,
        "what_is_known": XSS,
    })
    b.cacheable = True
    return b


def patch_run(monkeypatch, factory) -> List[str]:
    calls: List[str] = []

    def fake_run_analysis(issue_url, *, gemini_api_key=None, github_token=None, use_demo_fallback=True,
                          progress=None, **kwargs):
        calls.append(issue_url)
        if progress:
            progress("Loading repository…")
        return factory(issue_url)

    monkeypatch.setattr(pipeline, "run_analysis", fake_run_analysis)
    return calls


def all_text_values(at: AppTest) -> List[str]:
    vals: List[Any] = []
    for coll in (at.markdown, at.caption, at.subheader, at.title, at.warning, at.error, at.info,
                 at.success, at.exception):
        vals.extend(getattr(e, "value", "") for e in coll)
    vals.extend(c.label for c in at.checkbox)
    return [str(v) for v in vals]


def html_markdown(at: AppTest) -> List[str]:
    return [m.value for m in at.markdown if getattr(m.proto, "allow_html", False)]


def walk(node: Any, kind: str, out: List[Any] = None) -> List[Any]:
    out = [] if out is None else out
    if getattr(node, "type", None) == kind:
        out.append(node)
    children = getattr(node, "children", None)
    if isinstance(children, dict):
        for child in children.values():
            walk(child, kind, out)
    return out


def link_urls(at: AppTest) -> List[str]:
    return [n.proto.url for n in walk(at._tree, "link_button")]


def tab_labels(at: AppTest) -> List[str]:
    return [t.label for t in at.tabs]


def new_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60)


# ---------------------------------------------------------------------------


def test_app_loads_without_exceptions():
    at = new_app().run()
    assert not at.exception
    assert not at.error
    labels = [b.label for b in at.button]
    assert "Analyze" in labels
    for key in SAMPLE_ISSUES:  # one chip per sample, not hard-coded
        assert any(key in lbl for lbl in labels)
    # Only the static stylesheet may use unsafe HTML.
    assert all(v.lstrip().startswith("<style>") for v in html_markdown(at))


def test_server_key_is_never_sent_to_browser(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-SERVER-SECRET-123")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_SERVERSECRET")
    at = new_app().run()
    assert not at.exception
    for ti in at.text_input:
        assert "SECRET" not in str(ti.value or "")
    assert not any("SECRET" in v for v in all_text_values(at))
    assert any("server key configured" in v.lower() for v in all_text_values(at))


def test_demo_chip_renders_all_tabs():
    at = new_app().run()
    at.button(key="demo_chip_0").click().run()
    assert not at.exception
    labels = tab_labels(at)
    for name in TABS:
        assert any(name in lbl for lbl in labels), name
    first = next(iter(SAMPLE_ISSUES))
    assert at.query_params.get("issue") == SAMPLE_ISSUES[first]["issue_url"]
    assert at.query_params.get("demo") == "1"
    assert any("Demo sample (pre-computed)" in v or "Demo sample \\(pre\\-computed\\)" in v for v in all_text_values(at))
    # checklist keys are unique (no DuplicateWidgetID) and clicking one persists
    urls = link_urls(at)
    assert urls and all(u.startswith("https://github.com/") for u in urls)
    assert any("/blob/" in u and "#L" in u for u in urls), "evidence links point at blob lines"
    keys = [c.key for c in at.checkbox]
    assert keys and len(keys) == len(set(keys))
    at.checkbox(key=keys[0]).check().run()
    assert not at.exception
    at.button(key="demo_chip_1").click().run()
    at.button(key="demo_chip_0").click().run()
    assert at.checkbox(key=keys[0]).value is True


def test_every_demo_sample_renders():
    at = new_app().run()
    for i, _ in enumerate(SAMPLE_ISSUES):
        at.button(key=f"demo_chip_{i}").click().run()
        assert not at.exception, i


def test_malicious_content_is_escaped(monkeypatch):
    patch_run(monkeypatch, lambda url: malicious_bundle())
    at = new_app().run()
    at.text_input(key="issue_input").input("https://github.com/evil/repo/issues/13")
    at.button[0].click().run()
    assert not at.exception
    assert any("Overview" in lbl for lbl in tab_labels(at))
    # no raw payload in any HTML-enabled element, and nowhere as live markup
    for v in html_markdown(at):
        assert XSS not in v and "onerror" not in v
    for v in all_text_values(at):
        assert "<img" not in v, v
    # escaped title still visible to the user
    assert any("Crash" in v for v in all_text_values(at))
    texts = all_text_values(at)
    assert any("Named in the issue" in v for v in texts)
    assert any("parse_widget" in v and "3, 4" in v for v in texts)
    assert any("could not be fetched" in v for v in texts)
    # unsafe URLs must not become link buttons
    for url in link_urls(at):
        assert url.startswith("https://github.com/"), url
    assert not any("javascript" in u or "evil.example" in u for u in link_urls(at))


def test_invalid_url_shows_error(monkeypatch):
    calls = patch_run(monkeypatch, lambda url: malicious_bundle())
    at = new_app().run()
    at.text_input(key="issue_input").input("https://gitlab.com/foo/bar/issues/1")
    at.button[0].click().run()
    assert not at.exception
    assert at.error, "expected an error message"
    assert calls == [], "pipeline must not run for invalid input"


def test_query_param_triggers_analysis_once(monkeypatch):
    def factory(url):
        b = pipeline.load_demo_bundle("psf/requests#4200")
        b.mode = "live"
        return b

    calls = patch_run(monkeypatch, factory)
    at = new_app()
    at.query_params["issue"] = "https://github.com/psf/requests/issues/4200"
    at.run()
    assert not at.exception
    assert calls == ["psf/requests#4200"]
    assert any("Overview" in lbl for lbl in tab_labels(at))
    at.run()  # reruns must not re-trigger the analysis
    assert calls == ["psf/requests#4200"]


def test_query_param_demo_flag_loads_demo_without_pipeline(monkeypatch):
    calls = patch_run(monkeypatch, lambda url: malicious_bundle())
    at = new_app()
    key = list(SAMPLE_ISSUES)[-1]
    at.query_params["issue"] = SAMPLE_ISSUES[key]["issue_url"]
    at.query_params["demo"] = "1"
    at.run()
    assert not at.exception
    assert calls == []
    assert any("Overview" in lbl for lbl in tab_labels(at))


def test_cache_hits_do_not_count_against_session_limit(monkeypatch):
    monkeypatch.setenv("MAX_ANALYSES_PER_SESSION_PER_HOUR", "1")

    def factory(url):
        b = pipeline.load_demo_bundle("psf/requests#4200")
        b.mode, b.issue_key = "live", url
        return b

    calls = patch_run(monkeypatch, factory)
    at = new_app().run()
    at.text_input(key="issue_input").input("acme/widgets#1")
    at.button[0].click().run()
    assert calls == ["acme/widgets#1"] and not at.error
    at.text_input(key="issue_input").input("https://github.com/acme/widgets/issues/1")
    at.button[0].click().run()  # cache hit: allowed
    assert calls == ["acme/widgets#1"] and not at.error
    at.text_input(key="issue_input").input("acme/widgets#2")
    at.button[0].click().run()  # new issue: over the limit
    assert calls == ["acme/widgets#1"]
    assert at.error and "limit" in at.error[0].value.lower()


def test_pipeline_error_is_friendly(monkeypatch):
    def factory(url):
        raise pipeline.PipelineError("GitHub's rate limit was reached.", "rate_limited")

    patch_run(monkeypatch, factory)
    at = new_app().run()
    at.text_input(key="issue_input").input("acme/widgets#99")
    at.button[0].click().run()
    assert not at.exception
    assert at.error and "rate limit" in at.error[0].value.lower()


def test_unexpected_render_error_is_contained(monkeypatch):
    def factory(url):
        b = pipeline.load_demo_bundle("psf/requests#4200")
        b.analysis = None  # nonsense analysis object must not crash the page
        return b

    patch_run(monkeypatch, factory)
    at = new_app().run()
    at.text_input(key="issue_input").input("acme/widgets#5")
    at.button[0].click().run()
    assert not at.exception
