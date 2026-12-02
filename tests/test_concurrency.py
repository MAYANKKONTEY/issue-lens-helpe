"""Concurrency / reliability regressions found by tests/load/run_pipeline_load.py."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, List

import pytest
import streamlit as st

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

from streamlit.testing.v1 import AppTest  # noqa: E402

import github_client  # noqa: E402
import pipeline  # noqa: E402
from pipeline import PipelineError  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def _run_concurrently(n: int, fn) -> List[Any]:
    out: List[Any] = []
    lock = threading.Lock()

    def worker(i: int) -> None:
        try:
            res = fn(i)
        except BaseException as exc:  # noqa: BLE001
            res = exc
        with lock:
            out.append(res)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert not any(t.is_alive() for t in threads), "deadlock"
    return out


def test_waiters_share_inflight_non_cacheable_result():
    """A degraded result is not cached, but concurrent waiters must not recompute it one by one."""
    cache = pipeline.ResultCache(ttl_seconds=60)
    calls: List[int] = []

    def slow():
        calls.append(1)
        time.sleep(0.3)
        return "degraded"

    res = _run_concurrently(8, lambda i: cache.get_or_compute("k", slow, is_cacheable=lambda v: False))
    assert len(calls) == 1
    assert sorted(hit for _, hit in res) == [False] + [True] * 7
    assert all(v == "degraded" for v, _ in res)
    assert cache.get("k") is None and cache.inflight_count() == 0


def test_waiters_share_issue_errors_but_not_session_limit():
    cache = pipeline.ResultCache(ttl_seconds=60)
    calls: List[int] = []

    def not_found():
        calls.append(1)
        time.sleep(0.2)
        raise PipelineError("missing", "not_found")

    res = _run_concurrently(5, lambda i: cache.get_or_compute("k", not_found))
    assert len(calls) == 1
    assert all(isinstance(r, PipelineError) and r.kind == "not_found" for r in res)
    assert len({id(r) for r in res}) == 5, "each waiter gets its own exception object"

    started = threading.Event()

    def per_caller(i: int):
        def compute():
            if i == 0:
                started.set()
                time.sleep(0.2)
                raise PipelineError("your limit", "session_limit")
            return "value"

        if i:
            started.wait(2)
        return cache.get_or_compute("q", compute)

    res = _run_concurrently(4, per_caller)
    kinds = [getattr(r, "kind", None) for r in res]
    assert kinds.count("session_limit") == 1, "only the session that hit its limit sees it"
    assert sorted(r[1] for r in res if isinstance(r, tuple)) == [False, True, True]


def test_leader_control_flow_exception_is_not_inherited():
    class Stop(BaseException):
        pass

    cache = pipeline.ResultCache(ttl_seconds=60)
    started = threading.Event()

    def per_caller(i: int):
        def compute():
            if i == 0:
                started.set()
                time.sleep(0.2)
                raise Stop()
            return "value"

        if i:
            started.wait(2)
        return cache.get_or_compute("k", compute)

    res = _run_concurrently(3, per_caller)
    assert sum(isinstance(r, Stop) for r in res) == 1
    assert sorted(r for r in res if isinstance(r, tuple)) == [("value", False), ("value", True)]


def test_waiter_timeout_is_busy_not_duplicate_compute():
    cache = pipeline.ResultCache(ttl_seconds=60)
    calls: List[int] = []
    started = threading.Event()

    def slow():
        calls.append(1)
        started.set()
        time.sleep(0.5)
        return "v"

    t = threading.Thread(target=lambda: cache.get_or_compute("k", slow))
    t.start()
    started.wait(2)
    with pytest.raises(PipelineError) as ei:
        cache.get_or_compute("k", slow, wait_timeout=0.05)
    assert ei.value.kind == "busy" and ei.value.hint
    t.join()
    assert len(calls) == 1
    assert cache.get_or_compute("k", slow) == ("v", True)


def test_semaphore_released_when_engine_raises_base_exception(monkeypatch):
    pipeline.set_ai_concurrency(2)

    class Boom(BaseException):
        pass

    class Engine:
        model_name = "m"

        def analyze_issue(self, *a, **k):
            raise Boom()

    monkeypatch.setattr(pipeline, "_make_engine", lambda *a, **k: Engine())
    repo = {"full_name": "a/b"}
    with pytest.raises(Boom):
        pipeline._live_analysis("k", None, repo, {}, [], "", [])
    assert pipeline.get_ai_semaphore()._value == 2


# ---------------------------------------------------------------------------
# app.py
# ---------------------------------------------------------------------------


@pytest.fixture
def app_env(monkeypatch):
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN", "GEMMA_MODEL", "DEBUG"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MAX_ANALYSES_PER_SESSION_PER_HOUR", "3")
    monkeypatch.setattr(
        github_client.GitHubClient, "get_rate_limit_status",
        lambda self: {"limit": 60, "remaining": 59, "reset_time": "12:00:00 UTC", "authenticated": False},
    )
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def _usage_caption(at: AppTest) -> str:
    return next(c.value for c in at.sidebar.caption if "left this hour" in c.value)


def test_usage_counter_includes_this_runs_analysis_and_refunds_outages(app_env, monkeypatch):
    outcome = {"err": None}

    def fake_run(issue_url, **kw):
        if outcome["err"]:
            raise outcome["err"]
        b = pipeline.load_demo_bundle("psf/requests#4200")
        b.mode, b.issue_key = "live", issue_url
        return b

    monkeypatch.setattr(pipeline, "run_analysis", fake_run)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert "3/3" in _usage_caption(at)
    at.text_input(key="issue_input").input("acme/widgets#1")
    at.button[0].click().run()
    assert "2/3" in _usage_caption(at), "counter must reflect the analysis done in this run"

    outcome["err"] = PipelineError("GitHub is down", "network")
    at.text_input(key="issue_input").input("acme/widgets#2")
    at.button[0].click().run()
    assert at.error and "2/3" in _usage_caption(at), "server-side failures are refunded"

    outcome["err"] = PipelineError("no such issue", "not_found")
    at.text_input(key="issue_input").input("acme/widgets#3")
    at.button[0].click().run()
    assert "1/3" in _usage_caption(at), "user errors still count"


def test_sidebar_rate_status_never_blocks(app_env, monkeypatch):
    release = threading.Event()

    def slow_status(self):
        release.wait(5)
        return {"limit": 60, "remaining": 1, "reset_time": "x", "authenticated": False}

    monkeypatch.setattr(github_client.GitHubClient, "get_rate_limit_status", slow_status)
    t0 = time.monotonic()
    at = AppTest.from_file(APP, default_timeout=60).run()
    elapsed = time.monotonic() - t0
    release.set()
    assert not at.exception
    assert elapsed < 4, f"page render waited on GitHub ({elapsed:.1f}s)"
    assert any("quota" in c.value.lower() for c in at.sidebar.caption)


def test_user_key_and_server_key_results_never_cross(app_env, monkeypatch):
    """A result computed with a visitor's own Gemini key is not served to server-key users, and vice versa."""
    monkeypatch.setenv("GEMINI_API_KEY", "server-key-value")
    calls: List[str] = []

    def fake_run(issue_url, *, gemini_api_key=None, **kw):
        calls.append(gemini_api_key)
        b = pipeline.load_demo_bundle("psf/requests#4200")
        b.mode, b.issue_key = "live", issue_url
        b.model_name = "via-user-key" if gemini_api_key == "user-key-value" else "via-server-key"
        return b

    monkeypatch.setattr(pipeline, "run_analysis", fake_run)

    user = AppTest.from_file(APP, default_timeout=60).run()
    user.session_state["user_gemini_key"] = "user-key-value"
    user.text_input(key="issue_input").input("acme/widgets#1")
    user.button[0].click().run()
    assert calls == ["user-key-value"]
    assert user.session_state["bundle"].model_name == "via-user-key"

    server = AppTest.from_file(APP, default_timeout=60).run()
    server.text_input(key="issue_input").input("acme/widgets#1")
    server.button[0].click().run()
    assert calls == ["user-key-value", "server-key-value"], "server-key user must not get the user-key result"
    assert server.session_state["bundle"].model_name == "via-server-key"

    other_user = AppTest.from_file(APP, default_timeout=60).run()
    other_user.session_state["user_gemini_key"] = "another-user-key"
    other_user.text_input(key="issue_input").input("acme/widgets#1")
    other_user.button[0].click().run()
    assert calls[-1] == "another-user-key", "a different user key gets its own computation"
    assert "server-key-value" not in str(server.session_state["bundle"].to_dict())
