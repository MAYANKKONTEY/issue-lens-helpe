"""Pipeline-level load test for IssueLens (pure Python, threads, no browser).

Usage:
    python tests/load/run_pipeline_load.py              # all scenarios
    python tests/load/run_pipeline_load.py steady busy  # selected scenarios
    LOAD_REQUESTS=400 LOAD_AI_MIN=2 LOAD_AI_MAX=5 python tests/load/run_pipeline_load.py steady

What it does
- Starts the fake GitHub server (tests/e2e/fake_github.py) in-process, with
  extra issues so ~20 distinct issues exist, plus a small per-request latency.
- Replaces the Gemini client with a fake whose ``generate_content`` sleeps
  2-5 s (configurable) and returns valid JSON - or raises / hangs / returns
  garbage for selected issues.
- Fires N concurrent ``ResultCache.get_or_compute(run_analysis)`` calls the
  same way ``app.py`` does, then checks single-flight, semaphore release,
  friendly busy errors, cache TTL/LRU, fallback results not cached, thread /
  socket leaks and memory (tracemalloc), and prints p50/p95 latency.

Exit code is non-zero if any check fails. Not collected by pytest (run_*.py).
"""

from __future__ import annotations

import collections
import copy
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import tracemalloc
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "e2e"))

for _k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN", "GEMMA_FALLBACK_MODELS"):
    os.environ.pop(_k, None)
os.environ.setdefault("GEMMA_MAX_RETRIES", "1")

import fake_github  # noqa: E402

N_ISSUES = int(os.environ.get("LOAD_ISSUES", "20"))
N_REQUESTS = int(os.environ.get("LOAD_REQUESTS", "200"))
AI_MIN = float(os.environ.get("LOAD_AI_MIN", "2"))
AI_MAX = float(os.environ.get("LOAD_AI_MAX", "5"))
GH_LATENCY = float(os.environ.get("LOAD_GH_LATENCY", "0.03"))
AI_SLOTS = int(os.environ.get("LOAD_AI_SLOTS", "4"))

# ---------------------------------------------------------------------------
# Fake GitHub (in-process) with N_ISSUES issues: #1-#4 from the fixture, the rest generated
# ---------------------------------------------------------------------------

for _n in range(5, N_ISSUES + 1):
    fake_github.ISSUES[_n] = {
        "title": f"parse_config fails for case {_n}",
        "body": f"Case {_n}: `parse_config` in src/widgets/config.py raises on input variant {_n}.",
        "labels": ["bug"],
    }

GH_REQUESTS = collections.Counter()


class SlowHandler(fake_github.Handler):
    def do_GET(self):  # noqa: N802
        GH_REQUESTS["total"] += 1
        if GH_LATENCY:
            time.sleep(GH_LATENCY)
        return super().do_GET()


def start_fake_github() -> str:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    os.environ["GITHUB_API_BASE"] = base
    os.environ["GITHUB_RAW_BASE"] = base + "/raw"
    return base


GH_BASE = start_fake_github()

import ai_engine  # noqa: E402
import pipeline  # noqa: E402
from pipeline import PipelineError  # noqa: E402
from sample_data import SAMPLE_ISSUES  # noqa: E402

# ---------------------------------------------------------------------------
# Fake Gemini client
# ---------------------------------------------------------------------------

_ANALYSIS = copy.deepcopy(next(iter(SAMPLE_ISSUES.values()))["analysis"])
_ANALYSIS["relevant_files"] = [
    {"file_path": "src/widgets/config.py", "why_relevant": "parse_config lives here", "confidence_type": "verified"}
]
GOOD_JSON = json.dumps(_ANALYSIS)

# behaviour per issue number: ok | transient | quota | hang | crash | garbage
BEHAVIOUR: Dict[int, str] = {}
AI_STATS = collections.Counter()
_ai_lock = threading.Lock()
_inflight = [0, 0]  # current, peak
_tl = threading.local()  # issue number being analyzed on this thread (the AI call runs on it)


class _Resp:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeModels:
    def generate_content(self, model: str, contents: str, config: Any = None) -> _Resp:
        n = getattr(_tl, "issue", None)
        if n is None:
            m = re.search(r"case (\d+)", contents)
            n = int(m.group(1)) if m else 0
        beh = BEHAVIOUR.get(n, "ok")
        with _ai_lock:
            AI_STATS["calls"] += 1
            AI_STATS[f"calls_{beh}"] += 1
            _inflight[0] += 1
            _inflight[1] = max(_inflight[1], _inflight[0])
        try:
            if beh == "hang":
                time.sleep(AI_MAX + 1)
                raise TimeoutError("deadline exceeded: request timed out")
            time.sleep(random.uniform(AI_MIN, AI_MAX))
            if beh == "transient":
                raise RuntimeError("503 UNAVAILABLE: the model is overloaded")
            if beh == "quota":
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
            if beh == "crash":
                raise KeyError("unexpected SDK bug")
            if beh == "garbage":
                return _Resp("this is not json at all")
            return _Resp(GOOD_JSON)
        finally:
            with _ai_lock:
                _inflight[0] -= 1


class FakeGenai:
    def __init__(self) -> None:
        self.models = FakeModels()


_FAKE_CLIENT = FakeGenai()
ai_engine.get_genai_client = lambda api_key, timeout_seconds=60: _FAKE_CLIENT  # type: ignore[assignment]

# Count real pipeline computations per issue key
COMPUTES = collections.Counter()
_orig_run = pipeline.run_analysis


def counted_run(issue: str, **kw: Any) -> pipeline.AnalysisBundle:
    COMPUTES[pipeline.normalize_issue_input(issue)] += 1
    return _orig_run(issue, **kw)


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

FAILURES: List[str] = []


def check(cond: bool, msg: str) -> None:
    print(("  PASS " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        FAILURES.append(msg)


def pct(values: List[float], p: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return s[k]


def open_fds() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return -1


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def sem_free() -> int:
    sem = pipeline.get_ai_semaphore()
    return sem._value  # noqa: SLF001 - test introspection


def fire(
    cache: pipeline.ResultCache,
    n_requests: int,
    issues: List[int],
    *,
    gemini_key: Optional[str] = "fake-key",
    ai_fallback_offline: bool = True,
    session_limit: int = 10_000,
    unique_keys: bool = False,
) -> Tuple[List[Tuple[float, str, Any, bool]], float]:
    """Run n_requests concurrent app-style analyses; return [(latency, outcome, value, hit)]."""
    results: List[Tuple[float, str, Any, bool]] = []
    lock = threading.Lock()
    barrier = threading.Barrier(n_requests)
    key_part = "server" if gemini_key else "offline"

    def worker(i: int) -> None:
        n = issues[i % len(issues)]
        issue = f"acme/widgets#{n}"
        timestamps: List[float] = []

        def compute() -> pipeline.AnalysisBundle:  # same shape as app.run_analysis
            allowed, wait = pipeline.check_quota(timestamps, session_limit)
            if not allowed:
                raise PipelineError("limit", "session_limit", retry_after_s=wait)
            timestamps.append(time.time())
            _tl.issue = n
            return counted_run(issue, gemini_api_key=gemini_key, github_token=None,
                               use_demo_fallback=True, ai_fallback_offline=ai_fallback_offline)

        barrier.wait()
        t0 = time.monotonic()
        try:
            val, hit = cache.get_or_compute(
                f"{pipeline.normalize_issue_input(issue)}|default|{key_part}" + (f"|{i}" if unique_keys else ""),
                compute,
                is_cacheable=lambda b: bool(getattr(b, "cacheable", True)),
            )
            out = ("ok", val, hit)
        except PipelineError as exc:
            out = (f"err:{exc.kind}", exc, False)
        except Exception as exc:  # noqa: BLE001 - we want to see anything unexpected
            out = (f"crash:{type(exc).__name__}", exc, False)
        with lock:
            results.append((time.monotonic() - t0, out[0], out[1], out[2]))

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n_requests)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=600)
    wall = time.monotonic() - t0
    check(not any(t.is_alive() for t in threads), "no deadlock: every request thread finished")
    return results, wall


def summarize(results: List[Tuple[float, str, Any, bool]], wall: float) -> None:
    lat = [r[0] for r in results]
    outcomes = collections.Counter(r[1] for r in results)
    modes = collections.Counter(getattr(r[2], "mode", "-") for r in results if r[1] == "ok")
    hits = sum(1 for r in results if r[3])
    print(f"  requests={len(results)} wall={wall:.1f}s throughput={len(results) / wall:.1f} req/s "
          f"p50={pct(lat, 50):.2f}s p95={pct(lat, 95):.2f}s max={max(lat):.2f}s")
    print(f"  outcomes={dict(outcomes)} modes={dict(modes)} served_without_compute={hits}")


def reset() -> None:
    COMPUTES.clear()
    AI_STATS.clear()
    _inflight[:] = [0, 0]
    BEHAVIOUR.clear()


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def scenario_steady() -> None:
    print(f"\n== steady: {N_REQUESTS} concurrent requests over {N_ISSUES} issues, AI {AI_MIN}-{AI_MAX}s, "
          f"{AI_SLOTS} AI slots")
    reset()
    pipeline.set_ai_concurrency(AI_SLOTS)
    cache = pipeline.ResultCache(ttl_seconds=3600, max_entries=500)
    threads0, fds0 = threading.active_count(), open_fds()
    tracemalloc.start()
    snap0 = tracemalloc.take_snapshot()
    results, wall = fire(cache, N_REQUESTS, list(range(1, N_ISSUES + 1)))
    cur, peak = tracemalloc.get_traced_memory()
    snap1 = tracemalloc.take_snapshot()
    tracemalloc.stop()
    summarize(results, wall)
    print(f"  AI calls={AI_STATS['calls']} peak concurrent AI={_inflight[1]} "
          f"GitHub requests so far={GH_REQUESTS['total']} tracemalloc current={cur / 1e6:.1f}MB peak={peak / 1e6:.1f}MB "
          f"RSS={rss_mb():.0f}MB")
    growth = sum(s.size_diff for s in snap1.compare_to(snap0, "filename")) / 1e6
    print(f"  retained heap growth={growth:.1f}MB for {len(cache)} cached bundles")
    check(all(r[1] == "ok" for r in results), "every request succeeded")
    check(all(getattr(r[2], "mode", "") == "live" for r in results), "every result is live (no degraded fallback)")
    check(max(COMPUTES.values()) == 1 and len(COMPUTES) == N_ISSUES,
          f"single-flight: each distinct issue computed once ({dict(collections.Counter(COMPUTES.values()))})")
    check(AI_STATS["calls"] == N_ISSUES, f"one AI call per distinct issue ({AI_STATS['calls']})")
    check(_inflight[1] <= AI_SLOTS, f"AI concurrency never exceeded the cap ({_inflight[1]} <= {AI_SLOTS})")
    check(sem_free() == AI_SLOTS, f"semaphore fully released ({sem_free()}/{AI_SLOTS})")
    check(len(cache) == N_ISSUES, f"cache holds one bundle per issue ({len(cache)})")
    time.sleep(0.5)
    check(threading.active_count() <= threads0 + 2, f"no leaked threads ({threads0} -> {threading.active_count()})")
    check(open_fds() <= fds0 + 5, f"no leaked sockets/fds ({fds0} -> {open_fds()})")
    check(growth < 50, f"retained memory bounded ({growth:.1f}MB)")

    # second wave: everything should now be a cache hit, fast
    reset()
    results, wall = fire(cache, N_REQUESTS, list(range(1, N_ISSUES + 1)))
    summarize(results, wall)
    check(not COMPUTES and all(r[3] for r in results), "second wave fully served from cache")
    check(pct([r[0] for r in results], 95) < 0.5, "cache hits are fast (p95 < 0.5s)")


def scenario_failures() -> None:
    print("\n== failures: AI raises / hangs / returns garbage for half the issues")
    reset()
    pipeline.set_ai_concurrency(AI_SLOTS)
    behaviours = ["transient", "quota", "hang", "crash", "garbage"]
    issues = list(range(1, 11))
    for i, n in enumerate(issues[:5]):
        BEHAVIOUR[n] = behaviours[i]
    cache = pipeline.ResultCache(ttl_seconds=3600)
    results, wall = fire(cache, 100, issues)
    summarize(results, wall)
    print(f"  AI calls by behaviour={ {k: v for k, v in AI_STATS.items() if k.startswith('calls_')} }")
    check(all(r[1] == "ok" for r in results), "AI failures degrade to an offline guide (no error pages)")
    bad_keys = [f"acme/widgets#{n}|default|server" for n in issues[:5]]
    good_keys = [f"acme/widgets#{n}|default|server" for n in issues[5:]]
    check(all(cache.get(k) is None for k in bad_keys), "degraded (fallback) results are NOT cached")
    check(all(cache.get(k) is not None for k in good_keys), "healthy results are cached")
    for r in results:
        if r[1] == "ok" and r[2].issue_key in {k.split("|")[0] for k in bad_keys}:
            if r[2].mode != "offline" or r[2].cacheable:
                check(False, f"fallback for {r[2].issue_key} is offline+non-cacheable")
                break
    check(sem_free() == AI_SLOTS, f"semaphore released after raise/hang/timeout ({sem_free()}/{AI_SLOTS})")
    check(max(COMPUTES.values()) == 1,
          f"concurrent waiters share an in-flight degraded result instead of recomputing "
          f"(max computes per issue={max(COMPUTES.values())})")


def scenario_busy() -> None:
    print("\n== busy: 1 AI slot, 1.5 s queue timeout, 12 distinct issues at once")
    reset()
    pipeline.set_ai_concurrency(1)
    old = pipeline.AI_QUEUE_TIMEOUT_S
    pipeline.AI_QUEUE_TIMEOUT_S = 1.5
    try:
        cache = pipeline.ResultCache(ttl_seconds=3600)
        results, wall = fire(cache, 12, list(range(1, 13)), ai_fallback_offline=False)
        summarize(results, wall)
        busy = [r for r in results if r[1] == "err:busy"]
        check(len(busy) >= 8, f"most requests get a 'busy' error when the queue times out ({len(busy)})")
        msg_ok = all(
            isinstance(r[2], PipelineError) and "busy" in r[2].user_message.lower() and r[2].hint
            and "Traceback" not in r[2].user_message for r in busy
        )
        check(msg_ok, f"busy errors are friendly: {busy[0][2].user_message!r} / {busy[0][2].hint!r}" if busy else "n/a")
        check(sem_free() == 1, "semaphore released after busy errors")

        reset()
        cache = pipeline.ResultCache(ttl_seconds=3600)
        results, wall = fire(cache, 12, list(range(1, 13)), ai_fallback_offline=True)
        summarize(results, wall)
        offline = [r for r in results if r[1] == "ok" and r[2].mode == "offline"]
        check(len(offline) >= 8 and all(not r[2].cacheable for r in offline),
              "with fallback: busy -> offline guide, marked non-cacheable")
        check(len(cache) == len(results) - len(offline), "only live results were cached")
    finally:
        pipeline.AI_QUEUE_TIMEOUT_S = old
        pipeline.set_ai_concurrency(AI_SLOTS)


def scenario_cache() -> None:
    print("\n== cache: LRU eviction, TTL expiry, bounded bookkeeping (offline mode, no AI)")
    reset()
    cache = pipeline.ResultCache(ttl_seconds=2, max_entries=5)
    results, wall = fire(cache, 60, list(range(1, N_ISSUES + 1)), gemini_key=None)
    summarize(results, wall)
    check(all(r[1] == "ok" and r[2].mode == "offline" for r in results), "offline mode works under load")
    check(len(cache) <= 5, f"LRU bound respected ({len(cache)} <= 5)")
    inflight = getattr(cache, "_inflight", getattr(cache, "_key_locks", {}))
    check(len(inflight) == 0, f"single-flight bookkeeping is released after each computation ({len(inflight)})")
    time.sleep(2.2)
    check(all(cache.get(f"acme/widgets#{n}|default|offline") is None for n in range(1, N_ISSUES + 1)),
          "entries expire after TTL")
    c0 = pipeline.ResultCache(ttl_seconds=0)
    c0.get_or_compute("k", lambda: "v")
    check(len(c0) == 0, "ttl=0 disables caching")


class FakeStop(BaseException):
    """Stands in for Streamlit's StopException/RerunException (BaseException subclasses)."""


def _leader_case(kind: str) -> None:
    cache = pipeline.ResultCache(ttl_seconds=3600)
    first = threading.Event()
    outcomes: List[str] = []
    lock = threading.Lock()

    def compute(i: int) -> Any:
        if i == 0:
            first.set()
            time.sleep(0.5)  # let the others queue up behind this leader
            if kind == "stop":
                raise FakeStop()
            raise PipelineError("limit", "session_limit")
        return counted_run("acme/widgets#1", gemini_api_key=None, github_token=None)

    def worker(i: int) -> None:
        if i:
            first.wait()
        try:
            _, hit = cache.get_or_compute("k", lambda: compute(i))
            res = "hit" if hit else "fresh"
        except PipelineError as exc:
            res = exc.kind
        except FakeStop:
            res = "stopped"
        with lock:
            outcomes.append(res)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    c = collections.Counter(outcomes)
    print(f"  {kind}: outcomes={dict(c)}")
    leader_out = "stopped" if kind == "stop" else "session_limit"
    check(c[leader_out] == 1 and c["fresh"] == 1 and c["hit"] == 4,
          f"{kind}: only the leader fails; one waiter recomputes, the rest share it")


def scenario_leader() -> None:
    print("\n== leader: the computing session hits its own limit / is stopped; waiters must not inherit that")
    reset()
    for kind in ("session_limit", "stop"):
        _leader_case(kind)


def scenario_quota() -> None:
    print("\n== quota: per-session limit counts only fresh computations")
    reset()
    cache = pipeline.ResultCache(ttl_seconds=3600)
    ts: List[float] = []
    limit = 2
    outcomes = []
    for n in (1, 1, 2, 2, 1, 3):  # 1 and 2 are fresh, the repeats are hits, 3 exceeds the limit
        def compute(n=n):
            allowed, wait = pipeline.check_quota(ts, limit)
            if not allowed:
                raise PipelineError("limit", "session_limit", retry_after_s=wait)
            ts.append(time.time())
            return counted_run(f"acme/widgets#{n}", gemini_api_key=None, github_token=None)
        try:
            _, hit = cache.get_or_compute(f"acme/widgets#{n}|default|offline", compute)
            outcomes.append("hit" if hit else "fresh")
        except PipelineError as exc:
            outcomes.append(exc.kind)
    print(f"  outcomes={outcomes} timestamps={len(ts)}")
    check(outcomes == ["fresh", "hit", "fresh", "hit", "hit", "session_limit"], "hits are free, 3rd fresh is refused")


def scenario_throughput() -> None:
    print("\n== throughput: offline pipeline, cache disabled (CPU + fake GitHub cost per analysis)")
    reset()
    cache = pipeline.ResultCache(ttl_seconds=0)
    gh0 = GH_REQUESTS["total"]
    cpu0 = time.process_time()
    results, wall = fire(cache, 100, list(range(1, N_ISSUES + 1)), gemini_key=None, unique_keys=True)
    cpu = time.process_time() - cpu0
    summarize(results, wall)
    print(f"  GitHub requests per analysis={(GH_REQUESTS['total'] - gh0) / len(results):.1f} "
          f"CPU per analysis={cpu / len(results) * 1000:.0f}ms (incl. in-process fake GitHub)")
    check(all(r[1] == "ok" for r in results), "100 uncached offline analyses succeed")


def scenario_memory_rounds() -> None:
    print("\n== memory: 4 rounds of 100 uncached analyses, RSS/heap growth")
    reset()
    tracemalloc.start()
    sizes = []
    for rnd in range(4):
        cache = pipeline.ResultCache(ttl_seconds=0)
        fire(cache, 100, list(range(1, N_ISSUES + 1)), gemini_key=None, unique_keys=True)
        cur, _ = tracemalloc.get_traced_memory()
        sizes.append(cur / 1e6)
        print(f"  round {rnd + 1}: heap={cur / 1e6:.1f}MB RSS={rss_mb():.0f}MB threads={threading.active_count()} fds={open_fds()}")
    tracemalloc.stop()
    check(sizes[-1] - sizes[1] < 5, f"no heap growth across rounds ({sizes[1]:.1f} -> {sizes[-1]:.1f}MB)")


SCENARIOS: Dict[str, Callable[[], None]] = {
    "steady": scenario_steady,
    "failures": scenario_failures,
    "busy": scenario_busy,
    "cache": scenario_cache,
    "leader": scenario_leader,
    "quota": scenario_quota,
    "throughput": scenario_throughput,
    "memory": scenario_memory_rounds,
}


def main(argv: List[str]) -> int:
    names = argv or list(SCENARIOS)
    print(f"fake GitHub at {GH_BASE}; RSS at start {rss_mb():.0f}MB")
    for name in names:
        SCENARIOS[name]()
    print(f"\n{len(FAILURES)} failure(s)")
    for f in FAILURES:
        print("  - " + f)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
