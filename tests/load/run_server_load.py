"""Real-server load test: N concurrent Chromium sessions against `streamlit run app.py`.

Usage:
    python tests/load/run_server_load.py                     # 40 sessions x 3 rounds
    python tests/load/run_server_load.py --sessions 50 --rounds 3 --ttl 0

Starts the fake GitHub server and the app in offline AI mode (no Gemini key),
then, per round, opens ``--sessions`` browser contexts at once, each on
``/?issue=acme/widgets%23{1,2,3}``, and waits for the issue title to render.
Reports success rate, p50/p95/max latency, server RSS (peak during the round and
after it), and any tracebacks in the server log. ``--ttl 0`` disables the shared
cache so every session triggers a pipeline run (concurrent identical requests are
still single-flighted).

Not collected by pytest (run_*.py). Exit code 1 on failures.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import closing
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]

TITLES = {
    1: "parse_config crashes on empty config file",
    2: "Improve render performance",
    3: "XSS test",
}


def free_port() -> int:
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError(f"timed out waiting for {url}")


def rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def cpu_s(pid: int) -> float:
    """utime + stime of the process, in seconds."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            fields = fh.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        return float("nan")


def threads_of(pid: int) -> int:
    try:
        return len(os.listdir(f"/proc/{pid}/task"))
    except OSError:
        return -1


class RssSampler:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.peak = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_mb(self.pid))
            self._stop.wait(0.2)

    def __enter__(self) -> "RssSampler":
        self._t.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._t.join()


def pct(values: List[float], p: float) -> float:
    s = sorted(values)
    if not s:
        return float("nan")
    return s[min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))]


async def one_session(browser, base: str, n: int, timeout_s: float) -> Tuple[bool, float, str]:
    ctx = await browser.new_context(viewport={"width": 1280, "height": 800})
    page = await ctx.new_page()
    errors: List[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    t0 = time.monotonic()
    try:
        await page.goto(f"{base}/?issue=acme/widgets%23{n}", wait_until="domcontentloaded",
                        timeout=timeout_s * 1000)
        await page.get_by_text(TITLES[n], exact=False).first.wait_for(timeout=timeout_s * 1000)
        dt = time.monotonic() - t0
        crashed = await page.locator("[data-testid='stException']").count()
        ok = not crashed and not errors
        return ok, dt, "" if ok else f"exception={crashed} js={errors[:1]}"
    except Exception as exc:  # noqa: BLE001
        return False, time.monotonic() - t0, f"{type(exc).__name__}: {str(exc)[:120]}"
    finally:
        await ctx.close()


async def run_round(base: str, sessions: int, timeout_s: float) -> List[Tuple[bool, float, str]]:
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        try:
            tasks = [one_session(browser, base, (i % 3) + 1, timeout_s) for i in range(sessions)]
            return await asyncio.gather(*tasks)
        finally:
            await browser.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=40)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ttl", type=int, default=3600, help="CACHE_TTL_SECONDS for the app (0 = no shared cache)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--log", default=os.environ.get("LOAD_LOG", "/tmp/issuelens_server_load.log"))
    args = ap.parse_args()

    gh_port, app_port = free_port(), free_port()
    env = dict(os.environ)
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN"):
        env.pop(k, None)
    env.update({
        "GITHUB_API_BASE": f"http://127.0.0.1:{gh_port}",
        "GITHUB_RAW_BASE": f"http://127.0.0.1:{gh_port}/raw",
        "CACHE_TTL_SECONDS": str(args.ttl),
        "PYTHONUNBUFFERED": "1",
    })
    log_path = Path(args.log)
    procs: List[subprocess.Popen] = []
    failures: List[str] = []
    try:
        procs.append(subprocess.Popen([sys.executable, str(ROOT / "tests/e2e/fake_github.py"), str(gh_port)],
                                      env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT))
        log = open(log_path, "w")
        app = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
             "--server.port", str(app_port), "--browser.gatherUsageStats", "false"],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        procs.append(app)
        wait_http(f"http://127.0.0.1:{gh_port}/rate_limit")
        wait_http(f"http://127.0.0.1:{app_port}/_stcore/health")
        base = f"http://127.0.0.1:{app_port}"
        print(f"app pid={app.pid} idle RSS={rss_mb(app.pid):.0f}MB threads={threads_of(app.pid)} "
              f"sessions={args.sessions} rounds={args.rounds} cache_ttl={args.ttl}", flush=True)

        after: List[float] = []
        all_lat: List[float] = []
        for rnd in range(1, args.rounds + 1):
            cpu0 = cpu_s(app.pid)
            with RssSampler(app.pid) as sampler:
                t0 = time.monotonic()
                res = asyncio.run(run_round(base, args.sessions, args.timeout))
                wall = time.monotonic() - t0
            cpu = cpu_s(app.pid) - cpu0
            time.sleep(3)
            after.append(rss_mb(app.pid))
            ok = [r for r in res if r[0]]
            lat = [r[1] for r in ok]
            all_lat.extend(lat)
            errs: Dict[str, int] = {}
            for r in res:
                if not r[0]:
                    errs[r[2]] = errs.get(r[2], 0) + 1
            print(f"round {rnd}: success={len(ok)}/{len(res)} wall={wall:.1f}s "
                  f"p50={pct(lat, 50):.2f}s p95={pct(lat, 95):.2f}s max={max(lat or [0]):.2f}s "
                  f"mean={statistics.mean(lat or [0]):.2f}s | RSS peak={sampler.peak:.0f}MB "
                  f"after={after[-1]:.0f}MB threads={threads_of(app.pid)} | server CPU={cpu:.1f}s "
                  f"({cpu / max(1, len(res)) * 1000:.0f}ms/session)", flush=True)
            for msg, cnt in errs.items():
                print(f"   {cnt} x {msg}")
            if len(ok) != len(res):
                failures.append(f"round {rnd}: {len(res) - len(ok)} failed sessions")

        if len(after) >= 2:
            growth = after[-1] - after[0]
            print(f"RSS growth from round 1 to {len(after)}: {growth:+.0f}MB")
            if growth > 60:
                failures.append(f"RSS grew {growth:.0f}MB across rounds")
        logtxt = log_path.read_text(errors="replace")
        n_tb = logtxt.count("Traceback (most recent call last)")
        n_exc = sum(1 for line in logtxt.splitlines() if "Exception" in line or "ERROR" in line)
        print(f"server log: {n_tb} tracebacks, {n_exc} exception/error lines ({log_path})")
        if n_tb:
            failures.append(f"{n_tb} tracebacks in server log")
        print(f"\n{len(failures)} failure(s)")
        for f in failures:
            print("  - " + f)
        return 1 if failures else 0
    finally:
        for pr in procs:
            pr.terminate()
        for pr in procs:
            try:
                pr.wait(timeout=10)
            except Exception:
                pr.kill()


if __name__ == "__main__":
    sys.exit(main())
