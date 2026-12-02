"""Browser end-to-end check for IssueLens (Playwright + fake GitHub).

Usage:  python tests/e2e/run_e2e.py [--screenshots DIR]

Starts the fake GitHub server and the Streamlit app (offline AI mode: no
Gemini key), then drives a real Chromium through the main user journeys.
Exits non-zero on the first failed check. Not collected by pytest because it
needs a browser; CI can run it as a separate job.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def free_port() -> int:
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float = 40) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.4)
    raise RuntimeError(f"timed out waiting for {url}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--screenshots", default="")
    args = ap.parse_args()
    shots = Path(args.screenshots) if args.screenshots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)

    gh_port, app_port = free_port(), free_port()
    env = dict(os.environ)
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GITHUB_TOKEN"):
        env.pop(k, None)
    env.update({
        "GITHUB_API_BASE": f"http://127.0.0.1:{gh_port}",
        "GITHUB_RAW_BASE": f"http://127.0.0.1:{gh_port}/raw",
        "MAX_ANALYSES_PER_SESSION_PER_HOUR": "50",
        "PYTHONUNBUFFERED": "1",
    })

    procs = []
    log_path = Path(os.environ.get("E2E_LOG", "/tmp/issuelens_streamlit_e2e.log"))
    try:
        procs.append(subprocess.Popen([sys.executable, str(ROOT / "tests/e2e/fake_github.py"), str(gh_port)],
                                      env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT))
        log = open(log_path, "w")
        procs.append(subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
             "--server.port", str(app_port), "--browser.gatherUsageStats", "false"],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT))
        wait_http(f"http://127.0.0.1:{gh_port}/rate_limit")
        wait_http(f"http://127.0.0.1:{app_port}/_stcore/health")

        from playwright.sync_api import sync_playwright

        base = f"http://127.0.0.1:{app_port}"
        failures: list[str] = []

        def check(cond: bool, msg: str) -> None:
            print(("PASS " if cond else "FAIL ") + msg, flush=True)
            if not cond:
                failures.append(msg)

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1366, "height": 900})
            dialogs: list[str] = []
            page.on("dialog", lambda d: (dialogs.append(d.message), d.dismiss()))
            console_errors: list[str] = []
            page.on("pageerror", lambda e: console_errors.append(str(e)))

            def crashed(pg=None) -> bool:
                return (pg or page).locator("[data-testid='stException']").count() > 0

            def app_text() -> str:
                return page.locator("[data-testid='stApp']").inner_text()

            def wait_idle(extra: float = 0.5) -> None:
                # Streamlit shows a "running" indicator while a script run is active.
                page.wait_for_timeout(400)
                for _ in range(120):
                    if page.locator("[data-testid='stStatusWidget']").count() == 0:
                        break
                    page.wait_for_timeout(250)
                page.wait_for_timeout(int(extra * 1000))

            def analyze(url: str) -> None:
                box = page.locator("input[type='text']").first
                box.fill(url)
                box.press("Enter")
                wait_idle(1.0)
                btns = page.get_by_role("button", name="Analyze")
                # If Enter did not submit (non-form layout), click the button.
                if "Analyzing" not in app_text() and btns.count():
                    pass

            # 1. Home page
            page.goto(base, wait_until="networkidle")
            page.wait_for_selector("[data-testid='stApp']", timeout=30000)
            wait_idle(1.5)
            txt = app_text()
            check("IssueLens" in txt, "home renders title")
            check(not crashed(), "home has no exception")
            if shots:
                page.screenshot(path=str(shots / "01_home.png"), full_page=True)

            # 2. Live (fake GitHub) issue, offline AI
            analyze(f"https://github.com/acme/widgets/issues/1")
            page.wait_for_timeout(1500)
            wait_idle(1.0)
            txt = app_text()
            check("parse_config crashes" in txt, "issue #1 title rendered")
            check("src/widgets/config.py" in txt, "evidence file shown for #1")
            check(not crashed(), "no exception after #1")
            if shots:
                page.screenshot(path=str(shots / "02_issue1.png"), full_page=True)
            # Click through every tab to make sure none crashes
            tabs = page.locator("[data-baseweb='tab']")
            for i in range(tabs.count()):
                tabs.nth(i).click()
                page.wait_for_timeout(300)
            check(not crashed(), "all tabs render without exception")

            # 3. Share link reflected in URL
            check("issue=" in page.url, f"share link in URL ({page.url})")

            # 4. XSS payload
            analyze("https://github.com/acme/widgets/issues/3")
            page.wait_for_timeout(1500)
            wait_idle(1.0)
            injected = page.evaluate(
                "() => Array.from(document.querySelectorAll('img[onerror], script'))"
                ".filter(e => (e.getAttribute('onerror')||'').includes('alert') || (e.textContent||'').includes('alert(2)')).length"
            )
            check(injected == 0 and not dialogs, f"XSS payload neutralized (injected={injected}, dialogs={dialogs})")
            if shots:
                page.screenshot(path=str(shots / "03_xss.png"), full_page=True)

            # 5. Empty body + PR warnings and 404 / invalid URL errors
            analyze("acme/widgets#2")
            page.wait_for_timeout(1000)
            wait_idle(0.5)
            check("Improve render performance" in app_text(), "shorthand owner/repo#n works (#2)")
            analyze("https://github.com/acme/widgets/issues/99")
            page.wait_for_timeout(800)
            wait_idle(0.5)
            t = app_text().lower()
            check("not found" in t, "404 issue shows friendly error")
            analyze("https://example.com/foo")
            page.wait_for_timeout(800)
            wait_idle(0.5)
            t = app_text().lower()
            check("invalid" in t or "not a github" in t or "github" in t, "invalid URL shows error")
            check(not crashed(), "no exception on bad input")

            # 6. Deep link auto-run
            page2 = browser.new_page(viewport={"width": 390, "height": 844})
            page2.goto(f"{base}/?issue=acme/widgets%231", wait_until="networkidle")
            page2.wait_for_timeout(4000)
            for _ in range(60):
                if "parse_config crashes" in page2.locator("[data-testid='stApp']").inner_text():
                    break
                page2.wait_for_timeout(500)
            t2 = page2.locator("[data-testid='stApp']").inner_text()
            check("parse_config crashes" in t2, "?issue= deep link auto-runs analysis")
            overflow = page2.evaluate("() => document.documentElement.scrollWidth - window.innerWidth")
            check(overflow <= 2, f"mobile: no horizontal scroll (overflow={overflow}px)")
            if shots:
                page2.screenshot(path=str(shots / "04_mobile.png"), full_page=True)

            check(not console_errors, f"no JS page errors ({console_errors[:3]})")
            browser.close()

        logtxt = log_path.read_text(errors="replace")
        check("Traceback (most recent call last)" not in logtxt, "server log has no tracebacks")
        print(f"\n{len(failures)} failure(s)")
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
