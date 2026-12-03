"""Browser end-to-end check for the in-browser (stlite / GitHub Pages) build.

Usage:  python tests/e2e/run_web_e2e.py [--live-github] [--screenshots DIR]

Builds the static site, serves it locally, and drives Chromium:
  1. the app boots inside the browser (Pyodide) with no Python exception;
  2. a demo sample renders all result tabs (no network needed beyond the CDN);
  3. with --live-github, a real public issue is analyzed straight from the
     browser against api.github.com (uses the anonymous 60 req/h quota).

Set E2E_RELAY_PYPI=1 in sandboxes where the browser cannot reach PyPI directly:
PyPI downloads are then fetched by Python and handed to the browser.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOT_TIMEOUT_S = 240


def free_port() -> int:
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-github", action="store_true")
    ap.add_argument("--screenshots", default="")
    args = ap.parse_args()
    shots = Path(args.screenshots) if args.screenshots else None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)

    site = Path(tempfile.mkdtemp(prefix="issuelens_site_"))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_web.py"), str(site)], check=True)
    port = free_port()
    server = subprocess.Popen([sys.executable, "-m", "http.server", str(port), "-d", str(site), "-b", "127.0.0.1"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        print(("PASS " if cond else "FAIL ") + msg, flush=True)
        if not cond:
            failures.append(msg)

    try:
        time.sleep(0.8)
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            if os.environ.get("E2E_RELAY_PYPI") == "1":
                import requests

                def relay(route):
                    r = requests.get(route.request.url, timeout=120)
                    route.fulfill(status=r.status_code, body=r.content, headers={
                        "content-type": r.headers.get("content-type", "application/octet-stream"),
                        "access-control-allow-origin": "*"})

                page.route("https://pypi.org/**", relay)
                page.route("https://files.pythonhosted.org/**", relay)

            def text() -> str:
                try:
                    return page.locator("#root").inner_text(timeout=2000)
                except Exception:
                    return ""

            def crashed() -> bool:
                return page.locator("[data-testid='stException']").count() > 0 or "Error during booting" in text()

            def wait_for(pred, timeout_s: float) -> bool:
                deadline = time.time() + timeout_s
                while time.time() < deadline:
                    if pred() or crashed():
                        return pred()
                    page.wait_for_timeout(500)
                return False

            t0 = time.time()
            page.goto(f"http://127.0.0.1:{port}/")
            booted = wait_for(lambda: "How to use IssueLens" in text(), BOOT_TIMEOUT_S)
            check(booted and not crashed(), f"app boots in the browser ({time.time() - t0:.0f}s)")
            if not booted:
                print(text()[-2000:])
            check(page.locator("#boot").count() == 0, "loading splash is removed after boot")
            if shots:
                page.screenshot(path=str(shots / "web_01_home.png"), full_page=True)

            if booted:
                page.get_by_role("button", name="pallets/flask#5000").click()
                ok = wait_for(lambda: "Files & Evidence" in text(), 60)
                check(ok and not crashed(), "demo sample renders results")
                tabs = page.locator("[data-baseweb='tab']")
                for i in range(tabs.count()):
                    tabs.nth(i).click()
                    page.wait_for_timeout(300)
                check(not crashed(), "every tab renders without exception")
                if shots:
                    page.screenshot(path=str(shots / "web_02_demo.png"), full_page=True)

                if args.live_github:
                    box = page.locator("input[type='text']").first
                    box.fill("https://github.com/pallets/click/issues/2000")
                    box.press("Enter")
                    ok = wait_for(lambda: "Inconsistent display of default values" in text()
                                  and "Analysis ready" in text(), 90)
                    check(ok and not crashed(), "live GitHub issue analyzed from the browser")
                    if shots:
                        page.screenshot(path=str(shots / "web_03_live.png"), full_page=True)

            check(not errors, f"no JS page errors {errors[:3]}")
            browser.close()
    finally:
        server.terminate()

    print(f"\n{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
