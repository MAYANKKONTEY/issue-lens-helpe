"""Build the in-browser (stlite) version of IssueLens into a static folder.

Usage:  python scripts/build_web.py [OUT_DIR]      (default: _site)

The output is a plain static site (index.html + the app's Python modules) that
GitHub Pages or any static host can serve. Python runs in the visitor's browser
via Pyodide, so there is no server and no server-side secret.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Every top-level module the app imports at runtime. Tooling and tests are excluded.
MODULES = [
    "app.py", "pipeline.py", "config.py", "github_client.py", "analyzer.py",
    "ai_engine.py", "sample_data.py", "demo_data.py",
]


def build_id() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:12]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "dev"


def main(out: str = "_site") -> int:
    out_dir = (ROOT / out).resolve()
    missing = [m for m in MODULES if not (ROOT / m).is_file()]
    if missing:
        print(f"error: missing modules {missing}", file=sys.stderr)
        return 1
    # Fail loudly if a new top-level module was added but not listed above.
    extra = sorted(p.name for p in ROOT.glob("*.py") if p.name not in MODULES)
    if extra:
        print(f"error: unlisted top-level modules {extra}; add them to MODULES in {Path(__file__).name}",
              file=sys.stderr)
        return 1

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for m in MODULES:
        shutil.copy2(ROOT / m, out_dir / m)

    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    if "/*FILES*/[]" not in html or "__BUILD_ID__" not in html:
        print("error: web/index.html is missing its build placeholders", file=sys.stderr)
        return 1
    html = html.replace("/*FILES*/[]", json.dumps(MODULES)).replace("__BUILD_ID__", build_id())
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    print(f"built {len(MODULES)} modules into {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
