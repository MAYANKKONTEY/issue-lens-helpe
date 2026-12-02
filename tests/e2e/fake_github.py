"""Minimal fake GitHub REST + raw-content server for end-to-end tests.

Run:  python tests/e2e/fake_github.py 8765
Then start the app with:
  GITHUB_API_BASE=http://127.0.0.1:8765 GITHUB_RAW_BASE=http://127.0.0.1:8765/raw

Serves one repository, ``acme/widgets``, with these issues:
  #1  normal issue mentioning ``parse_config`` and ``src/widgets/config.py``
  #2  issue with an empty body
  #3  issue whose title/body contain an HTML/JS injection payload
  #4  actually a pull request
  #99 -> 404
Any other repository -> 404.
"""

from __future__ import annotations

import base64
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

OWNER, REPO, BRANCH = "acme", "widgets", "main"

FILES = {
    "README.md": "# Widgets\n\nA tiny widget library.\n",
    "src/widgets/__init__.py": "from .config import parse_config\n",
    "src/widgets/config.py": (
        '"""Configuration loading."""\n'
        "import json\n\n\n"
        "DEFAULTS = {\"timeout\": 30}\n\n\n"
        "def parse_config(path):\n"
        "    \"\"\"Parse a JSON config file and merge defaults.\"\"\"\n"
        "    with open(path) as fh:\n"
        "        data = json.load(fh)\n"
        "    merged = dict(DEFAULTS)\n"
        "    merged.update(data)\n"
        "    return merged\n"
    ),
    "src/widgets/render.py": "def render(widget):\n    return f'<div>{widget}</div>'\n",
    "tests/test_config.py": (
        "from widgets.config import parse_config\n\n\n"
        "def test_defaults(tmp_path):\n"
        "    p = tmp_path / 'c.json'\n"
        "    p.write_text('{}')\n"
        "    assert parse_config(p)['timeout'] == 30\n"
    ),
    "docs/usage.md": "Call `parse_config(path)`.\n",
}

XSS = '<img src=x onerror="alert(1)"><script>alert(2)</script>'

ISSUES = {
    1: {
        "title": "parse_config crashes on empty config file",
        "body": (
            "Calling `parse_config` on an empty file raises `JSONDecodeError`.\n\n"
            "```\nTraceback (most recent call last):\n"
            '  File "src/widgets/config.py", line 10, in parse_config\n'
            "    data = json.load(fh)\njson.decoder.JSONDecodeError: Expecting value\n```\n"
            "Expected: return the DEFAULTS."
        ),
        "labels": ["bug", "good first issue"],
    },
    2: {"title": "Improve render performance", "body": None, "labels": []},
    3: {"title": f"XSS test {XSS}", "body": f"Body with {XSS} and `render`", "labels": [XSS]},
    4: {"title": "Add widget themes", "body": "PR body", "labels": [], "pull_request": {"url": "x"}},
}


def _issue_json(n: int) -> dict:
    spec = ISSUES[n]
    data = {
        "number": n,
        "title": spec["title"],
        "body": spec["body"],
        "state": "open",
        "html_url": f"https://github.com/{OWNER}/{REPO}/issues/{n}",
        "user": {"login": "octo-dev", "type": "User"},
        "created_at": "2026-11-01T10:00:00Z",
        "updated_at": "2026-11-02T10:00:00Z",
        "labels": [{"name": lab} for lab in spec["labels"]],
        "comments": 1 if n == 1 else 0,
    }
    if "pull_request" in spec:
        data["pull_request"] = spec["pull_request"]
    return data


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep test output quiet
        pass

    def _send(self, status: int, payload, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-RateLimit-Limit", "5000")
        self.send_header("X-RateLimit-Remaining", "4999")
        self.send_header("X-RateLimit-Reset", str(int(time.time()) + 3600))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802 (http.server API)
        path = unquote(urlparse(self.path).path).rstrip("/")
        parts = [p for p in path.split("/") if p]

        if path == "/rate_limit":
            return self._send(200, {"resources": {"core": {"limit": 5000, "remaining": 4999,
                                                           "reset": int(time.time()) + 3600}}})

        # Raw content: /raw/{owner}/{repo}/{ref}/{path...}
        if parts[:1] == ["raw"] and len(parts) >= 5:
            owner, repo, _ref = parts[1:4]
            fpath = "/".join(parts[4:])
            if (owner, repo) == (OWNER, REPO) and fpath in FILES:
                return self._send(200, FILES[fpath].encode(), "text/plain; charset=utf-8")
            return self._send(404, b"404: Not Found", "text/plain")

        if parts[:1] != ["repos"] or len(parts) < 3:
            return self._send(404, {"message": "Not Found"})
        owner, repo, rest = parts[1], parts[2], parts[3:]
        if (owner, repo) != (OWNER, REPO):
            return self._send(404, {"message": "Not Found"})

        if not rest:
            return self._send(200, {
                "name": REPO, "full_name": f"{OWNER}/{REPO}", "description": "Fake repo",
                "default_branch": BRANCH, "language": "Python", "stargazers_count": 1234,
                "forks_count": 56, "open_issues_count": 4,
                "html_url": f"https://github.com/{OWNER}/{REPO}",
            })
        if rest == ["readme"]:
            return self._send(200, {"content": base64.b64encode(FILES["README.md"].encode()).decode(),
                                    "encoding": "base64"})
        if rest[:2] == ["git", "trees"]:
            tree = [{"path": p, "type": "blob", "size": len(c)} for p, c in FILES.items()]
            return self._send(200, {"sha": "abc", "tree": tree, "truncated": False})
        if rest[:1] == ["issues"] and len(rest) >= 2 and rest[1].isdigit():
            n = int(rest[1])
            if n not in ISSUES:
                return self._send(404, {"message": "Not Found"})
            if len(rest) == 3 and rest[2] == "comments":
                return self._send(200, [{"body": "I can reproduce this on 1.2.0.",
                                         "user": {"login": "helper", "type": "User"}}])
            return self._send(200, _issue_json(n))
        if rest[:1] == ["contents"]:
            fpath = "/".join(rest[1:])
            if fpath in FILES:
                return self._send(200, {"type": "file", "size": len(FILES[fpath]),
                                        "content": base64.b64encode(FILES[fpath].encode()).decode()})
        return self._send(404, {"message": "Not Found"})


def main(port: int = 8765) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"fake github on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8765)
