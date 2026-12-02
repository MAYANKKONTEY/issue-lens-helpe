"""GitHub Client Module for IssueLens.

Provides robust, evidence-focused access to the GitHub REST API:
- URL parsing and validation (repos and issues)
- Issue metadata retrieval
- Repository README and recursive file tree indexing
- Bounded source file content fetching
- Error handling for 401/403/404/410/429/5xx, timeouts and malformed URLs
- Bounded retries with exponential backoff for transient failures

Configuration (read when a client is created):
- ``GITHUB_TOKEN``     optional token, sent as ``Authorization: Bearer <token>``
- ``GITHUB_API_BASE``  REST API base URL (default ``https://api.github.com``)
- ``GITHUB_RAW_BASE``  raw content base URL (default ``https://raw.githubusercontent.com``)

Thread safety: every ``GitHubClient`` owns its own ``requests.Session`` and
mutable state (``rate_limit``, ``last_tree_truncated``...). A client must NOT
be shared between threads; create one per request/thread and ``close()`` it
(or use it as a context manager) when done.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
import os
import random
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse

import requests


DEFAULT_API_BASE = "https://api.github.com"
DEFAULT_RAW_BASE = "https://raw.githubusercontent.com"
GITHUB_API_VERSION = "2022-11-28"


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass
class GitHubRateLimit:
    """Tracks GitHub API rate limit state."""
    limit: int = 60
    remaining: int = 60
    reset_timestamp: int = 0

    @property
    def reset_datetime(self) -> Optional[datetime]:
        if self.reset_timestamp:
            return datetime.fromtimestamp(self.reset_timestamp, tz=timezone.utc)
        return None

    @property
    def is_exhausted(self) -> bool:
        return self.remaining <= 0

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


@dataclass
class RepoMetadata:
    """Repository metadata."""
    owner: str
    name: str
    full_name: str
    description: str
    default_branch: str
    language: Optional[str]
    stars: int
    forks: int
    open_issues: int
    html_url: str
    # True for private/internal repositories. IssueLens must never analyze these:
    # the server token might be able to read them, and results are shared publicly.
    private: bool = False

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


@dataclass
class IssueData:
    """GitHub issue details."""
    owner: str
    repo: str
    number: int
    title: str
    body: str
    state: str
    html_url: str
    author: str
    created_at: str
    updated_at: str = ""
    labels: List[str] = field(default_factory=list)
    comments_count: int = 0
    top_comments: List[str] = field(default_factory=list)
    is_pull_request: bool = False

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


# Compatibility aliases
GitHubRepoInfo = RepoMetadata
GitHubIssue = IssueData


@dataclass
class FileSnippet:
    """Retrieved source code snippet with exact line numbers."""
    path: str
    content: str
    start_line: int
    end_line: int
    total_lines: int
    is_truncated: bool = False
    evidence_reason: str = ""

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GitHubAPIError(Exception):
    """Base exception for GitHub API errors."""
    def __init__(self, message: str, status_code: Optional[int] = None, reset_time: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code
        self.reset_time = reset_time


class RateLimitExceededError(GitHubAPIError):
    """Raised when GitHub API rate limit (403/429) is reached."""
    pass


GitHubRateLimitError = RateLimitExceededError


class ResourceNotFoundError(GitHubAPIError):
    """Raised when repository or issue is not found (404/410)."""
    pass


GitHubResourceNotFoundError = ResourceNotFoundError


class InvalidGitHubURLError(ValueError):
    """Raised when a provided URL cannot be parsed into GitHub components."""
    pass


class GitHubNetworkError(GitHubAPIError):
    """Raised on connection timeout or network failure."""
    pass


# ---------------------------------------------------------------------------
# URL Parsing Helper
# ---------------------------------------------------------------------------

_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,38}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_SHORTHAND_RE = re.compile(r"^([A-Za-z0-9-]+)/([A-Za-z0-9._-]+?)(?:\.git)?(?:#(\w+))?$")
_ALLOWED_HOSTS = {"github.com", "www.github.com"}
# First path segments on github.com that are site pages, not repository owners.
_RESERVED_OWNERS = {
    "about", "apps", "collections", "contact", "customer-stories", "enterprise",
    "explore", "features", "issues", "login", "marketplace", "new", "notifications",
    "orgs", "organizations", "pricing", "pulls", "search", "settings", "signup",
    "sponsors", "topics", "trending",
}
_MAX_ISSUE_NUMBER = 10**9


def _validate_owner_repo(owner: str, repo: str) -> Tuple[str, str]:
    if repo.lower().endswith(".git"):
        repo = repo[:-4]
    if not _OWNER_RE.match(owner) or owner.lower() in _RESERVED_OWNERS:
        raise InvalidGitHubURLError(
            f"'{owner}' is not a valid GitHub user or organization name."
        )
    if not _REPO_RE.match(repo) or repo in (".", ".."):
        raise InvalidGitHubURLError(f"'{repo}' is not a valid GitHub repository name.")
    return owner, repo


def _parse_issue_number(raw: str) -> int:
    if not raw.isdigit():
        raise InvalidGitHubURLError(
            f"Invalid issue number '{raw}'. Expected a positive integer."
        )
    number = int(raw)
    if number <= 0 or number > _MAX_ISSUE_NUMBER:
        raise InvalidGitHubURLError(
            f"Invalid issue number '{raw}'. Expected a positive integer."
        )
    return number


def _pull_request_error(number: str) -> InvalidGitHubURLError:
    return InvalidGitHubURLError(
        f"That link points to pull request #{number}. IssueLens doesn't support pull "
        "requests yet - please paste a GitHub issue URL instead "
        "(e.g. https://github.com/owner/repo/issues/123)."
    )


def parse_github_url(url: str) -> Dict[str, Any]:
    """Parse a GitHub repository or issue URL.

    Accepts ``https://github.com/o/r/issues/1`` plus common variants: http,
    ``www.github.com``, a missing scheme, trailing slashes, query strings,
    ``#fragments``, a ``.git`` suffix and the shorthand ``owner/repo#123``.

    Returns ``{"owner", "repo", "issue_number", "is_issue"}``. Raises
    ``InvalidGitHubURLError`` (a ``ValueError``) for anything else, including
    pull request URLs.
    """
    if not url or not isinstance(url, str) or not url.strip():
        raise InvalidGitHubURLError("URL must be a non-empty string.")

    cleaned_url = url.strip()

    # Shorthand: owner/repo or owner/repo#123 (owners cannot contain dots, so
    # this never matches "github.com/owner").
    shorthand = _SHORTHAND_RE.match(cleaned_url)
    if shorthand and "://" not in cleaned_url:
        owner, repo = _validate_owner_repo(shorthand.group(1), shorthand.group(2))
        number = _parse_issue_number(shorthand.group(3)) if shorthand.group(3) is not None else None
        return {
            "owner": owner,
            "repo": repo,
            "issue_number": number,
            "is_issue": number is not None,
        }

    if not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", cleaned_url):
        cleaned_url = f"https://{cleaned_url}"

    parsed = urlparse(cleaned_url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise InvalidGitHubURLError("Only http(s) GitHub URLs are supported.")
    hostname = (parsed.hostname or "").lower()
    if hostname not in _ALLOWED_HOSTS:
        raise InvalidGitHubURLError(
            f"Invalid host '{parsed.hostname or ''}'. IssueLens currently only supports "
            "public repositories on github.com."
        )

    path_parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(path_parts) < 2:
        raise InvalidGitHubURLError(
            "Incomplete GitHub URL. Expected at least 'https://github.com/{owner}/{repo}'."
        )

    owner, repo = _validate_owner_repo(path_parts[0], path_parts[1])

    issue_number: Optional[int] = None
    if len(path_parts) >= 3:
        section = path_parts[2].lower()
        if section in ("pull", "pulls") and len(path_parts) >= 4:
            raise _pull_request_error(path_parts[3])
        if section == "issues" and len(path_parts) >= 4:
            issue_number = _parse_issue_number(path_parts[3])

    return {
        "owner": owner,
        "repo": repo,
        "issue_number": issue_number,
        "is_issue": issue_number is not None,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _has_dot_segment(value: str) -> bool:
    """True if ``value`` has an empty, ``.`` or ``..`` path segment (``/`` or ``\\`` separated).

    urllib3 removes dot segments when it prepares a URL, so ``a/../../user``
    would escape ``/repos/{owner}/{repo}/...`` and send an authenticated request
    to an arbitrary API path. Git never produces such paths or ref names.
    """
    return any(seg in ("", ".", "..") for seg in re.split(r"[/\\]", value))


def _env_base(name: str, default: str) -> str:
    value = (os.environ.get(name) or "").strip()
    return (value or default).rstrip("/")


def _clean_text(text: Any, limit: int = 200) -> str:
    collapsed = " ".join(str(text or "").split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 3] + "..."


def _humanize_wait(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60:
        return "less than a minute"
    minutes = int(math.ceil(seconds / 60.0))
    return f"~{minutes} min"


# ---------------------------------------------------------------------------
# GitHub Client
# ---------------------------------------------------------------------------

class GitHubClient:
    """Client for the public GitHub REST API.

    Not thread-safe: each instance owns a ``requests.Session`` and mutable
    state. Use one client per thread/request and ``close()`` it when done
    (``with GitHubClient() as gh: ...`` does that automatically).
    """

    BASE_URL = DEFAULT_API_BASE
    RAW_BASE_URL = DEFAULT_RAW_BASE
    MAX_FILE_BYTES = 60_000  # ~60 KB bound to prevent memory exhaustion
    MAX_ISSUE_BODY_CHARS = 20_000
    MAX_COMMENTS = 5
    MAX_COMMENT_CHARS = 1_000
    CONNECT_TIMEOUT = 5
    MAX_ATTEMPTS = 3
    BACKOFF_BASE = 0.5
    MAX_TOTAL_RETRY_WAIT = 6.0
    MAX_RETRY_AFTER = 5.0
    RETRYABLE_STATUS = frozenset({500, 502, 503, 504})

    EXCLUDED_EXTENSIONS = {
        ".png", ".jpg", ".jpeg", ".gif", ".ico", ".svg", ".webp",
        ".pdf", ".zip", ".tar", ".gz", ".7z", ".rar",
        ".exe", ".dll", ".so", ".dylib", ".bin", ".pyc", ".pyo",
        ".whl", ".ttf", ".woff", ".woff2", ".eot",
        ".mp4", ".mov", ".avi", ".mp3", ".wav",
        ".ai", ".psd", ".eps", ".sketch",
        ".lock", ".map", ".min.js", ".min.css"
    }
    EXCLUDED_PREFIXES = (".git/", ".github/workflows/", "node_modules/", "dist/", "build/")

    def __init__(
        self,
        token: Optional[str] = None,
        timeout: int = 15,
        *,
        api_base: Optional[str] = None,
        raw_base: Optional[str] = None,
        max_attempts: Optional[int] = None,
        sleep: Optional[Callable[[float], None]] = None,
    ):
        raw_token = token or os.environ.get("GITHUB_TOKEN")
        self.token = raw_token.strip() if raw_token and raw_token.strip() else None
        self.timeout = timeout
        # Effective endpoints (instance attributes shadow the class defaults).
        self.BASE_URL = (api_base.rstrip("/") if api_base else _env_base("GITHUB_API_BASE", DEFAULT_API_BASE))
        self.RAW_BASE_URL = (raw_base.rstrip("/") if raw_base else _env_base("GITHUB_RAW_BASE", DEFAULT_RAW_BASE))
        self.max_attempts = max(1, int(max_attempts if max_attempts is not None else self.MAX_ATTEMPTS))
        self._sleep: Callable[[float], None] = sleep or time.sleep

        self.rate_limit = GitHubRateLimit()
        self.last_tree_truncated: bool = False
        self.last_tree_error: Optional[str] = None

        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": GITHUB_API_VERSION,
            "User-Agent": "IssueLens-Assistant/1.0",
        })
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Close the underlying HTTP session."""
        try:
            self.session.close()
        except Exception:
            pass

    def __enter__(self) -> "GitHubClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __repr__(self) -> str:
        return (
            f"GitHubClient(api_base={self.BASE_URL!r}, "
            f"authenticated={bool(self.token)}, timeout={self.timeout!r})"
        )

    # -- URL helpers -------------------------------------------------------

    @staticmethod
    def parse_repo_url(url: str) -> Tuple[str, str]:
        """Extract (owner, repo) from a GitHub repository URL."""
        parsed = parse_github_url(url)
        return parsed["owner"], parsed["repo"]

    @staticmethod
    def parse_issue_url(url: str) -> Tuple[str, str, int]:
        """Extract (owner, repo, issue_number) from a GitHub issue URL."""
        parsed = parse_github_url(url)
        if not parsed.get("is_issue") or parsed.get("issue_number") is None:
            raise InvalidGitHubURLError(f"URL is not a valid GitHub issue URL: '{url}'")
        return parsed["owner"], parsed["repo"], parsed["issue_number"]

    @staticmethod
    def _seg(value: Any) -> str:
        """Quote a single URL path segment (owner, repo...)."""
        return quote(str(value), safe="")

    def _redact(self, text: str) -> str:
        if self.token and text:
            return text.replace(self.token, "***")
        return text

    # -- rate limit bookkeeping -------------------------------------------

    def _update_rate_limit(self, resp: requests.Response) -> None:
        try:
            resource = resp.headers.get("X-RateLimit-Resource")
            if resource and resource != "core":
                return  # search/graphql buckets are tracked separately by GitHub
            limit = resp.headers.get("X-RateLimit-Limit")
            remaining = resp.headers.get("X-RateLimit-Remaining")
            reset = resp.headers.get("X-RateLimit-Reset")
            if limit is not None:
                self.rate_limit.limit = int(limit)
            if remaining is not None:
                self.rate_limit.remaining = int(remaining)
            if reset is not None:
                self.rate_limit.reset_timestamp = int(reset)
        except (ValueError, TypeError, AttributeError):
            pass

    @staticmethod
    def _retry_after_seconds(resp: requests.Response) -> Optional[float]:
        value = (resp.headers.get("Retry-After") or "").strip()
        if value.isdigit():
            return float(value)
        return None

    # -- HTTP core ---------------------------------------------------------

    def _send(self, method: str, url: str, **kwargs) -> requests.Response:
        """Send a request with bounded retries; does not inspect 4xx statuses.

        Retries connection errors, timeouts and 500/502/503/504 with
        exponential backoff + jitter, honouring small ``Retry-After`` values.
        Never retries 4xx responses.
        """
        kwargs.setdefault("timeout", (self.CONNECT_TIMEOUT, self.timeout))
        attempt = 0
        waited = 0.0
        while True:
            attempt += 1
            backoff = self.BACKOFF_BASE * (2 ** (attempt - 1)) + random.uniform(0, 0.25)
            try:
                resp = self.session.request(method, url, **kwargs)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                if attempt < self.max_attempts and waited + backoff <= self.MAX_TOTAL_RETRY_WAIT:
                    waited += backoff
                    self._sleep(backoff)
                    continue
                if isinstance(exc, requests.exceptions.Timeout):
                    raise GitHubNetworkError(
                        f"Request to GitHub timed out after {self.timeout}s "
                        f"({attempt} attempt{'s' if attempt > 1 else ''}). Please try again."
                    ) from None
                raise GitHubNetworkError(
                    "Could not connect to GitHub. Please check your connection and try again. "
                    f"({self._redact(_clean_text(type(exc).__name__))})"
                ) from None
            except requests.exceptions.RequestException as exc:
                raise GitHubNetworkError(
                    f"Network error communicating with GitHub: {self._redact(_clean_text(exc))}"
                ) from None

            if resp.status_code in self.RETRYABLE_STATUS and attempt < self.max_attempts:
                retry_after = self._retry_after_seconds(resp)
                if retry_after is not None:
                    delay = retry_after if retry_after <= self.MAX_RETRY_AFTER else None
                else:
                    delay = backoff
                if delay is not None and waited + delay <= self.MAX_TOTAL_RETRY_WAIT:
                    resp.close()
                    waited += delay
                    self._sleep(delay)
                    continue
            return resp

    def _api_error_message(self, resp: requests.Response) -> str:
        try:
            data = resp.json()
            msg = data.get("message") if isinstance(data, dict) else None
        except Exception:
            msg = None
        if not msg:
            try:
                msg = resp.text
            except Exception:
                msg = ""
        return self._redact(_clean_text(msg))

    def _rate_limit_error(self, resp: requests.Response, api_msg: str) -> RateLimitExceededError:
        now = time.time()
        retry_after = self._retry_after_seconds(resp)
        reset_hdr = (resp.headers.get("X-RateLimit-Reset") or "").strip()
        reset_time: Optional[int] = int(reset_hdr) if reset_hdr.isdigit() else None
        if retry_after is not None:
            reset_time = int(now + retry_after)
        if reset_time:
            resets = f"Resets in {_humanize_wait(reset_time - now)}."
        else:
            resets = "Please wait a few minutes and try again."
        if "secondary" in api_msg.lower() or (
            retry_after is not None and resp.headers.get("X-RateLimit-Remaining") != "0"
        ):
            msg = (
                "GitHub's secondary rate limit was triggered (too many requests in a short "
                f"time). {resets}"
            )
        else:
            msg = f"GitHub API rate limit reached ({resp.status_code}). {resets}"
            if not self.token:
                msg += " Adding a GITHUB_TOKEN raises the limit from 60 to 5,000 requests/hour."
        return RateLimitExceededError(msg, status_code=resp.status_code, reset_time=reset_time)

    def _raise_for_status(self, resp: requests.Response) -> None:
        status = resp.status_code
        if status < 400:
            return
        api_msg = self._api_error_message(resp)

        if status == 429 or (
            status == 403
            and (
                resp.headers.get("X-RateLimit-Remaining") == "0"
                or "rate limit" in api_msg.lower()
            )
        ):
            raise self._rate_limit_error(resp, api_msg)

        if status == 401:
            raise GitHubAPIError(
                "GitHub rejected the configured token (401 Bad credentials). "
                "Check that GITHUB_TOKEN is valid and not expired.",
                status_code=401,
            )
        if status == 403:
            detail = f" GitHub said: {api_msg}" if api_msg else ""
            raise GitHubAPIError(
                "GitHub denied access (403). The repository may be private, blocked, "
                f"or require different permissions.{detail}",
                status_code=403,
            )
        if status in (404, 410):
            raise ResourceNotFoundError(
                f"Requested resource not found on GitHub ({status}). "
                "Ensure the repository is public and the URL is spelled correctly.",
                status_code=status,
            )
        if status == 451:
            raise GitHubAPIError(
                "This repository is unavailable for legal reasons (451).", status_code=451
            )
        if status >= 500:
            raise GitHubAPIError(
                f"GitHub is having trouble right now ({status}). Please try again shortly.",
                status_code=status,
            )
        detail = f": {api_msg}" if api_msg else ""
        raise GitHubAPIError(f"GitHub API error {status}{detail}", status_code=status)

    def _request(self, method: str, endpoint: str, **kwargs) -> requests.Response:
        url = endpoint if endpoint.startswith(("http://", "https://")) else f"{self.BASE_URL}{endpoint}"
        resp = self._send(method, url, **kwargs)
        self._update_rate_limit(resp)
        self._raise_for_status(resp)
        return resp

    @staticmethod
    def _json(resp: requests.Response) -> Any:
        try:
            return resp.json()
        except ValueError:
            raise GitHubAPIError(
                "GitHub returned an unexpected (non-JSON) response.",
                status_code=resp.status_code,
            ) from None

    # -- repository / issue -----------------------------------------------

    def fetch_repo_metadata(self, owner: str, repo: str) -> RepoMetadata:
        """Fetch repository metadata and default branch."""
        try:
            resp = self._request("GET", f"/repos/{self._seg(owner)}/{self._seg(repo)}")
        except ResourceNotFoundError as exc:
            raise ResourceNotFoundError(
                f"Repository '{owner}/{repo}' was not found. Please verify the URL and confirm the repository is public.",
                status_code=exc.status_code,
            ) from None
        data = self._json(resp)
        if not isinstance(data, dict):
            raise GitHubAPIError("GitHub returned unexpected repository data.", status_code=resp.status_code)
        return RepoMetadata(
            owner=owner,
            name=data.get("name") or repo,
            full_name=data.get("full_name") or f"{owner}/{repo}",
            description=data.get("description") or "No description provided.",
            default_branch=data.get("default_branch") or "main",
            language=data.get("language") or "Unspecified",
            stars=int(data.get("stargazers_count") or 0),
            forks=int(data.get("forks_count") or 0),
            open_issues=int(data.get("open_issues_count") or 0),
            html_url=data.get("html_url") or f"https://github.com/{owner}/{repo}",
            private=bool(data.get("private")) or str(data.get("visibility") or "public").lower() != "public",
        )

    get_repository = fetch_repo_metadata

    @staticmethod
    def _is_bot(comment: Dict[str, Any]) -> bool:
        user = comment.get("user") or {}
        if not isinstance(user, dict):
            return False
        login = str(user.get("login") or "")
        return user.get("type") == "Bot" or login.endswith("[bot]")

    def _fetch_top_comments(self, owner: str, repo: str, issue_number: int) -> List[str]:
        """Best-effort: first MAX_COMMENTS non-bot comments; [] on any failure."""
        try:
            resp = self._request(
                "GET",
                f"/repos/{self._seg(owner)}/{self._seg(repo)}/issues/{issue_number}/comments",
                params={"per_page": 30},
            )
            payload = resp.json()
        except Exception:
            return []
        if not isinstance(payload, list):
            return []
        comments: List[str] = []
        for c in payload:
            if not isinstance(c, dict) or self._is_bot(c):
                continue
            body = (c.get("body") or "").strip()
            if body:
                comments.append(body[: self.MAX_COMMENT_CHARS])
            if len(comments) >= self.MAX_COMMENTS:
                break
        return comments

    def fetch_issue(self, owner: str, repo: str, issue_number: int) -> IssueData:
        """Fetch issue title, description, labels, and top comments.

        Pull requests are returned too (GitHub serves them from the issues
        endpoint) with ``is_pull_request=True`` so the caller can warn.
        """
        try:
            number = int(issue_number)
        except (TypeError, ValueError):
            raise InvalidGitHubURLError(f"Invalid issue number '{issue_number}'.") from None
        if number <= 0:
            raise InvalidGitHubURLError(f"Invalid issue number '{issue_number}'.")

        try:
            resp = self._request("GET", f"/repos/{self._seg(owner)}/{self._seg(repo)}/issues/{number}")
        except ResourceNotFoundError as exc:
            if exc.status_code == 410:
                msg = f"Issue #{number} in '{owner}/{repo}' was deleted, or issues are disabled for this repository."
            else:
                msg = (
                    f"Issue #{number} was not found in repository '{owner}/{repo}'. "
                    "Please check the issue number and that the repository is public."
                )
            raise ResourceNotFoundError(msg, status_code=exc.status_code) from None
        data = self._json(resp)
        if not isinstance(data, dict):
            raise GitHubAPIError("GitHub returned unexpected issue data.", status_code=resp.status_code)

        labels: List[str] = []
        for label in data.get("labels") or []:
            if isinstance(label, dict) and label.get("name"):
                labels.append(str(label["name"]))
            elif isinstance(label, str) and label:
                labels.append(label)

        try:
            comments_count = int(data.get("comments") or 0)
        except (TypeError, ValueError):
            comments_count = 0
        top_comments = self._fetch_top_comments(owner, repo, number) if comments_count > 0 else []

        body = data.get("body") or ""
        if len(body) > self.MAX_ISSUE_BODY_CHARS:
            body = body[: self.MAX_ISSUE_BODY_CHARS] + "\n\n[... issue body truncated ...]"

        return IssueData(
            owner=owner,
            repo=repo,
            number=number,
            title=data.get("title") or f"Issue #{number}",
            body=body,
            state=data.get("state") or "open",
            html_url=data.get("html_url") or f"https://github.com/{owner}/{repo}/issues/{number}",
            author=(data.get("user") or {}).get("login", "unknown"),
            created_at=data.get("created_at") or "",
            updated_at=data.get("updated_at") or "",
            labels=labels,
            comments_count=comments_count,
            top_comments=top_comments,
            is_pull_request=data.get("pull_request") is not None,
        )

    get_issue = fetch_issue

    def fetch_readme(self, owner: str, repo: str, max_chars: int = 8000) -> str:
        """Fetch repository README content. Returns empty string if missing."""
        try:
            resp = self._request("GET", f"/repos/{self._seg(owner)}/{self._seg(repo)}/readme")
            data = resp.json()
            raw_content = data.get("content", "") if isinstance(data, dict) else ""
            if raw_content:
                decoded = base64.b64decode(raw_content).decode("utf-8", errors="replace")
                return decoded[:max_chars]
            return ""
        except Exception:
            return ""

    get_readme = fetch_readme

    # -- file tree ----------------------------------------------------------

    def _is_excluded_path(self, path: str) -> bool:
        lower_p = path.lower()
        if (
            lower_p.startswith(self.EXCLUDED_PREFIXES)
            or "/node_modules/" in lower_p
            or "/site-packages/" in lower_p
        ):
            return True
        name = lower_p.rsplit("/", 1)[-1]
        return any(name.endswith(ext) for ext in self.EXCLUDED_EXTENSIONS)

    def _fetch_tree_paths(self, owner: str, repo: str, ref: str) -> Tuple[List[str], bool]:
        if not ref or _has_dot_segment(ref):
            raise InvalidGitHubURLError("Invalid branch name.")
        resp = self._request(
            "GET",
            f"/repos/{self._seg(owner)}/{self._seg(repo)}/git/trees/{quote(ref, safe='/')}",
            params={"recursive": "1"},
        )
        data = self._json(resp)
        if not isinstance(data, dict):
            return [], False
        paths: List[str] = []
        for item in data.get("tree") or []:
            if not isinstance(item, dict) or item.get("type") != "blob":
                continue
            p = item.get("path")
            if isinstance(p, str) and p and not self._is_excluded_path(p):
                paths.append(p)
        return paths, bool(data.get("truncated"))

    def fetch_file_tree(
        self,
        owner: str,
        repo: str,
        default_branch: str = "main",
        branch: Optional[str] = None,
        max_items: int = 4000,
    ) -> List[str]:
        """Fetch the recursive file tree (blob paths) using the Git Trees API.

        Returns a sorted list of at most ``max_items`` paths. When the list is
        incomplete (GitHub truncated the tree, or ``max_items`` cut it),
        ``self.last_tree_truncated`` is True. Shallower paths are kept first
        when cutting. If ``main`` is missing (404) and no explicit branch was
        requested, ``master`` is tried once. ``RateLimitExceededError``
        propagates; other failures return ``[]`` and set
        ``self.last_tree_error``.
        """
        self.last_tree_truncated = False
        self.last_tree_error = None
        target_branch = branch or default_branch or "main"
        try:
            try:
                paths, truncated = self._fetch_tree_paths(owner, repo, target_branch)
            except ResourceNotFoundError:
                if target_branch == "main" and not branch:
                    paths, truncated = self._fetch_tree_paths(owner, repo, "master")
                else:
                    raise
        except RateLimitExceededError:
            raise
        except Exception as exc:
            self.last_tree_error = self._redact(str(exc))
            return []

        unique = sorted(set(paths))
        limit = max(0, int(max_items))
        if len(unique) > limit:
            truncated = True
            unique = sorted(sorted(unique, key=lambda p: (p.count("/"), p))[:limit])
        self.last_tree_truncated = truncated
        return unique

    get_file_tree = fetch_file_tree

    # -- file content ---------------------------------------------------------

    def _decode_file_bytes(self, content: bytes) -> Optional[str]:
        """Decode bounded file bytes; None for binary content."""
        content = content[: self.MAX_FILE_BYTES]
        if b"\x00" in content[:8192]:
            return None
        return content.decode("utf-8-sig", errors="replace")

    def _read_bounded(self, resp: requests.Response) -> bytes:
        chunks: List[bytes] = []
        total = 0
        for chunk in resp.iter_content(chunk_size=16384):
            if not chunk:
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total >= self.MAX_FILE_BYTES:
                break
        return b"".join(chunks)[: self.MAX_FILE_BYTES]

    def fetch_file_content(
        self, owner: str, repo: str, path: str, ref: Optional[str] = None, branch: Optional[str] = None
    ) -> Optional[str]:
        """Fetch a file's text, bounded to MAX_FILE_BYTES (longer files are cut).

        Uses ``branch`` or ``ref`` (callers should pass the repo default
        branch; ``HEAD`` is used when neither is given). Returns None for
        missing (404) or binary files. Falls back to the contents API only
        when the raw download fails for a reason other than 404.
        """
        clean_path = (path or "").strip().lstrip("/")
        if not clean_path:
            return None
        target_ref = branch or ref
        if _has_dot_segment(clean_path) or (target_ref and _has_dot_segment(target_ref)):
            return None  # never let "../" re-target an authenticated request
        quoted_path = quote(clean_path, safe="/")
        raw_url = (
            f"{self.RAW_BASE_URL}/{self._seg(owner)}/{self._seg(repo)}/"
            f"{quote(target_ref or 'HEAD', safe='/')}/{quoted_path}"
        )
        try:
            resp = self._send("GET", raw_url, stream=True)
            try:
                if resp.status_code == 200:
                    return self._decode_file_bytes(self._read_bounded(resp))
                if resp.status_code == 404:
                    return None
            finally:
                resp.close()
        except Exception:
            pass  # fall through to the contents API

        try:
            params = {"ref": target_ref} if target_ref else None
            resp = self._request(
                "GET",
                f"/repos/{self._seg(owner)}/{self._seg(repo)}/contents/{quoted_path}",
                params=params,
            )
            data = resp.json()
            if not isinstance(data, dict) or data.get("type") != "file":
                return None
            content_b64 = data.get("content") or ""
            if not content_b64:
                return None
            return self._decode_file_bytes(base64.b64decode(content_b64))
        except Exception:
            return None

    get_file_content = fetch_file_content

    # -- rate limit ---------------------------------------------------------

    def get_rate_limit_status(self) -> Dict[str, Any]:
        """Fetch current rate limit status (GET /rate_limit does not consume quota)."""
        try:
            resp = self._request("GET", "/rate_limit")
            data = resp.json()
            core = data.get("resources", {}).get("core", {})
            remaining = core.get("remaining", self.rate_limit.remaining)
            limit = core.get("limit", self.rate_limit.limit)
            reset_ts = core.get("reset", self.rate_limit.reset_timestamp)
            reset_dt = (
                datetime.fromtimestamp(reset_ts, tz=timezone.utc).strftime("%H:%M:%S UTC")
                if reset_ts
                else "Unknown"
            )
            return {
                "limit": limit,
                "remaining": remaining,
                "reset_time": reset_dt,
                "authenticated": bool(self.token),
            }
        except Exception:
            return {
                "limit": getattr(self.rate_limit, "limit", 60),
                "remaining": getattr(self.rate_limit, "remaining", 60),
                "reset_time": "Unknown",
                "authenticated": bool(self.token),
            }
