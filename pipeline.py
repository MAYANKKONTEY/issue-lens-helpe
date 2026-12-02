"""IssueLens analysis pipeline (pure Python, no Streamlit).

    issue URL -> parse -> repo metadata -> issue -> README -> file tree (default branch)
              -> keywords -> ranked files -> evidence snippets -> Gemma 4 (or offline synthesis)

Every failure inside the GitHub client / analyzer / AI engine is converted into a
:class:`PipelineError` that carries a *user-safe* message and a machine ``kind`` so
the UI can render a friendly error without ever showing a traceback.

The result is an :class:`AnalysisBundle`: plain dicts/lists plus the pydantic
``IssueAnalysisResult`` - fully picklable so it can be cached and shared between
users.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

import analyzer
from ai_engine import (
    GemmaAPIError,
    GemmaEngine,
    GemmaQuotaExceededError,
    InvalidAPIKeyError,
    IssueAnalysisResult,
    MalformedAIResponseError,
)
from github_client import (
    GitHubAPIError,
    GitHubClient,
    GitHubNetworkError,
    InvalidGitHubURLError,
    RateLimitExceededError,
    ResourceNotFoundError,
    parse_github_url,
)
from sample_data import SAMPLE_ISSUES

try:  # labels added by newer engine/sample versions; keep working with older ones
    from sample_data import DEMO_SAMPLE_LABEL
except ImportError:  # pragma: no cover
    DEMO_SAMPLE_LABEL = "Pre-computed demo sample (not a live Gemma analysis)"
try:
    from ai_engine import OFFLINE_SYNTHESIS_LABEL
except ImportError:  # pragma: no cover
    OFFLINE_SYNTHESIS_LABEL = ""

logger = logging.getLogger("issuelens.pipeline")

ProgressFn = Optional[Callable[[str], None]]

MAX_INPUT_CHARS = 500
MAX_BODY_CHARS = 20_000
MAX_COMMENT_CHARS = 1_500
TREE_MAX_ITEMS = 4000
TOP_FILES = 5
AI_QUEUE_TIMEOUT_S = float(os.environ.get("AI_QUEUE_TIMEOUT_SECONDS", "45") or 45)

ERROR_KINDS = (
    "invalid_url",
    "not_found",
    "rate_limited",
    "github_error",
    "network",
    "ai_auth",
    "ai_quota",
    "ai_error",
    "busy",
    "session_limit",
    "internal",
)

_HINTS: Dict[str, str] = {
    "invalid_url": "Paste a link like https://github.com/owner/repo/issues/123 or type owner/repo#123.",
    "not_found": "Check the spelling and make sure the repository is public. Private repositories are not supported.",
    "rate_limited": "GitHub limits anonymous traffic. Wait a few minutes or try one of the demo samples.",
    "github_error": "GitHub returned an unexpected response. Please try again in a moment.",
    "network": "IssueLens could not reach GitHub. Check your connection or try again shortly.",
    "ai_auth": "The Gemini API key was rejected. Check the key (or clear it to use the server key / offline mode).",
    "ai_quota": "The Gemma 4 quota is exhausted for now. Try again later or use your own Gemini key.",
    "ai_error": "The AI model returned an unusable answer. Please try again.",
    "busy": "Many people are using IssueLens right now. Please try again in a minute.",
    "session_limit": "Issues that were already analyzed (and the demo samples) still load instantly.",
    "internal": "An unexpected error occurred. Please try again; if it persists, open an issue on GitHub.",
}


class PipelineError(Exception):
    """A failure with a message that is safe to show to end users."""

    def __init__(
        self,
        user_message: str,
        kind: str = "internal",
        *,
        hint: Optional[str] = None,
        retry_after_s: Optional[int] = None,
    ) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.kind = kind if kind in ERROR_KINDS else "internal"
        self.hint = hint if hint is not None else _HINTS.get(self.kind, "")
        self.retry_after_s = retry_after_s

    def __reduce__(self):  # keep picklable with keyword-only args
        return (_rebuild_pipeline_error, (self.user_message, self.kind, self.hint, self.retry_after_s))


def _rebuild_pipeline_error(msg, kind, hint, retry):  # pragma: no cover - trivial
    return PipelineError(msg, kind, hint=hint, retry_after_s=retry)


# ---------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------


@dataclass
class AnalysisBundle:
    """Everything the UI needs to render one analysis. Picklable."""

    issue_key: str
    repo: Dict[str, Any]
    issue: Dict[str, Any]
    evidence: List[Dict[str, Any]]
    keywords: List[str]
    file_tree_size: int
    tree_truncated: bool
    analysis: IssueAnalysisResult
    mode: str  # 'live' | 'demo' | 'offline'
    warnings: List[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    model_name: str = ""
    created_at: float = field(default_factory=time.time)
    # False for transient results (AI degraded to offline, GitHub-down demo fallback)
    cacheable: bool = True

    def to_dict(self) -> Dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name != "analysis"}
        d["analysis"] = _analysis_to_dict(self.analysis)
        return d


def _analysis_to_dict(analysis: Any) -> Dict[str, Any]:
    if analysis is None:
        return {}
    if hasattr(analysis, "model_dump"):
        try:
            return analysis.model_dump(mode="json")
        except Exception:
            return analysis.model_dump()
    if isinstance(analysis, dict):
        return dict(analysis)
    return {}


# ---------------------------------------------------------------------------
# Input parsing / helpers
# ---------------------------------------------------------------------------

_SHORT_REF = re.compile(r"^([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+)#(\d+)$")


def parse_issue_ref(text: str) -> Tuple[str, str, int]:
    """Accept an issue/PR URL or ``owner/repo#123``; return ``(owner, repo, number)``."""
    if not isinstance(text, str) or not text.strip():
        raise PipelineError("Please paste a GitHub issue link.", "invalid_url")
    raw = text.strip()
    if len(raw) > MAX_INPUT_CHARS:
        raise PipelineError("That link is too long to be a GitHub issue URL.", "invalid_url")

    m = _SHORT_REF.match(raw)
    if m:  # owner/repo#123 -> canonical URL so the GitHub client validates the names
        raw = f"https://github.com/{m.group(1)}/{m.group(2)}/issues/{m.group(3)}"
    try:
        parsed = parse_github_url(raw)
    except (InvalidGitHubURLError, ValueError) as exc:
        detail = str(exc).strip() or "unrecognized format"
        if len(detail) > 240:
            detail = detail[:240] + "…"
        raise PipelineError(detail, "invalid_url") from None
    if not parsed.get("is_issue") or parsed.get("issue_number") is None:
        raise PipelineError(
            "That is a repository link. Please open a specific issue and paste its URL "
            "(it contains /issues/<number>).",
            "invalid_url",
        )
    owner, repo, num = parsed["owner"], parsed["repo"], int(parsed["issue_number"])

    if repo.endswith(".git"):
        repo = repo[:-4]
    if num <= 0 or num > 10_000_000:
        raise PipelineError("The issue number looks invalid.", "invalid_url")
    if owner in {".", ".."} or repo in {".", ".."}:
        raise PipelineError("Invalid repository name.", "invalid_url")
    return owner, repo, num


def issue_key(owner: str, repo: str, number: int) -> str:
    """Normalized, case-insensitive cache/share key: ``owner/repo#123``."""
    return f"{owner.lower()}/{repo.lower()}#{int(number)}"


def normalize_issue_input(text: str) -> str:
    """Return the normalized key for user input (raises PipelineError on bad input)."""
    return issue_key(*parse_issue_ref(text))


def find_sample_key(key: str) -> Optional[str]:
    low = key.lower()
    for k in SAMPLE_ISSUES:
        if k.lower() == low:
            return k
    return None


def key_fingerprint(secret: Optional[str]) -> str:
    """Short, non-reversible fingerprint of a secret for cache keys (never the key itself)."""
    if not secret:
        return "none"
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:12]


_SAFE_GH_URL = re.compile(r"^https://github\.com/[A-Za-z0-9_.\-]+(/[^\s\"'<>`]*)?$")


def is_safe_github_url(url: Any) -> bool:
    return isinstance(url, str) and bool(_SAFE_GH_URL.match(url)) and len(url) < 2000


def github_blob_url(full_name: str, branch: str, path: str, start: Optional[int] = None, end: Optional[int] = None) -> str:
    """Link to a file on GitHub at ``branch`` with an optional ``#Lstart-Lend`` anchor."""
    url = (
        f"https://github.com/{quote(full_name, safe='/')}/blob/"
        f"{quote(branch or 'HEAD', safe='')}/{quote(path, safe='/')}"
    )
    try:
        s = int(start) if start else 0
        e = int(end) if end else 0
    except (TypeError, ValueError):
        s = e = 0
    if s > 0:
        url += f"#L{s}" + (f"-L{e}" if e > s else "")
    return url


def _emit(progress: ProgressFn, msg: str) -> None:
    if progress is None:
        return
    try:
        progress(msg)
    except Exception:  # a broken UI callback must never break the analysis
        logger.debug("progress callback failed", exc_info=True)


def _close(client: Any) -> None:
    try:
        close = getattr(client, "close", None)
        if callable(close):
            close()
        else:
            sess = getattr(client, "session", None)
            if sess is not None:
                sess.close()
    except Exception:
        pass


class _ThreadLocalFetcher:
    """File-content fetcher that is safe to call from several threads.

    Each thread lazily gets its own ``GitHubClient`` (they are not thread-safe);
    all of them are closed by :meth:`close`.
    """

    def __init__(self, token: Optional[str]) -> None:
        self._token = token or None
        self._local = threading.local()
        self._clients: List[Any] = []
        self._lock = threading.Lock()

    def _client(self) -> Any:
        client = getattr(self._local, "client", None)
        if client is None:
            client = GitHubClient(token=self._token)
            self._local.client = client
            with self._lock:
                self._clients.append(client)
        return client

    def get_file_content(self, owner: str, repo: str, path: str, ref: Optional[str] = None,
                         branch: Optional[str] = None) -> Optional[str]:
        return self._client().fetch_file_content(owner, repo, path, ref=ref, branch=branch)

    fetch_file_content = get_file_content

    def close(self) -> None:
        with self._lock:
            clients, self._clients = self._clients, []
        for c in clients:
            _close(c)


def _fmt_wait(seconds: Optional[int]) -> str:
    if not seconds or seconds <= 0:
        return "a few minutes"
    mins = max(1, int(round(seconds / 60)))
    return f"about {mins} minute{'s' if mins != 1 else ''}"


def _github_call(fn: Callable[..., Any], *args: Any, what: str, **kwargs: Any) -> Any:
    """Run a GitHub client call and map exceptions to PipelineError."""
    try:
        return fn(*args, **kwargs)
    except PipelineError:
        raise
    except RateLimitExceededError as exc:
        retry = None
        reset = getattr(exc, "reset_time", None)
        if reset:
            retry = max(0, int(reset - time.time()))
        raise PipelineError(
            f"GitHub's rate limit was reached while loading the {what}. Try again in {_fmt_wait(retry)}.",
            "rate_limited",
            retry_after_s=retry,
        ) from None
    except ResourceNotFoundError:
        raise PipelineError(f"The {what} was not found on GitHub (it may be private or deleted).", "not_found") from None
    except GitHubNetworkError:
        raise PipelineError(f"Could not reach GitHub while loading the {what}.", "network") from None
    except GitHubAPIError as exc:
        code = getattr(exc, "status_code", None)
        raise PipelineError(
            f"GitHub returned an error{f' ({code})' if code else ''} while loading the {what}.", "github_error"
        ) from None
    except InvalidGitHubURLError:
        raise PipelineError("That doesn't look like a valid GitHub issue link.", "invalid_url") from None
    except (ConnectionError, TimeoutError, OSError):
        raise PipelineError(f"Could not reach GitHub while loading the {what}.", "network") from None


# ---------------------------------------------------------------------------
# AI concurrency guard
# ---------------------------------------------------------------------------

_sem_lock = threading.Lock()
_ai_semaphore: Optional[threading.BoundedSemaphore] = None
_ai_limit = 0


def set_ai_concurrency(limit: int) -> None:
    """Configure the process-wide cap on concurrent Gemma calls (idempotent)."""
    global _ai_semaphore, _ai_limit
    limit = max(1, int(limit))
    with _sem_lock:
        if _ai_semaphore is None or limit != _ai_limit:
            _ai_semaphore = threading.BoundedSemaphore(limit)
            _ai_limit = limit


def get_ai_semaphore() -> threading.BoundedSemaphore:
    if _ai_semaphore is None:
        try:
            default = int(os.environ.get("MAX_CONCURRENT_AI_CALLS", "4") or 4)
        except ValueError:
            default = 4
        set_ai_concurrency(default)
    assert _ai_semaphore is not None
    return _ai_semaphore


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------


def _repo_to_dict(meta: Any, owner: str, repo: str) -> Dict[str, Any]:
    g = (lambda k, d=None: meta.get(k, d)) if isinstance(meta, dict) else (lambda k, d=None: getattr(meta, k, d))
    full = g("full_name") or f"{owner}/{repo}"
    html_url = g("html_url") or f"https://github.com/{full}"
    if not is_safe_github_url(html_url):
        html_url = f"https://github.com/{owner}/{repo}"
    return {
        "owner": g("owner") or owner,
        "name": g("name") or repo,
        "full_name": full,
        "description": g("description") or "",
        "default_branch": g("default_branch") or "main",
        "language": g("language") or "Unspecified",
        "stars": int(g("stars", 0) or 0),
        "forks": int(g("forks", 0) or 0),
        "open_issues": int(g("open_issues", 0) or 0),
        "html_url": html_url,
    }


def _is_private(meta: Any) -> bool:
    val = meta.get("private") if isinstance(meta, dict) else getattr(meta, "private", False)
    return val is True


def _issue_to_dict(data: Any, owner: str, repo: str, number: int) -> Dict[str, Any]:
    g = (lambda k, d=None: data.get(k, d)) if isinstance(data, dict) else (lambda k, d=None: getattr(data, k, d))
    html_url = g("html_url") or f"https://github.com/{owner}/{repo}/issues/{number}"
    if not is_safe_github_url(html_url):
        html_url = f"https://github.com/{owner}/{repo}/issues/{number}"
    body = str(g("body") or "")
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS] + "\n\n…[truncated]"
    comments = [str(c)[:MAX_COMMENT_CHARS] for c in (g("top_comments") or [])[:3]]
    return {
        "number": int(g("number", number) or number),
        "title": str(g("title") or f"Issue #{number}"),
        "body": body,
        "labels": [str(l) for l in (g("labels") or [])][:30],
        "author": str(g("author") or "unknown"),
        "state": str(g("state") or "open"),
        "html_url": html_url,
        "is_pull_request": bool(g("is_pull_request", False)),
        "comments_count": int(g("comments_count", 0) or 0),
        "created_at": str(g("created_at") or ""),
        "top_comments": comments,
    }


def _decorate_evidence(evidence: List[Dict[str, Any]], repo: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ev in evidence or []:
        if not isinstance(ev, dict) or not ev.get("path"):
            continue
        e = dict(ev)
        e.setdefault("snippet", e.get("code_snippet", ""))
        e.setdefault("why_relevant", e.get("why_related", ""))
        e.setdefault("why_related", e.get("why_relevant", ""))
        conf = str(e.get("confidence_type") or "inferred").lower()
        e["confidence_type"] = "verified" if conf == "verified" else "inferred"
        e.setdefault("relationship", e["confidence_type"].upper())
        e.setdefault("matched_keywords", [])
        has_lines = bool(e.get("has_content", True))
        e["url"] = github_blob_url(
            repo["full_name"],
            repo["default_branch"],
            e["path"],
            e.get("start_line") if has_lines else None,
            e.get("end_line") if has_lines else None,
        )
        out.append(e)
    return out


# ---------------------------------------------------------------------------
# Demo bundles
# ---------------------------------------------------------------------------

DEMO_WARNING = "Demo sample (pre-computed): this guide was generated earlier and is shown instantly."


def load_demo_bundle(key: str, extra_warnings: Optional[List[str]] = None) -> AnalysisBundle:
    """Build a bundle from a pre-computed sample in ``sample_data.SAMPLE_ISSUES``."""
    real_key = find_sample_key(key)
    if real_key is None:
        raise PipelineError(f"Unknown demo sample '{key}'.", "invalid_url")
    s = SAMPLE_ISSUES[real_key]
    owner, repo_name, num = s["owner"], s["repo"], int(s["issue_number"])
    rm = dict(s.get("repository_meta") or {})
    rm.setdefault("html_url", s.get("repo_url"))
    repo = _repo_to_dict(rm, owner, repo_name)
    issue = _issue_to_dict(
        {
            "number": num,
            "title": s.get("title"),
            "body": s.get("body"),
            "labels": s.get("labels"),
            "author": s.get("author"),
            "state": s.get("state"),
            "html_url": s.get("issue_url"),
            "comments_count": s.get("comments_count", 0),
            "created_at": s.get("created_at", ""),
        },
        owner,
        repo_name,
        num,
    )
    analysis = IssueAnalysisResult.model_validate(s["analysis"])
    evidence = _decorate_evidence(s.get("verified_evidence") or [], repo)
    keywords = analyzer.extract_keywords(issue["title"], issue["body"], issue["labels"])
    warnings = list(extra_warnings or []) + [DEMO_WARNING]
    return AnalysisBundle(
        issue_key=issue_key(owner, repo_name, num),
        repo=repo,
        issue=issue,
        evidence=evidence,
        keywords=keywords,
        file_tree_size=0,
        tree_truncated=False,
        analysis=analysis,
        mode="demo",
        warnings=warnings,
        elapsed_s=0.0,
        model_name=str(getattr(analysis, "raw_model_name", "") or "pre-computed"),
        cacheable=True,
    )


# ---------------------------------------------------------------------------
# AI step
# ---------------------------------------------------------------------------


def _make_engine(api_key: Optional[str], model: Optional[str]) -> GemmaEngine:
    if model:
        return GemmaEngine(api_key=api_key or "", model_name=model)
    return GemmaEngine(api_key=api_key or "")


def _offline_analysis(
    repo: Dict[str, Any], issue: Dict[str, Any], evidence: List[Dict[str, Any]], readme: str, tree: List[str], reason: str
) -> IssueAnalysisResult:
    engine = _make_engine("", None)
    engine.api_key = ""  # the engine may pick up a key from env; offline must never call the API
    synth = getattr(engine, "_synthesize_grounded_analysis", None)
    if callable(synth):
        return synth(repo_name=repo["full_name"], issue_meta=issue, evidence_list=evidence, reason=reason)
    # Fallback for future engine versions: an engine with no key + demo fallback synthesizes offline
    return engine.analyze_issue(repo["full_name"], issue, readme, tree, evidence, use_demo_fallback=True)


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _live_analysis(
    api_key: str,
    model: Optional[str],
    repo: Dict[str, Any],
    issue: Dict[str, Any],
    evidence: List[Dict[str, Any]],
    readme: str,
    tree: List[str],
    tree_truncated: bool = False,
) -> Tuple[IssueAnalysisResult, str]:
    sem = get_ai_semaphore()
    if not sem.acquire(timeout=AI_QUEUE_TIMEOUT_S):
        raise PipelineError("IssueLens is busy right now - all AI workers are in use.", "busy")
    try:
        engine = _make_engine(api_key, model)
        try:
            kwargs: Dict[str, Any] = {"use_demo_fallback": False}
            if _accepts_kwarg(engine.analyze_issue, "tree_truncated"):
                kwargs["tree_truncated"] = tree_truncated
            result = engine.analyze_issue(repo["full_name"], issue, readme, tree, evidence, **kwargs)
        except InvalidAPIKeyError:
            raise PipelineError("The Gemini API key was rejected by Google.", "ai_auth") from None
        except GemmaQuotaExceededError:
            raise PipelineError("The Gemma 4 API quota or rate limit was reached.", "ai_quota") from None
        except MalformedAIResponseError:
            raise PipelineError("Gemma 4 returned a response IssueLens could not understand.", "ai_error") from None
        except GemmaAPIError:
            raise PipelineError("The Gemma 4 service failed to produce an analysis.", "ai_error") from None
        except PipelineError:
            raise
        except Exception:
            logger.warning("Unexpected AI engine failure", exc_info=True)
            raise PipelineError("The Gemma 4 service failed unexpectedly.", "ai_error") from None
        model_name = str(getattr(result, "raw_model_name", "") or getattr(engine, "model_name", "") or "")
        return result, model_name
    finally:
        sem.release()


def _mode_from_model_name(model_name: str, default: str) -> str:
    """The engine labels canned/offline results via raw_model_name; never call those 'live'."""
    if model_name and model_name == DEMO_SAMPLE_LABEL:
        return "demo"
    if model_name and OFFLINE_SYNTHESIS_LABEL and model_name == OFFLINE_SYNTHESIS_LABEL:
        return "offline"
    return default


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_analysis(
    issue_url: str,
    *,
    gemini_api_key: Optional[str],
    github_token: Optional[str],
    use_demo_fallback: bool = True,
    progress: ProgressFn = None,
    model: Optional[str] = None,
    ai_fallback_offline: bool = True,
) -> AnalysisBundle:
    """Run the full analysis for one issue.

    ``gemini_api_key=None`` -> deterministic offline guide (mode='offline').
    ``ai_fallback_offline`` -> on AI quota/service errors, return an offline guide with a
    warning (marked non-cacheable) instead of failing. Auth errors always raise.
    """
    t0 = time.monotonic()
    _emit(progress, "Reading the issue link…")
    owner, repo_name, number = parse_issue_ref(issue_url)
    key = issue_key(owner, repo_name, number)
    sample_key = find_sample_key(key)

    try:
        bundle = _run_live(
            owner, repo_name, number, key,
            gemini_api_key=gemini_api_key,
            github_token=github_token,
            progress=progress,
            model=model,
            ai_fallback_offline=ai_fallback_offline,
        )
    except PipelineError as exc:
        if exc.kind in ("rate_limited", "network") and use_demo_fallback and sample_key:
            _emit(progress, "GitHub is unavailable - loading the pre-computed demo sample…")
            bundle = load_demo_bundle(
                sample_key,
                extra_warnings=[f"GitHub could not be reached ({exc.user_message}). Showing the demo sample instead."],
            )
            bundle.cacheable = False
        else:
            raise
    except Exception:
        logger.exception("Unexpected pipeline failure for %s", key)
        raise PipelineError("Something unexpected went wrong while analyzing this issue.", "internal") from None

    bundle.elapsed_s = round(time.monotonic() - t0, 2)
    _emit(progress, "Done.")
    return bundle


def _run_live(
    owner: str,
    repo_name: str,
    number: int,
    key: str,
    *,
    gemini_api_key: Optional[str],
    github_token: Optional[str],
    progress: ProgressFn,
    model: Optional[str],
    ai_fallback_offline: bool,
) -> AnalysisBundle:
    warnings: List[str] = []
    client = GitHubClient(token=github_token or None)
    try:
        _emit(progress, f"Loading repository {owner}/{repo_name}…")
        repo_meta = _github_call(client.fetch_repo_metadata, owner, repo_name, what="repository")
        if _is_private(repo_meta):
            # The (server or user) token may be able to read private repositories, but the
            # result would land in the shared cache and be served to anyone with the link.
            raise PipelineError(
                f"{owner}/{repo_name} is a private repository. IssueLens only analyzes public repositories.",
                "not_found",
            )
        repo = _repo_to_dict(repo_meta, owner, repo_name)

        _emit(progress, f"Loading issue #{number}…")
        issue_data = _github_call(client.fetch_issue, owner, repo_name, number, what=f"issue #{number}")
        issue = _issue_to_dict(issue_data, owner, repo_name, number)

        if issue["is_pull_request"]:
            warnings.append("This link points to a pull request, not an issue. The guide treats it like an issue.")
        if not issue["body"].strip():
            warnings.append("The issue has no description, so the guide relies on the title and labels only.")
        if issue["state"].lower() == "closed":
            warnings.append("This issue is closed - it may already be fixed.")

        _emit(progress, "Reading the README…")
        try:
            readme = client.fetch_readme(owner, repo_name) or ""
        except Exception:
            readme = ""

        branch = repo["default_branch"]
        _emit(progress, f"Indexing the file tree on '{branch}'…")
        try:
            tree = client.fetch_file_tree(owner, repo_name, default_branch=branch, max_items=TREE_MAX_ITEMS) or []
        except RateLimitExceededError:
            tree = []
            warnings.append("GitHub rate limit reached while reading the file tree; file suggestions are limited.")
        except Exception:
            tree = []
        truncated_attr = getattr(client, "last_tree_truncated", None)
        tree_truncated = bool(truncated_attr) if truncated_attr is not None else len(tree) >= TREE_MAX_ITEMS
        if tree_truncated:
            warnings.append("This repository is very large; only part of its file tree was searched.")
        if not tree:
            warnings.append("The repository file tree could not be read, so no files could be matched.")

        _emit(progress, "Ranking relevant files…")
        keywords = analyzer.extract_keywords(issue["title"], issue["body"], issue["labels"])
        ranked: List[Dict[str, Any]] = []
        if tree:
            rank_kwargs: Dict[str, Any] = {"top_n": TOP_FILES}
            if _accepts_kwarg(analyzer.rank_relevant_files, "issue_text"):
                # files named in the issue / stack traces are pinned to the top
                rank_kwargs["issue_text"] = f"{issue['title']}\n{issue['body']}"
            ranked = analyzer.rank_relevant_files(tree, keywords, **rank_kwargs)

        _emit(progress, f"Extracting code evidence from {len(ranked)} file(s)…")
        try:
            ev_kwargs: Dict[str, Any] = {}
            if _accepts_kwarg(analyzer.build_repository_evidence, "default_branch"):
                ev_kwargs = {"default_branch": branch, "max_files": TOP_FILES}
            # The analyzer may fetch files from worker threads; GitHubClient is not
            # thread-safe, so give it a fetcher that uses one client per thread.
            fetcher = _ThreadLocalFetcher(github_token)
            try:
                raw_evidence = analyzer.build_repository_evidence(
                    fetcher, owner, repo_name, branch, ranked, keywords, **ev_kwargs
                )
            finally:
                fetcher.close()
        except Exception:
            logger.warning("Evidence extraction failed for %s", key, exc_info=True)
            raw_evidence = []
            warnings.append("Code snippets could not be retrieved; file suggestions are based on paths only.")
        evidence = _decorate_evidence(raw_evidence, repo)
    finally:
        _close(client)

    cacheable = True
    if gemini_api_key:
        _emit(progress, "Asking Gemma 4 for a contributor guide (this can take 10-40 s)…")
        try:
            analysis, model_name = _live_analysis(
                gemini_api_key, model, repo, issue, evidence, readme, tree, tree_truncated
            )
            mode = _mode_from_model_name(model_name, "live")
            if mode != "live":
                cacheable = False
                warnings.append("Gemma 4 did not return a live answer; showing a fallback guide instead.")
        except PipelineError as exc:
            if exc.kind in ("ai_quota", "ai_error", "busy") and ai_fallback_offline:
                _emit(progress, "Gemma 4 unavailable - building an offline guide instead…")
                warnings.append(f"{exc.user_message} Showing an offline guide built from the code evidence instead.")
                analysis = _offline_analysis(repo, issue, evidence, readme, tree, reason="AI service unavailable")
                model_name = str(getattr(analysis, "raw_model_name", "") or "offline (deterministic)")
                mode = "offline"
                cacheable = False
            else:
                raise
    else:
        _emit(progress, "No Gemini key configured - building an offline guide…")
        analysis = _offline_analysis(
            repo, issue, evidence, readme, tree, reason="Offline deterministic mode (no Gemini API key configured)"
        )
        model_name = str(getattr(analysis, "raw_model_name", "") or "offline (deterministic)")
        mode = "offline"

    try:
        if tree_truncated and hasattr(analysis, "tree_truncated"):
            analysis.tree_truncated = True
        if not issue["body"].strip() and hasattr(analysis, "is_empty_issue"):
            analysis.is_empty_issue = True
    except Exception:
        pass

    return AnalysisBundle(
        issue_key=key,
        repo=repo,
        issue=issue,
        evidence=evidence,
        keywords=list(keywords),
        file_tree_size=len(tree),
        tree_truncated=tree_truncated,
        analysis=analysis,
        mode=mode,
        warnings=warnings,
        model_name=model_name,
        cacheable=cacheable,
    )


# ---------------------------------------------------------------------------
# Shared result cache (process-wide, thread-safe, TTL + LRU + single-flight)
# ---------------------------------------------------------------------------


class _Flight:
    """One in-progress computation that concurrent callers for the same key wait on."""

    __slots__ = ("done", "value", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.value: Any = None
        self.error: Optional[BaseException] = None


def _share_error_default(exc: BaseException) -> bool:
    """Errors that may be handed to other callers waiting on the same key.

    Only :class:`PipelineError` is shared, and never ``session_limit`` (that is the
    *leader's* own per-session quota, not a property of the issue). Anything else
    (including Streamlit's stop/rerun control-flow exceptions) makes a waiter retry.
    """
    return isinstance(exc, PipelineError) and exc.kind != "session_limit"


class ResultCache:
    """Thread-safe TTL/LRU cache with per-key single-flight.

    Used instead of ``st.cache_data`` so that (a) live progress can be streamed from
    inside the computation, (b) transient/degraded results are not cached, and
    (c) concurrent requests for the same issue compute it only once: callers that
    arrive while a computation is in flight wait for it and receive its result -
    even a non-cacheable (degraded) one, or its shareable error - instead of each
    recomputing it one after another.
    """

    BUSY_MESSAGE = "This issue is still being analyzed for another visitor. Please try again in a minute."

    def __init__(self, ttl_seconds: float = 3600, max_entries: int = 500) -> None:
        self.ttl = float(ttl_seconds)
        self.max_entries = max(1, int(max_entries))
        self._data: "OrderedDict[str, Tuple[float, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self._inflight: Dict[str, _Flight] = {}
        self.hits = 0
        self.misses = 0
        self.shared = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def _get_locked(self, key: str, now: float) -> Any:
        item = self._data.get(key)
        if item is None:
            return None
        expires, value = item
        if expires < now:
            self._data.pop(key, None)
            return None
        self._data.move_to_end(key)
        return value

    def get(self, key: str) -> Any:
        now = time.monotonic()
        with self._lock:
            return self._get_locked(key, now)

    def set(self, key: str, value: Any) -> None:
        if self.ttl <= 0:
            return
        with self._lock:
            self._data[key] = (time.monotonic() + self.ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def inflight_count(self) -> int:
        with self._lock:
            return len(self._inflight)

    def get_or_compute(
        self, key: str, compute: Callable[[], Any], *, is_cacheable: Callable[[Any], bool] = lambda v: True,
        wait_timeout: float = 180.0, share_error: Callable[[BaseException], bool] = _share_error_default,
    ) -> Tuple[Any, bool]:
        """Return ``(value, served_without_computing)``.

        ``compute`` runs at most once per key at a time. The second item is True for a
        cache hit *and* for a caller that received another caller's in-flight result,
        i.e. whenever this caller did not spend a computation of its own. A waiter that
        gives up after ``wait_timeout`` gets a ``busy`` :class:`PipelineError` instead of
        starting a duplicate computation.
        """
        deadline = time.monotonic() + max(0.0, float(wait_timeout))
        while True:
            with self._lock:
                val = self._get_locked(key, time.monotonic())
                if val is not None:
                    self.hits += 1
                    return val, True
                flight = self._inflight.get(key)
                leader = flight is None
                if leader:
                    flight = _Flight()
                    self._inflight[key] = flight
                    self.misses += 1

            if leader:
                try:
                    val = compute()
                    flight.value = val
                    if val is not None and is_cacheable(val):
                        self.set(key, val)
                    return val, False
                except BaseException as exc:
                    flight.error = exc
                    raise
                finally:
                    with self._lock:
                        if self._inflight.get(key) is flight:
                            del self._inflight[key]
                    flight.done.set()

            remaining = deadline - time.monotonic()
            if remaining <= 0 or not flight.done.wait(remaining):
                raise PipelineError(self.BUSY_MESSAGE, "busy", retry_after_s=60)
            err = flight.error
            if err is None and flight.value is not None:
                with self._lock:
                    self.shared += 1
                return flight.value, True
            if err is not None and share_error(err):
                if isinstance(err, PipelineError):  # fresh instance: never re-raise one object in many threads
                    raise PipelineError(err.user_message, err.kind, hint=err.hint, retry_after_s=err.retry_after_s)
                raise err
            # Leader failed for a reason specific to it (or returned None): try again ourselves.


class GlobalRateLimiter:
    """Process-wide sliding-window limiter (thread-safe).

    The per-session limit resets with every new browser session, so this cap is
    what actually protects the server's Gemini / GitHub quota from abuse.
    """

    def __init__(self, limit: int, window_s: float = 3600.0) -> None:
        self.limit = max(1, int(limit))
        self.window_s = float(window_s)
        self._times: List[float] = []
        self._lock = threading.Lock()

    def try_acquire(self, now: Optional[float] = None) -> Tuple[bool, int]:
        """Record one use if under the limit; return ``(allowed, wait_seconds)``."""
        now = time.time() if now is None else now
        with self._lock:
            allowed, wait = check_quota(self._times, self.limit, self.window_s, now=now)
            if allowed:
                self._times.append(now)
            return allowed, wait


def check_quota(timestamps: List[float], limit: int, window_s: float = 3600.0, now: Optional[float] = None) -> Tuple[bool, int]:
    """Sliding-window limiter. Prunes ``timestamps`` in place; returns ``(allowed, wait_seconds)``."""
    now = time.time() if now is None else now
    cutoff = now - window_s
    timestamps[:] = [t for t in timestamps if t > cutoff]
    if len(timestamps) < max(1, limit):
        return True, 0
    wait = int(timestamps[0] + window_s - now) + 1
    return False, max(1, wait)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

MODE_LABELS = {
    "live": "Live Gemma 4 analysis",
    "demo": "Demo sample (pre-computed)",
    "offline": "Offline deterministic guide (no AI)",
}


def _g(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        val = obj.get(name, default)
    else:
        val = getattr(obj, name, default)
    return default if val is None else val


def _lines(text: Any) -> str:
    return str(text or "").strip()


def bundle_to_markdown(bundle: AnalysisBundle) -> str:
    """Render the analysis as a portable Markdown contributor guide."""
    a = bundle.analysis
    repo, issue = bundle.repo, bundle.issue
    out: List[str] = []
    out.append(f"# {issue.get('title', 'Issue')} ({repo.get('full_name', '')}#{issue.get('number', '')})")
    out.append("")
    out.append(f"- Issue: {issue.get('html_url', '')}")
    out.append(f"- Repository: {repo.get('html_url', '')} (default branch `{repo.get('default_branch', 'main')}`)")
    out.append(f"- Mode: {MODE_LABELS.get(bundle.mode, bundle.mode)}" + (f" - model `{bundle.model_name}`" if bundle.model_name else ""))
    if issue.get("labels"):
        out.append(f"- Labels: {', '.join(issue['labels'])}")
    out.append("")
    for w in bundle.warnings:
        out.append(f"> Note: {w}")
    if bundle.warnings:
        out.append("")

    def section(title: str, body: Any) -> None:
        text = _lines(body)
        if text:
            out.extend([f"## {title}", "", text, ""])

    section("Summary", _g(a, "issue_summary", ""))
    section("Beginner explanation", _g(a, "beginner_explanation", ""))
    section("What is known", _g(a, "what_is_known", ""))
    section("Observed in the code", _g(a, "what_is_observed_in_code", ""))
    hyps = _g(a, "problem_hypotheses", []) or []
    if hyps:
        out.extend(["## Hypotheses (unconfirmed)", ""] + [f"- {h}" for h in hyps] + [""])
    else:
        section("Hypotheses (unconfirmed)", _g(a, "what_is_hypothesis", ""))
    section("What to investigate next", _g(a, "what_to_investigate_next", ""))

    if bundle.evidence:
        out.extend(["## Files & evidence", ""])
        for ev in bundle.evidence:
            rng = ""
            if ev.get("has_content", True) and ev.get("start_line"):
                rng = f" (lines {ev.get('start_line')}-{ev.get('end_line')})"
            out.append(f"### `{ev['path']}`{rng} - {str(ev.get('confidence_type', 'inferred')).upper()}")
            out.append("")
            if ev.get("url"):
                out.append(f"{ev['url']}")
                out.append("")
            if ev.get("why_relevant"):
                out.append(str(ev["why_relevant"]))
                out.append("")
            snip = ev.get("snippet") or ""
            if snip:
                out.extend(["```", str(snip).replace("```", "``​`"), "```", ""])
    rel = _g(a, "relevant_files", []) or []
    if rel:
        out.extend(["## Files suggested by the guide", ""])
        for f in rel:
            out.append(f"- `{_g(f, 'file_path', '')}` [{str(_g(f, 'confidence_type', 'inferred')).upper()}] - {_g(f, 'why_relevant', '')}")
        out.append("")

    inv = _g(a, "investigation_steps", []) or []
    if inv:
        out.extend(["## Investigation steps", ""])
        for i, s in enumerate(inv, 1):
            out.append(f"{_g(s, 'step_number', i)}. **{_g(s, 'action', '')}** - {_g(s, 'details', '')}")
        out.append("")
    plan = _g(a, "implementation_plan", []) or []
    if plan:
        out.extend(["## Implementation roadmap", ""])
        for i, s in enumerate(plan, 1):
            out.append(f"{_g(s, 'step_number', i)}. `{_g(s, 'target_file', '')}` - {_g(s, 'description', '')}")
            summ = _g(s, "code_change_summary", "")
            if summ:
                out.append(f"   - {summ}")
        out.append("")
    tests = _g(a, "suggested_tests", []) or []
    if tests:
        out.extend(["## Suggested tests", ""])
        for i, t in enumerate(tests, 1):
            out.append(f"{i}. **{_g(t, 'expected_behavior', '') or _g(t, 'scenario', '')}**")
            for label, attr in (("Input", "input_scenario"), ("Expected", "expected_output"), ("Location", "test_location")):
                v = _g(t, attr, "")
                if v:
                    out.append(f"   - {label}: {v}")
        out.append("")
    checklist = _g(a, "contribution_checklist", []) or []
    if checklist:
        out.extend(["## Pull request checklist", ""])
        for c in checklist:
            det = _g(c, "details", "")
            out.append(f"- [ ] [{_g(c, 'category', '')}] {_g(c, 'task', '')}" + (f" - {det}" if det else ""))
        out.append("")
    section("Confidence & limitations", _g(a, "confidence_and_limitations", ""))
    out.append("---")
    out.append("Generated by IssueLens. AI output can be wrong - verify against the code before opening a PR.")
    return "\n".join(out) + "\n"


def bundle_to_json(bundle: AnalysisBundle) -> str:
    return json.dumps(bundle.to_dict(), indent=2, ensure_ascii=False, default=str)
