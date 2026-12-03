"""IssueLens - Streamlit UI.

Turns a GitHub issue link into a beginner-friendly contributor guide.
All analysis logic lives in ``pipeline.py`` (which uses ``github_client``,
``analyzer`` and ``ai_engine``); this file only renders.

Security notes
- Server secrets are read via ``config`` and are NEVER sent to the browser
  (the optional "your own key" fields always start empty).
- No dynamic value is ever rendered with ``unsafe_allow_html``; the only raw
  HTML is the static CSS below. Dynamic text goes through native components,
  with Markdown special characters escaped where the text is user-controlled.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlencode

import streamlit as st

import config
import pipeline
from pipeline import AnalysisBundle, PipelineError
from sample_data import SAMPLE_ISSUES

logger = logging.getLogger("issuelens.app")

st.set_page_config(
    page_title="IssueLens · GitHub issue onboarding",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "Report a bug": f"{config.REPO_URL}/issues",
        "About": "IssueLens turns a GitHub issue into a step-by-step contributor guide.",
    },
)

SETTINGS = config.load_settings()
pipeline.set_ai_concurrency(SETTINGS.max_concurrent_ai_calls)

# ---------------------------------------------------------------------------
# Static styling (no dynamic values are ever interpolated here)
# ---------------------------------------------------------------------------

_STATIC_CSS = """
<style>
:root { --il-border: rgba(139,148,158,.35); --il-muted: #8b949e; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }
h1, h2, h3 { letter-spacing: -0.01em; }
div[data-testid="stCodeBlock"] pre, code { font-size: 0.85rem; }
div[data-testid="stTabs"] button p { font-size: 0.95rem; }
.il-footer { color: var(--il-muted); font-size: 0.8rem; text-align: center; margin-top: 2.5rem; }
@media (max-width: 640px) {
  .block-container { padding-left: 0.8rem; padding-right: 0.8rem; padding-top: 1rem; }
  h1 { font-size: 1.6rem !important; }
}
</style>
"""
st.markdown(_STATIC_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#+!|~$>-])")


def md_escape(value: Any, max_len: int = 2000) -> str:
    """Escape Markdown/HTML control characters so untrusted text renders literally."""
    text = "" if value is None else str(value)
    if len(text) > max_len:
        text = text[:max_len] + "…"
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = _MD_SPECIAL.sub(r"\\\1", text)
    return text.replace("\n", " ")


def code_span(value: Any, max_len: int = 200) -> str:
    """Inline code: Markdown/HTML are not interpreted inside backticks, so only strip backticks."""
    text = ("" if value is None else str(value)).replace("`", "'").replace("\n", " ")
    if len(text) > max_len:
        text = text[:max_len] + "…"
    return f"`{text}`" if text.strip() else ""


_ZWSP = "\u200b"  # invisible; breaks Markdown link/image syntax without changing what users read
_MD_INLINE_LINK = re.compile(r"\]\(([ \t]*\n?[ \t]*<?)([^\s)>]{0,2048})")
_MD_IMAGE = re.compile(r"!\[")
_MD_LINK_DEF = re.compile(r"(?m)^([ \t]{0,3})\[(?=[^\]\n]{1,999}\]:)")
_BARE_URL = re.compile(r"(?i)\b(https?|ftp)://(?!github\.com/)")
_BARE_WWW = re.compile(r"(?i)(?<![/\w.])www\.")


def _neutralize_links(text: str) -> str:
    """Make untrusted Markdown unable to show images or link anywhere but github.com.

    Model output can be steered by the (attacker-written) issue text, so a prompt
    injection could otherwise plant phishing links or tracking images (which every
    viewer's browser would load). Applied to the whole string, code included:
    backtick-aware splitting is easy to desynchronize from the real Markdown parser.
    """
    def link(m: "re.Match[str]") -> str:
        if pipeline.is_safe_github_url(m.group(2)):
            return m.group(0)
        return "]" + _ZWSP + "(" + m.group(1) + m.group(2)

    text = _MD_INLINE_LINK.sub(link, text)
    text = _MD_IMAGE.sub("!" + _ZWSP + "[", text)
    text = _MD_LINK_DEF.sub(lambda m: m.group(1) + _ZWSP + "[", text)
    text = _BARE_URL.sub(lambda m: m.group(1) + ":" + _ZWSP + "//", text)
    return _BARE_WWW.sub("www" + _ZWSP + ".", text)


def ai_text(value: Any, max_len: int = 8000) -> str:
    """AI text keeps its Markdown (lists, `code`) but raw HTML, images and non-GitHub links are neutralized."""
    text = "" if value is None else str(value)
    if len(text) > max_len:
        text = text[:max_len] + "…"
    text = _neutralize_links(text)
    # Neutralize angle brackets outside inline/fenced code (inside code they are shown literally anyway).
    parts = re.split(r"(`+[^`]*`+)", text)
    return "".join(p if p.startswith("`") else p.replace("<", "&lt;").replace(">", "&gt;") for p in parts)


def safe_url(url: Any) -> Optional[str]:
    return url if pipeline.is_safe_github_url(url) else None


def field(obj: Any, name: str, default: Any = None) -> Any:
    """Defensive accessor for pydantic models, dataclasses and dicts."""
    try:
        val = obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)
    except Exception:
        return default
    return default if val is None else val


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


_EXT_LANG = {
    ".py": "python", ".js": "javascript", ".jsx": "jsx", ".ts": "typescript", ".tsx": "tsx",
    ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin", ".scala": "scala",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp", ".cs": "csharp",
    ".rb": "ruby", ".php": "php", ".swift": "swift", ".sh": "bash", ".bash": "bash",
    ".yml": "yaml", ".yaml": "yaml", ".json": "json", ".toml": "toml", ".sql": "sql",
    ".html": "html", ".css": "css", ".md": "markdown", ".rst": "text",
}


def lang_for(path: str) -> str:
    _, ext = os.path.splitext(str(path or "").lower())
    return _EXT_LANG.get(ext, "text")


def _fingerprint(secret: Optional[str]) -> str:
    return pipeline.key_fingerprint(secret)


def _session_list(name: str) -> List[float]:
    if name not in st.session_state or not isinstance(st.session_state[name], list):
        st.session_state[name] = []
    return st.session_state[name]


# ---------------------------------------------------------------------------
# Shared (process-wide) resources
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_result_cache(ttl_seconds: int, max_entries: int = 500) -> pipeline.ResultCache:
    """One shared TTL/LRU cache for all users: popular issues are analyzed once."""
    return pipeline.ResultCache(ttl_seconds=ttl_seconds, max_entries=max_entries)


@st.cache_resource(show_spinner=False)
def get_global_limiter(limit: int) -> pipeline.GlobalRateLimiter:
    """Process-wide hourly cap on fresh analyses that use the server keys."""
    return pipeline.GlobalRateLimiter(limit=limit, window_s=3600.0)


class _RateStatusBoard:
    """Non-blocking GitHub quota lookup for the sidebar.

    The sidebar is rendered on *every* rerun of *every* session, so it must never
    wait on the network: a slow or unreachable GitHub (timeouts + retries) would
    otherwise freeze page loads. Values are refreshed in a background thread at
    most once per ``max_age_s`` per token; the sidebar shows the last known value.
    """

    def __init__(self, max_age_s: float = 60.0, max_tokens: int = 64) -> None:
        self.max_age_s = max_age_s
        self.max_tokens = max_tokens
        self._lock = threading.Lock()
        self._data: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._refreshing: set = set()

    def get(self, token_fp: str, token: Optional[str]) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._data.get(token_fp)
            stale = entry is None or now - entry[0] > self.max_age_s
            start = stale and token_fp not in self._refreshing
            if start:
                self._refreshing.add(token_fp)
        if start:
            if config.IS_BROWSER:
                # Pyodide has no threads; a quick synchronous call is fine there because
                # each visitor runs their own copy of the app.
                self._refresh(token_fp, token)
                with self._lock:
                    entry = self._data.get(token_fp)
            else:
                threading.Thread(target=self._refresh, args=(token_fp, token), daemon=True,
                                 name="issuelens-rate-status").start()
        return dict(entry[1]) if entry else {}

    def _refresh(self, token_fp: str, token: Optional[str]) -> None:
        status: Dict[str, Any] = {}
        try:
            from github_client import GitHubClient

            with GitHubClient(token=token or None, timeout=5, max_attempts=1) as client:
                status = dict(client.get_rate_limit_status())
        except Exception:
            status = {}
        finally:
            with self._lock:
                self._refreshing.discard(token_fp)
                self._data[token_fp] = (time.monotonic(), status)
                while len(self._data) > self.max_tokens:  # user tokens: keep the board bounded
                    self._data.pop(next(iter(self._data)))


@st.cache_resource(show_spinner=False)
def get_rate_board() -> _RateStatusBoard:
    return _RateStatusBoard()


def github_rate_status(token_fp: str, token: Optional[str]) -> Dict[str, Any]:
    """GitHub quota for the sidebar (last known value; never blocks the page)."""
    return get_rate_board().get(token_fp, token)


def resolve_keys() -> Tuple[Optional[str], str, Optional[str]]:
    """Return ``(gemini_key, key_source, github_token)``. Sources: user | server | none."""
    gemini, source = SETTINGS.gemini_api_key, ("server" if SETTINGS.gemini_api_key else "none")
    token = SETTINGS.github_token
    if SETTINGS.allow_user_keys:
        user_gemini = (st.session_state.get("user_gemini_key") or "").strip()
        user_token = (st.session_state.get("user_github_token") or "").strip()
        if user_gemini:
            gemini, source = user_gemini, "user"
        if user_token:
            token = user_token
    return gemini, source, token


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


def show_error(err: PipelineError) -> None:
    st.error(md_escape(err.user_message, 600), icon="⚠️")
    if err.hint:
        st.caption(md_escape(err.hint, 400))


def set_share_params(bundle: AnalysisBundle) -> None:
    try:
        params = {"issue": bundle.issue.get("html_url") or bundle.issue_key}
        if bundle.mode == "demo":
            params["demo"] = "1"
        current = {k: st.query_params.get(k) for k in ("issue", "demo")}
        if {k: v for k, v in current.items() if v} != params:
            st.query_params.clear()
            st.query_params.update(params)
    except Exception:
        logger.debug("could not set query params", exc_info=True)


def load_demo(key: str) -> None:
    try:
        bundle = pipeline.load_demo_bundle(key)
    except PipelineError as err:
        show_error(err)
        return
    st.session_state["bundle"] = bundle
    st.session_state["from_cache"] = False
    st.session_state.pop("last_error", None)
    set_share_params(bundle)


_REFUNDED_ERROR_KINDS = frozenset({"network", "rate_limited", "github_error", "busy", "internal", "ai_error", "ai_quota"})


def run_analysis(raw_input: str) -> None:
    """Analyze an issue with shared caching, per-session limits and live progress."""
    st.session_state.pop("last_error", None)
    try:
        key = pipeline.normalize_issue_input(raw_input)
    except PipelineError as err:
        st.session_state["last_error"] = err
        return

    gemini_key, key_source, github_token = resolve_keys()
    model = SETTINGS.gemma_model or "default"
    key_part = "server" if key_source == "server" else (f"user:{_fingerprint(gemini_key)}" if key_source == "user" else "offline")
    cache_key = f"{key}|{model}|{key_part}"
    cache = get_result_cache(SETTINGS.cache_ttl_seconds)
    timestamps = _session_list("analysis_times")
    limit = SETTINGS.max_analyses_per_session_per_hour
    uses_server_keys = key_source == "server" or (
        bool(SETTINGS.github_token) and github_token == SETTINGS.github_token
    )

    # A rerun/stop request (user clicks something, closes the tab) is delivered as a
    # BaseException from the next st.* call - here, the progress update inside the
    # pipeline. Letting it escape would abort a computation that other sessions may be
    # waiting on, after the AI quota was already spent. Defer it until we are done.
    deferred_control: List[BaseException] = []

    with st.status(f"Analyzing {key}…", expanded=False) as status:

        def progress(msg: str) -> None:
            if deferred_control:
                return
            try:
                status.update(label=md_escape(msg, 200))
            except Exception:
                raise
            except BaseException as exc:  # Streamlit StopException / RerunException
                deferred_control.append(exc)

        def compute() -> AnalysisBundle:
            allowed, wait = pipeline.check_quota(timestamps, limit)
            if not allowed:
                mins = max(1, round(wait / 60))
                raise PipelineError(
                    f"You've reached the limit of {limit} new analyses per hour. "
                    f"Please try again in about {mins} minute{'s' if mins != 1 else ''}.",
                    "session_limit",
                    retry_after_s=wait,
                )
            # New sessions are free to open, so also cap fresh analyses that spend the
            # server's own Gemini / GitHub quota across the whole process.
            if uses_server_keys:
                ok, gwait = get_global_limiter(SETTINGS.max_analyses_per_hour).try_acquire()
                if not ok:
                    gmins = max(1, round(gwait / 60))
                    raise PipelineError(
                        "IssueLens has reached its hourly limit of new analyses. "
                        f"Please try again in about {gmins} minute{'s' if gmins != 1 else ''}, "
                        "or add your own Gemini key and GitHub token in the sidebar.",
                        "busy",
                        retry_after_s=gwait,
                    )
            stamp = time.time()
            timestamps.append(stamp)
            try:
                return pipeline.run_analysis(
                    key,
                    gemini_api_key=gemini_key,
                    github_token=github_token,
                    use_demo_fallback=True,
                    progress=progress,
                    model=SETTINGS.gemma_model,
                )
            except PipelineError as err:
                # Our own outage (GitHub down/rate-limited, AI busy, bug) must not use up the
                # visitor's hourly allowance; bad input (not found, invalid key) still counts.
                if err.kind in _REFUNDED_ERROR_KINDS and stamp in timestamps:
                    timestamps.remove(stamp)
                raise

        try:
            bundle, hit = cache.get_or_compute(cache_key, compute, is_cacheable=lambda b: bool(getattr(b, "cacheable", True)))
        except PipelineError as err:
            status.update(label="Analysis failed", state="error")
            st.session_state["last_error"] = err
            bundle = None
        except Exception:
            logger.exception("Unexpected failure while analyzing %s", key)
            status.update(label="Analysis failed", state="error")
            st.session_state["last_error"] = PipelineError(
                "Something unexpected went wrong while analyzing this issue.", "internal"
            )
            bundle = None
        else:
            status.update(
                label=("Loaded from shared cache ⚡" if hit else f"Analysis ready in {bundle.elapsed_s:.1f}s"),
                state="complete",
            )

    if bundle is not None:
        st.session_state["bundle"] = bundle
        st.session_state["from_cache"] = hit
        set_share_params(bundle)
    if deferred_control:  # honour the rerun/stop now that the (shared) result is stored
        raise deferred_control[0]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_usage(slot: Any) -> None:
    timestamps = _session_list("analysis_times")
    pipeline.check_quota(timestamps, SETTINGS.max_analyses_per_session_per_hour)
    left = max(0, SETTINGS.max_analyses_per_session_per_hour - len(timestamps))
    slot.caption(f"New analyses left this hour: **{left}/{SETTINGS.max_analyses_per_session_per_hour}**")


def render_sidebar() -> Any:
    """Render the sidebar; returns the placeholder for the usage counter."""
    with st.sidebar:
        st.markdown("### ⚙️ Engine")
        if SETTINGS.has_server_gemini_key:
            st.success("Gemma 4: server key configured ✓", icon="🤖")
        elif config.IS_BROWSER:
            st.info("Gemma 4: add your own Gemini key below for AI guides (offline mode until then)", icon="🧮")
        else:
            st.warning("Gemma 4: not configured — offline mode", icon="🧮")
        if SETTINGS.has_server_github_token:
            st.success("GitHub: server token configured ✓", icon="🐙")
        else:
            st.info("GitHub: anonymous (60 requests/hour)", icon="🐙")

        if SETTINGS.allow_user_keys:
            with st.expander("Use your own keys (optional)", expanded=config.IS_BROWSER):
                st.text_input(
                    "Gemini API key",
                    key="user_gemini_key",
                    type="password",
                    max_chars=256,
                    placeholder=("Optional — stays in this browser tab" if config.IS_BROWSER
                                 else "Leave empty to use the server setting"),
                    help="Get one at aistudio.google.com. Used only for this browser session.",
                )
                st.text_input(
                    "GitHub token",
                    key="user_github_token",
                    type="password",
                    max_chars=256,
                    placeholder=("Optional — stays in this browser tab" if config.IS_BROWSER
                                 else "Leave empty to use the server setting"),
                    help="A classic or fine-grained token with no scopes is enough for public repos.",
                )
                st.caption("🔒 Keys stay in this session's memory only. They are never stored, logged or shared.")
            _, source, _ = resolve_keys()
            if source == "user":
                st.caption("Using **your** Gemini key for this session.")

        st.markdown("### 📊 Usage")
        # Filled in by render_usage() at the end of the run, so the count includes
        # an analysis started further down in this same run.
        usage_slot = st.empty()
        st.caption("Cached issues and demo samples don't count.")

        _, _, token = resolve_keys()
        status = github_rate_status(_fingerprint(token), token)
        if status:
            st.caption(
                f"GitHub API quota: {md_escape(status.get('remaining', '?'))}/{md_escape(status.get('limit', '?'))} "
                f"(resets {md_escape(status.get('reset_time', 'unknown'))})"
            )
        else:
            st.caption("GitHub API quota: checking…")
    return usage_slot


# ---------------------------------------------------------------------------
# Result rendering
# ---------------------------------------------------------------------------

_MODE_BADGES = {
    "live": ("Live Gemma 4", "green", "🤖"),
    "demo": ("Demo sample (pre-computed)", "violet", "📌"),
    "offline": ("Offline deterministic", "orange", "🧮"),
}


def _bullets(title: str, value: Any, empty: str = "Not provided for this issue.") -> None:
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if isinstance(value, (list, tuple)):
            items = [v for v in value if str(v or "").strip()]
            if items:
                st.markdown("\n".join(f"- {ai_text(v, 1500)}" for v in items))
            else:
                st.caption(empty)
        elif str(value or "").strip():
            st.markdown(ai_text(value))
        else:
            st.caption(empty)


def share_url(bundle: AnalysisBundle) -> str:
    params = {"issue": bundle.issue.get("html_url") or bundle.issue_key}
    if bundle.mode == "demo":
        params["demo"] = "1"
    query = urlencode(params, quote_via=quote)
    base = ""
    try:
        url = getattr(st.context, "url", None)
        if url:
            base = str(url).split("?", 1)[0].split("#", 1)[0]
    except Exception:
        base = ""
    return f"{base}?{query}" if base else f"?{query}"


def render_header(bundle: AnalysisBundle) -> None:
    issue, repo = bundle.issue, bundle.repo
    with st.container(border=True):
        label, color, icon = _MODE_BADGES.get(bundle.mode, (bundle.mode, "gray", "ℹ️"))
        with st.container(horizontal=True, gap="small"):
            st.badge(label, icon=icon, color=color)
            if st.session_state.get("from_cache"):
                st.badge("Served from shared cache", icon="⚡", color="gray")
            state = str(issue.get("state", "open")).lower()
            st.badge(md_escape(state.capitalize(), 20), color="green" if state == "open" else "gray")
            for lbl in as_list(issue.get("labels"))[:8]:
                st.badge(md_escape(lbl, 40), color="blue")

        st.subheader(md_escape(issue.get("title", "Untitled issue"), 300), anchor=False)
        st.caption(
            f"{md_escape(repo.get('full_name', ''))} · #{_to_int(issue.get('number'))} · "
            f"opened by @{md_escape(issue.get('author', 'unknown'), 60)} · "
            f"{_to_int(issue.get('comments_count'))} comment{'' if _to_int(issue.get('comments_count')) == 1 else 's'} · "
            f"⭐ {_to_int(repo.get('stars')):,} · {md_escape(repo.get('language', ''), 40)}"
        )
        with st.container(horizontal=True, gap="small"):
            issue_url = safe_url(issue.get("html_url"))
            if issue_url:
                st.link_button("Open issue on GitHub", issue_url, icon="↗️")
            repo_url = safe_url(repo.get("html_url"))
            if repo_url:
                st.link_button("Repository", repo_url, icon="📁")
        with st.expander("🔗 Copy share link"):
            st.code(share_url(bundle), language="text")
            st.caption("Anyone with this link sees the same analysis (served from the shared cache when available).")

    for w in bundle.warnings:
        st.warning(md_escape(w, 500), icon="⚠️")

    if bundle.model_name:
        st.caption(f"🧠 Model: **{md_escape(bundle.model_name, 120)}**")
    cols = st.columns(4)
    cols[0].metric("Files indexed", f"{bundle.file_tree_size:,}" if bundle.file_tree_size else "—")
    cols[1].metric("Evidence files", len(bundle.evidence))
    cols[2].metric("Analysis time", f"{bundle.elapsed_s:.1f}s" if bundle.elapsed_s else "instant")
    cols[3].metric("Engine", {"live": "Gemma 4", "demo": "Pre-computed", "offline": "Offline"}.get(bundle.mode, "—"))


def render_overview(bundle: AnalysisBundle) -> None:
    a = bundle.analysis
    summary = field(a, "issue_summary", "")
    if str(summary).strip():
        st.markdown("#### Summary")
        st.markdown(ai_text(summary))
    explanation = field(a, "beginner_explanation", "")
    if str(explanation).strip():
        st.markdown("#### In plain words")
        st.info(ai_text(explanation), icon="🧑‍🎓")
    if not str(summary).strip() and not str(explanation).strip():
        st.info("The guide has no summary for this issue. Check the other tabs for files and steps.")

    c1, c2 = st.columns(2)
    with c1:
        _bullets("✅ What is known", field(a, "what_is_known", ""))
        hyps = as_list(field(a, "problem_hypotheses", []))
        _bullets("💡 Hypotheses (unconfirmed)", hyps if hyps else field(a, "what_is_hypothesis", ""))
    with c2:
        _bullets("🔍 Observed in the code", field(a, "what_is_observed_in_code", ""))
        _bullets("🧭 What to investigate next", field(a, "what_to_investigate_next", ""))

    if bundle.keywords:
        st.caption("Search keywords: " + ", ".join(code_span(k, 60) for k in bundle.keywords[:15]))


def render_files(bundle: AnalysisBundle) -> None:
    if not bundle.evidence:
        st.info("No repository files matched this issue's keywords. Try the Roadmap tab, or browse the repository directly.")
    for ev in bundle.evidence:
        path = str(ev.get("path", ""))
        conf = str(ev.get("confidence_type", "inferred")).lower()
        with st.container(border=True):
            with st.container(horizontal=True, gap="small", vertical_alignment="center"):
                st.badge("Verified" if conf == "verified" else "Inferred",
                         color="green" if conf == "verified" else "violet",
                         icon="✅" if conf == "verified" else "🔮")
                if ev.get("explicit_mention"):
                    st.badge("Named in the issue", icon="📌", color="blue")
                st.markdown(f"**{md_escape(path, 300)}**")
            why = ev.get("why_relevant") or ev.get("why_related")
            if why:
                st.caption(md_escape(why, 500))
            verified_kw = [str(k) for k in as_list(ev.get("verified_keywords")) if str(k).strip()][:6]
            match_lines = [_to_int(n) for n in as_list(ev.get("match_lines")) if _to_int(n) > 0][:8]
            if verified_kw or match_lines:
                parts = []
                if verified_kw:
                    parts.append("found " + ", ".join(code_span(k, 60) for k in verified_kw))
                if match_lines:
                    parts.append("on line" + ("s " if len(match_lines) > 1 else " ") + ", ".join(map(str, match_lines)))
                st.caption("🔎 " + " ".join(parts))
            if ev.get("fetch_error"):
                st.caption("⚠️ The file's content could not be fetched, so this match is based on its path only.")
            has_lines = bool(ev.get("has_content", True))
            start, end = ev.get("start_line"), ev.get("end_line")
            url = safe_url(ev.get("url"))
            if url:
                s_line, e_line = _to_int(start), _to_int(end)
                lbl = f"View on GitHub (lines {s_line}–{e_line})" if has_lines and s_line and e_line else "View on GitHub"
                st.link_button(lbl, url, icon="↗️")
            snippet = ev.get("snippet") or ev.get("code_snippet") or ""
            if snippet:
                st.code(str(snippet)[:12000], language=lang_for(path))

    evidence_paths = {str(e.get("path", "")) for e in bundle.evidence}
    extra = [f for f in as_list(field(bundle.analysis, "relevant_files", [])) if str(field(f, "file_path", "")) not in evidence_paths]
    extra = [f for f in extra if str(field(f, "file_path", "")).strip()]
    if extra:
        st.markdown("#### Other files mentioned by the guide")
        st.caption("These were suggested by the guide but have no retrieved code snippet — double-check that they exist.")
        for f in extra:
            conf = str(field(f, "confidence_type", "inferred")).upper()
            st.markdown(
                f"- {code_span(field(f, 'file_path', ''))} · {md_escape(conf, 12)} — "
                f"{md_escape(field(f, 'why_relevant', ''), 400)}"
            )


def render_roadmap(bundle: AnalysisBundle) -> None:
    a = bundle.analysis
    inv = as_list(field(a, "investigation_steps", []))
    plan = as_list(field(a, "implementation_plan", []))
    if not inv and not plan:
        st.info("The guide has no step-by-step roadmap for this issue. Start with the files in the Files & Evidence tab.")
        return
    if inv:
        st.markdown("#### 1 · Investigate")
        for i, s in enumerate(inv, 1):
            with st.container(border=True):
                st.markdown(f"**Step {_to_int(field(s, 'step_number', i), i)} — {ai_text(field(s, 'action', ''), 300)}**")
                details = field(s, "details", "")
                if details:
                    st.markdown(ai_text(details))
    if plan:
        st.markdown("#### 2 · Implement")
        for i, s in enumerate(plan, 1):
            with st.container(border=True):
                target = str(field(s, "target_file", "") or "")
                st.markdown(f"**Step {_to_int(field(s, 'step_number', i), i)}** — {ai_text(field(s, 'description', ''), 600)}")
                if target:
                    st.caption(f"File: {md_escape(target, 200)}")
                summary = field(s, "code_change_summary", "")
                if summary:
                    st.markdown(ai_text(summary))


def render_tests(bundle: AnalysisBundle) -> None:
    a = bundle.analysis
    tests = as_list(field(a, "suggested_tests", []))
    to_run = [str(t) for t in as_list(field(a, "tests_to_run", [])) if str(t).strip()]
    if not tests and not to_run:
        st.info("No test suggestions were produced. Look for an existing tests/ folder in the repository and mirror its style.")
        return
    for i, t in enumerate(tests, 1):
        with st.container(border=True):
            title = field(t, "expected_behavior", "") or field(t, "scenario", "") or f"Test {i}"
            st.markdown(f"**{i}. {ai_text(title, 400)}**")
            for label, attr in (("Input / setup", "input_scenario"), ("Expected result", "expected_output")):
                val = field(t, attr, "")
                if val:
                    st.markdown(f"*{label}:* {ai_text(val, 1500)}")
            loc = field(t, "test_location", "") or field(t, "test_location_note", "")
            if loc:
                st.caption(f"Location: {md_escape(loc, 300)}")
    if to_run:
        st.markdown("#### Commands to run locally")
        st.caption("⚠️ Suggested by AI from public issue text, which anyone can write. Read every command before running it.")
        st.code("\n".join(to_run[:20]), language="bash")


def _check_changed(store_key: str, widget_key: str) -> None:
    store = st.session_state.setdefault("checklists", {})
    store[store_key] = {**store.get(store_key, {}), widget_key: bool(st.session_state.get(widget_key))}


def render_checklist(bundle: AnalysisBundle) -> None:
    items = as_list(field(bundle.analysis, "contribution_checklist", []))
    if not items:
        st.info("No checklist was produced. A good default: read CONTRIBUTING.md, add a test, run the suite, and link the issue in your PR.")
        return
    store_key = hashlib.sha256(bundle.issue_key.encode()).hexdigest()[:10]
    saved = st.session_state.setdefault("checklists", {}).get(store_key, {})
    groups: Dict[str, List[Tuple[int, Any]]] = {}
    for idx, item in enumerate(items):
        groups.setdefault(str(field(item, "category", "General") or "General"), []).append((idx, item))

    done = sum(1 for idx in range(len(items)) if saved.get(f"chk_{store_key}_{idx}"))
    st.progress(done / len(items), text=f"{done} of {len(items)} done")
    for category, entries in groups.items():
        st.markdown(f"**{md_escape(category, 80)}**")
        for idx, item in entries:
            wkey = f"chk_{store_key}_{idx}"
            task = md_escape(field(item, "task", "") or "Task", 200)
            details = str(field(item, "details", "") or "")
            st.checkbox(
                task,
                value=bool(saved.get(wkey, False)),
                key=wkey,
                help=ai_text(details, 500) or None,
                on_change=_check_changed,
                args=(store_key, wkey),
            )


def _export_name(bundle: AnalysisBundle, ext: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", bundle.issue_key.replace("#", "-"))
    return f"issuelens-{base}.{ext}"


def render_export(bundle: AnalysisBundle) -> None:
    st.markdown("Download the full guide to keep it next to your code or paste it into a PR description.")
    md = pipeline.bundle_to_markdown(bundle)
    # Deferred data (built only when clicked) keeps the files out of every session's
    # media store on every rerun; on_click="ignore" avoids a full rerun per download.
    with st.container(horizontal=True, gap="small"):
        st.download_button(
            "⬇️ Markdown guide", lambda: md, file_name=_export_name(bundle, "md"), mime="text/markdown",
            key="dl_md", on_click="ignore",
        )
        st.download_button(
            "⬇️ JSON data", lambda: pipeline.bundle_to_json(bundle), file_name=_export_name(bundle, "json"),
            mime="application/json", key="dl_json", on_click="ignore",
        )
    with st.expander("Preview Markdown"):
        st.code(md[:20000], language="markdown")


def render_about(bundle: AnalysisBundle) -> None:
    mode_text = {
        "live": f"This guide was written by **Gemma 4** (`{md_escape(bundle.model_name, 80)}`) from the issue text and the code snippets shown in *Files & Evidence*.",
        "demo": "This is a **pre-computed demo sample**: it was generated earlier and is shown instantly without calling GitHub or the AI model.",
        "offline": "This is an **offline deterministic guide**: no AI model was used. It is assembled from the issue text and the matched code evidence only.",
    }.get(bundle.mode, "")
    st.markdown(mode_text)
    st.markdown(
        "**How it works**\n\n"
        "1. Fetch the issue, README and file tree from the public GitHub API (default branch).\n"
        "2. Extract keywords and rank files deterministically by path and content matches.\n"
        "3. Pull short, line-numbered snippets as evidence (*Verified* = keyword found in the code, "
        "*Inferred* = matched by path only).\n"
        "4. Ask Gemma 4 for a structured guide grounded in that evidence (or build one offline)."
    )
    limits = field(bundle.analysis, "confidence_and_limitations", "")
    if str(limits).strip():
        st.markdown("**Confidence & limitations**")
        st.markdown(ai_text(limits))
    st.caption("AI output can be wrong. Always verify file paths and behavior against the actual code before opening a PR.")


def render_result(bundle: AnalysisBundle) -> None:
    render_header(bundle)
    tabs = st.tabs(["📋 Overview", "📂 Files & Evidence", "🗺️ Roadmap", "🧪 Tests", "✅ PR Checklist", "⬇️ Export", "ℹ️ About"])
    renderers = (render_overview, render_files, render_roadmap, render_tests, render_checklist, render_export, render_about)
    for tab, fn in zip(tabs, renderers):
        with tab:
            try:
                fn(bundle)
            except Exception as exc:  # one broken section must not take down the page
                logger.warning("render failed in %s", fn.__name__, exc_info=True)
                st.warning("This section could not be displayed for this issue.")
                if SETTINGS.debug:
                    st.exception(exc)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def render_footer() -> None:
    st.divider()
    st.caption(
        f"IssueLens v{config.APP_VERSION} · [Source on GitHub]({config.REPO_URL}) · "
        f"[Report a problem]({config.REPO_URL}/issues) · MIT License"
    )
    if config.IS_BROWSER:
        st.caption(
            "🔒 Privacy: this version runs entirely in your browser. It talks directly to GitHub (and to Google's "
            "Gemini API only if you add your own key); no IssueLens server sees your data or keys."
        )
    else:
        st.caption(
            "🔒 Privacy: IssueLens only reads public GitHub data. API keys you enter are kept in your session's "
            "memory and are never stored or logged. Finished analyses of public issues are cached for "
            f"{max(1, SETTINGS.cache_ttl_seconds // 60)} minutes and shared so repeat visits are instant."
        )


def _select_demo(key: str) -> None:
    """Chip callback (runs before the script, so the input box can be updated)."""
    sample = SAMPLE_ISSUES.get(key) or {}
    st.session_state["issue_input"] = str(sample.get("issue_url") or key)
    st.session_state["pending_demo"] = key


def take_query_action() -> Optional[Tuple[str, str]]:
    """Once per session, turn ``?issue=<url|owner/repo#n>`` (``&demo=1``) into an action.

    Must run before the input widget is created so the box can be prefilled.
    """
    if st.session_state.get("query_checked"):
        return None
    st.session_state["query_checked"] = True
    try:
        issue_param = str(st.query_params.get("issue") or "").strip()[:500]
        demo_param = str(st.query_params.get("demo") or "").strip()
    except Exception:
        return None
    if not issue_param:
        return None
    st.session_state["issue_input"] = issue_param
    if demo_param == "1":
        try:
            key = pipeline.normalize_issue_input(issue_param)
        except PipelineError:
            key = ""
        sample = pipeline.find_sample_key(key) if key else None
        if sample:
            return ("demo", sample)
    return ("run", issue_param)


def main() -> None:
    query_action = take_query_action()
    usage_slot = render_sidebar()

    st.title("🔎 IssueLens")
    st.markdown("Paste a GitHub issue and get a **beginner-friendly contributor guide**: what the issue means, "
                "which files matter, a step-by-step roadmap, tests to write and a PR checklist.")

    with st.form("analyze_form", clear_on_submit=False, border=False):
        with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
            st.text_input(
                "GitHub issue URL",
                key="issue_input",
                placeholder="https://github.com/owner/repo/issues/123  or  owner/repo#123",
                max_chars=500,
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button("Analyze", type="primary", icon="🚀")

    st.caption("No idea where to start? Try a demo sample (instant, pre-computed):")
    with st.container(horizontal=True, gap="small"):
        for i, key in enumerate(SAMPLE_ISSUES):
            title = str(SAMPLE_ISSUES[key].get("title") or "")
            st.button(f"📌 {key}", key=f"demo_chip_{i}", help=title[:200] or None, on_click=_select_demo, args=(key,))

    pending_demo = st.session_state.pop("pending_demo", None)
    if submitted:
        run_analysis(st.session_state.get("issue_input", ""))
    elif pending_demo:
        load_demo(pending_demo)
    elif query_action:
        action, value = query_action
        if action == "demo":
            load_demo(value)
        else:
            run_analysis(value)

    err = st.session_state.get("last_error")
    if isinstance(err, PipelineError):
        show_error(err)

    bundle = st.session_state.get("bundle")
    if isinstance(bundle, AnalysisBundle):
        render_result(bundle)
    elif not isinstance(err, PipelineError):
        with st.container(border=True):
            step3 = (
                "3. Press **Analyze** (or Enter). Results you already opened load instantly."
                if config.IS_BROWSER
                else "3. Press **Analyze** (or Enter). Popular issues load instantly from the shared cache."
            )
            st.markdown(
                "**How to use IssueLens**\n\n"
                "1. Open any issue in a public GitHub repository (look for the `good first issue` label).\n"
                "2. Copy the URL from your browser and paste it above.\n" + step3
            )
            if config.IS_BROWSER and not SETTINGS.has_server_gemini_key:
                st.caption(
                    "ℹ️ This version runs entirely in your browser. Guides are built offline; for AI guides, "
                    "open the sidebar (») and add your own free Gemini key from aistudio.google.com."
                )
            elif not SETTINGS.has_server_gemini_key:
                st.caption("ℹ️ No Gemini key is configured on this server, so guides are built offline without AI.")

    render_footer()
    render_usage(usage_slot)


try:
    main()
except Exception as _exc:  # last line of defence: friendly message, no traceback (unless DEBUG)
    logger.exception("Unhandled error in IssueLens UI")
    st.error("Something went wrong while rendering this page. Please reload and try again.", icon="💥")
    if SETTINGS.debug or os.environ.get("DEBUG") == "1":
        st.exception(_exc)
