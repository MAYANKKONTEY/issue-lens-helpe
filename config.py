"""Runtime settings for IssueLens.

Settings are resolved in this order (first non-empty value wins):

1. ``st.secrets`` (Streamlit Community Cloud "Secrets" / ``.streamlit/secrets.toml``)
2. Process environment variables (Docker ``-e``, ``.env`` via python-dotenv)
3. Built-in defaults

Secrets are never logged: ``Settings.__repr__`` masks them, and nothing in this
module prints values.

Recognised keys:

================================== ========= ===========================================
Name                               Default   Meaning
================================== ========= ===========================================
GEMINI_API_KEY (or GOOGLE_API_KEY) (none)    Server-side Gemini key used for every user
GITHUB_TOKEN                       (none)    Server-side GitHub token (5,000 req/h)
GEMMA_MODEL                        (engine)  Override the Gemma model id
CACHE_TTL_SECONDS                  3600      How long a finished analysis is shared
MAX_ANALYSES_PER_SESSION_PER_HOUR  10        Fresh (non-cached) analyses per session/hour
MAX_ANALYSES_PER_HOUR              200       Fresh analyses per server process/hour using
                                             a server key (sessions are free to create,
                                             so this is the real abuse cap)
MAX_CONCURRENT_AI_CALLS            4         Parallel Gemma requests per server process
ALLOW_USER_KEYS                    true      Show optional "bring your own key" fields
DEBUG                              false     Show stack traces in the UI (never in prod)
================================== ========= ===========================================
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("issuelens.config")

APP_VERSION = "2.0.0"
REPO_URL = "https://github.com/MAYANKKONTEY/issue-lens-helpe"

_TRUE = {"1", "true", "yes", "on", "y", "t"}
_FALSE = {"0", "false", "no", "off", "n", "f"}

_dotenv_loaded = False


def _load_dotenv_once() -> None:
    """Load a local ``.env`` file if python-dotenv is installed (never overrides real env)."""
    global _dotenv_loaded
    if _dotenv_loaded:
        return
    _dotenv_loaded = True
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(override=False)
    except Exception:  # pragma: no cover - optional dependency
        pass


def _from_streamlit_secrets(name: str) -> Optional[str]:
    """Read a top-level key from ``st.secrets`` without ever raising.

    ``st.secrets`` raises when no secrets file exists, and importing Streamlit is
    deferred so that this module stays importable from pure-Python code.
    """
    try:
        import streamlit as st  # local import keeps config importable without Streamlit

        if not st.secrets.load_if_toml_exists():
            return None
        value: Any = st.secrets.get(name)
    except Exception:
        return None
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return None


def get_raw(name: str, *aliases: str) -> Optional[str]:
    """Return the first non-empty value for ``name`` (or aliases) from secrets, then env."""
    _load_dotenv_once()
    for key in (name, *aliases):
        val = _from_streamlit_secrets(key)
        if val is not None and val.strip():
            return val.strip()
    for key in (name, *aliases):
        val = os.environ.get(key)
        if val is not None and val.strip():
            return val.strip()
    return None


def _is_placeholder(value: Optional[str]) -> bool:
    """Treat template values such as ``your_gemini_api_key_here`` as unset."""
    if not value:
        return True
    low = value.lower()
    return low.startswith("your_") or low in {"changeme", "none", "null", "xxx"}


def get_secret(name: str, *aliases: str) -> Optional[str]:
    val = get_raw(name, *aliases)
    return None if _is_placeholder(val) else val


def get_int(name: str, default: int, minimum: int = 0, maximum: int = 10**9) -> int:
    raw = get_raw(name)
    if raw is None:
        return default
    try:
        val = int(float(raw))
    except (TypeError, ValueError):
        logger.warning("Invalid integer for %s; using default %s", name, default)
        return default
    return max(minimum, min(maximum, val))


def get_bool(name: str, default: bool) -> bool:
    raw = get_raw(name)
    if raw is None:
        return default
    low = raw.strip().lower()
    if low in _TRUE:
        return True
    if low in _FALSE:
        return False
    return default


@dataclass(frozen=True)
class Settings:
    gemini_api_key: Optional[str]
    github_token: Optional[str]
    gemma_model: Optional[str]
    cache_ttl_seconds: int
    max_analyses_per_session_per_hour: int
    max_concurrent_ai_calls: int
    allow_user_keys: bool
    debug: bool
    max_analyses_per_hour: int = 200

    @property
    def has_server_gemini_key(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def has_server_github_token(self) -> bool:
        return bool(self.github_token)

    def __repr__(self) -> str:  # never leak secrets into logs / tracebacks
        def mask(v: Optional[str]) -> str:
            return "<set>" if v else "<unset>"

        return (
            "Settings("
            f"gemini_api_key={mask(self.gemini_api_key)}, "
            f"github_token={mask(self.github_token)}, "
            f"gemma_model={self.gemma_model!r}, "
            f"cache_ttl_seconds={self.cache_ttl_seconds}, "
            f"max_analyses_per_session_per_hour={self.max_analyses_per_session_per_hour}, "
            f"max_concurrent_ai_calls={self.max_concurrent_ai_calls}, "
            f"max_analyses_per_hour={self.max_analyses_per_hour}, "
            f"allow_user_keys={self.allow_user_keys}, debug={self.debug})"
        )

    __str__ = __repr__


# True when running inside the browser (stlite / Pyodide build on GitHub Pages).
# There, every visitor runs their own copy: there are no server keys to protect,
# GitHub quota is per visitor's IP, and threads are unavailable.
IS_BROWSER = sys.platform == "emscripten"


def load_settings() -> Settings:
    """Resolve all settings. Cheap; safe to call on every Streamlit rerun."""
    session_default = 1000 if IS_BROWSER else 10
    return Settings(
        gemini_api_key=get_secret("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        github_token=get_secret("GITHUB_TOKEN"),
        gemma_model=get_raw("GEMMA_MODEL"),
        cache_ttl_seconds=get_int("CACHE_TTL_SECONDS", 3600, minimum=0, maximum=7 * 24 * 3600),
        max_analyses_per_session_per_hour=get_int(
            "MAX_ANALYSES_PER_SESSION_PER_HOUR", session_default, minimum=1, maximum=10_000
        ),
        max_concurrent_ai_calls=get_int("MAX_CONCURRENT_AI_CALLS", 4, minimum=1, maximum=64),
        allow_user_keys=get_bool("ALLOW_USER_KEYS", True),
        debug=get_bool("DEBUG", False),
        max_analyses_per_hour=get_int("MAX_ANALYSES_PER_HOUR", 200, minimum=1, maximum=1_000_000),
    )
