"""Repository Analyzer Module for IssueLens.

Performs deterministic, evidence-based keyword extraction and file discovery:
- Tokenizes issue title, body, and labels to extract high-value code identifiers
  (code spans, fenced code, traceback frames, dotted / CamelCase / snake_case
  names, error classes, CLI flags), weighted and bounded.
- Resolves file paths explicitly mentioned in the issue against the real tree.
- Filters and scores repository file paths against extracted keywords.
- Extracts bounded code snippets with exact, 1-indexed line references (#L...-L...).
- Strictly distinguishes verified code evidence from inferred structural relevance.
- Never fabricates repository files, functions, or line numbers.
"""

import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:  # pragma: no cover - exercised implicitly
    from github_client import FileSnippet
except ImportError:  # pragma: no cover - defensive fallback if client module is broken
    from dataclasses import dataclass

    @dataclass
    class FileSnippet:  # type: ignore[no-redef]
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
# Limits
# ---------------------------------------------------------------------------

MAX_ISSUE_TEXT_CHARS = 20000      # issue body is truncated to this before parsing
MAX_TITLE_CHARS = 500
MAX_KEYWORDS = 25                 # default number of keywords returned
MAX_SNIPPET_LINE_CHARS = 300      # long (e.g. minified) lines are truncated in snippets
DEFAULT_MAX_EVIDENCE_FILES = 8    # upper bound of files fetched by build_repository_evidence
MAX_PATH_MENTIONS = 10
ENTRYPOINT_KEYWORD = "entrypoint-candidate"
EXPLICIT_MENTION_BOOST = 25.0

# ---------------------------------------------------------------------------
# Path filtering
# ---------------------------------------------------------------------------

# Ignore non-code, metadata, and auto-generated paths.  Directory patterns are
# anchored on path-segment boundaries so that e.g. ``build/`` does not match
# ``rebuild/`` and ``env/`` does not match ``myenv/`` or ``src/dev_env/``.
IGNORED_PATH_PATTERNS = [
    r"(?:^|/)node_modules/",
    r"(?:^|/)bower_components/",
    r"(?:^|/)\.git/",
    r"(?:^|/)\.github/",
    r"(?:^|/)vendor/",
    r"(?:^|/)dist/",
    r"(?:^|/)build/",
    r"(?:^|/)\.next/",
    r"(?:^|/)\.nuxt/",
    r"(?:^|/)__pycache__/",
    r"(?:^|/)\.pytest_cache/",
    r"(?:^|/)\.mypy_cache/",
    r"(?:^|/)\.ruff_cache/",
    r"(?:^|/)\.tox/",
    r"(?:^|/)\.venv/",
    r"(?:^|/)venv/",
    r"^\.?env/",                      # virtualenv at repo root only
    r"(?:^|/)site-packages/",
    r"(?:^|/)package-lock\.json$",
    r"(?:^|/)npm-shrinkwrap\.json$",
    r"(?:^|/)yarn\.lock$",
    r"(?:^|/)pnpm-lock\.yaml$",
    r"(?:^|/)poetry\.lock$",
    r"(?:^|/)uv\.lock$",
    r"(?:^|/)pipfile\.lock$",
    r"(?:^|/)gemfile\.lock$",
    r"(?:^|/)cargo\.lock$",
    r"(?:^|/)composer\.lock$",
    r"(?:^|/)go\.sum$",
    r"\.min\.(?:js|css)$",
    r"\.(?:js|css)\.map$",
    r"\.(?:png|jpg|jpeg|gif|bmp|svg|ico|icns|webp|woff|woff2|ttf|otf|eot|mp3|mp4|wav|ogg|webm|mov"
    r"|zip|tar|gz|tgz|bz2|xz|7z|rar|pdf|ai|psd|eps|pyc|pyo|so|dll|dylib|exe|bin|class|jar|war|whl"
    r"|o|a|lib|db|sqlite|sqlite3|pkl|pickle|npy|npz|h5|onnx|pt|ckpt|parquet)$",
]
_IGNORED_RE = re.compile("|".join(f"(?:{p})" for p in IGNORED_PATH_PATTERNS), re.IGNORECASE)
_BINARY_EXT_RE = re.compile(IGNORED_PATH_PATTERNS[-1], re.IGNORECASE)

# Fast-path equivalents of IGNORED_PATH_PATTERNS (kept in sync; verified by tests).
_IGNORED_DIR_SEGMENTS = {
    "node_modules", "bower_components", ".git", ".github", "vendor", "dist", "build", ".next",
    ".nuxt", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".venv",
    "venv", "site-packages",
}
_IGNORED_ROOT_SEGMENTS = {"env", ".env"}
_IGNORED_BASENAMES = {
    "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock",
    "uv.lock", "pipfile.lock", "gemfile.lock", "cargo.lock", "composer.lock", "go.sum",
}
_IGNORED_SUFFIX_RE = re.compile(
    r"(?:\.min\.(?:js|css)|\.(?:js|css)\.map)$|" + IGNORED_PATH_PATTERNS[-1], re.IGNORECASE
)

# Stop words to ignore during issue keyword extraction
COMMON_STOP_WORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "can", "cannot", "could", "did", "do", "does", "doing", "down", "during", "each", "few",
    "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "whom", "why", "with", "would", "you", "your",
    "yours", "yourself", "yourselves",
    # Generic issue words
    "issue", "bug", "problem", "error", "fix", "please", "help", "thanks", "reproduce", "repro",
    "expected", "actual", "behavior", "steps", "version", "using", "tried", "getting", "failed",
    "github", "repo", "repository", "feature", "request", "support", "added", "update", "run",
    "running", "code", "file", "line", "test", "tests",
    # Extended prose / template noise
    "also", "always", "another", "anything", "around", "away", "back", "behaviour", "best",
    "better", "browser", "case", "cases", "change", "changes", "changed", "context", "currently",
    "describe", "description", "desktop", "device", "didn", "doesn", "don", "done", "either",
    "else", "even", "every", "everything", "example", "fails", "fine", "first", "following",
    "get", "gets", "good", "got", "happen", "happens", "happened", "however", "idea", "information",
    "instead", "isn", "know", "like", "likely", "look", "looks", "make", "makes", "many",
    "maybe", "might", "minimal", "much", "must", "need", "needs", "never", "new", "next", "one",
    "output", "possible", "pretty", "really", "result", "results", "said", "say", "screenshot",
    "screenshots", "see", "seem", "seems", "set", "since", "smartphone", "something", "still",
    "sure", "take", "thing", "things", "think", "though", "try", "trying", "two", "use", "used",
    "uses", "want", "wants", "way", "well", "will", "within", "without", "work", "working",
    "works", "worked", "wrong", "yes", "yet", "able", "already", "actually", "additional",
    "environment", "summary", "details", "detail", "proposal",
    "solution", "alternatives", "considered", "motivation", "checklist", "reproduction",
    "expect", "shows", "show", "shown", "given", "via", "etc", "per", "lot", "let", "put",
    "whether", "ever", "seen", "unable", "occurs", "occur", "occurred", "cause",
    "causes", "caused", "reason", "hello", "thank", "anyone", "someone", "user", "users",
    # Tooling / generic code words that are poor retrieval signals on their own
    "http", "https", "www", "com", "org", "html", "pip", "npm", "yarn", "sudo", "install",
    "installed", "python", "python3", "node", "true", "false", "none", "null", "nil",
    "undefined", "self", "return", "import", "def", "class", "function", "const", "var",
    "print", "console", "log", "str", "int", "bool", "dict", "list", "object", "string",
    "value", "values", "data", "type", "name", "args", "kwargs", "foo", "bar", "baz", "main",
    "traceback", "recent", "call", "last", "module", "lambda", "anonymous",
    # Common label vocabulary
    "area", "kind", "status", "priority", "enhancement", "question", "wontfix", "duplicate",
    "invalid", "triage", "pending", "confirmed", "needs-triage", "good-first-issue",
}

# Source code file extensions prioritized for analysis
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".java", ".c", ".cpp", ".h", ".hpp",
    ".rb", ".php", ".cs", ".swift", ".kt", ".scala", ".sh", ".bash", ".yaml", ".yml", ".json",
    ".toml", ".sql", ".html", ".css",
}

SOURCE_EXTENSIONS = {
    ".py", ".pyi", ".pyx", ".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".jsx", ".tsx", ".vue",
    ".svelte", ".go", ".rs", ".java", ".kt", ".kts", ".scala", ".groovy", ".c", ".cc", ".cpp",
    ".cxx", ".h", ".hh", ".hpp", ".hxx", ".m", ".mm", ".rb", ".php", ".cs", ".fs", ".swift",
    ".dart", ".lua", ".pl", ".pm", ".r", ".jl", ".ex", ".exs", ".erl", ".hs", ".ml", ".clj",
    ".zig", ".nim", ".sh", ".bash", ".zsh", ".ps1", ".sql", ".proto", ".graphql", ".tf",
    ".html", ".htm", ".css", ".scss", ".sass", ".less",
}
CONFIG_EXTENSIONS = {
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".xml", ".gradle", ".properties",
    ".env", ".lock",
}
DOC_EXTENSIONS = {".md", ".rst", ".txt", ".adoc", ".mdx", ".rdoc"}

# Extensions recognized when spotting file mentions in issue prose.
FILE_MENTION_EXTENSIONS = SOURCE_EXTENSIONS | CONFIG_EXTENSIONS | DOC_EXTENSIONS | {".cfg"}
FILE_MENTION_EXTENSIONS.discard(".env")  # ".env" alone is too ambiguous as a mention
EXTENSIONLESS_FILENAMES = {
    "makefile", "dockerfile", "procfile", "gemfile", "rakefile", "jenkinsfile", "vagrantfile",
    "cmakelists.txt", "license", "readme",
}

_METADATA_BASENAMES = {
    "readme.md", "readme.rst", "license", "license.md", "license.txt", "setup.py", "setup.cfg",
    "pyproject.toml", "package.json", "changelog.md", "changes.rst", "changes.md", "contributing.md",
}

# Path categories that are deprioritized unless the issue is about them.
_TEST_DIRS = {"test", "tests", "__tests__", "testing", "spec", "specs", "e2e", "unit_tests",
              "integration_tests", "testsuite", "test_suite"}
_DOC_DIRS = {"doc", "docs", "documentation", "site", "website", "guide", "guides"}
_EXAMPLE_DIRS = {"example", "examples", "sample", "samples", "demo", "demos", "benchmark",
                 "benchmarks", "bench", "playground", "tutorial", "tutorials", "cookbook"}
_MIGRATION_DIRS = {"migrations", "migration", "alembic"}
_VENDOR_DIRS = {"vendored", "_vendor", "third_party", "thirdparty", "3rdparty", "external",
                "extern", "deps"}
_GENERATED_DIRS = {"generated", "__generated__", "autogen", "gen"}
_TEST_FILE_RE = re.compile(r"^(?:test_.*|.*_test|.*_tests|.*\.test|.*\.spec|conftest|tests?)\.[a-z0-9]+$")
_GENERATED_FILE_RE = re.compile(r"(?:_pb2(?:_grpc)?\.pyi?|\.pb\.go|\.generated\.\w+|\.g\.dart|_generated\.\w+)$")

_CATEGORY_MULTIPLIER = {
    "test": 0.45,
    "docs": 0.45,
    "example": 0.5,
    "migration": 0.4,
    "vendored": 0.25,
    "generated": 0.3,
}

_TEST_INTENT_KEYWORDS = {
    "pytest", "unittest", "jest", "mocha", "vitest", "conftest", "testing", "flaky", "fixture",
    "fixtures", "coverage", "testcase", "spec", "specs", "e2e",
}
_DOC_INTENT_KEYWORDS = {
    "doc", "docs", "documentation", "readme", "docstring", "docstrings", "typo", "typos",
    "sphinx", "mkdocs", "rst", "markdown", "changelog", "tutorial",
}
_TEST_INTENT_TEXT_RE = re.compile(
    r"\b(?:unit[ -]?tests?|test[ -]?(?:case|suite|coverage)s?|pytest|flaky|failing tests?|"
    r"add(?:ing)? (?:a |more )?tests?|missing tests?|tests? (?:fail|failure|is failing|are failing))\b",
    re.IGNORECASE,
)
_DOC_INTENT_TEXT_RE = re.compile(
    r"\b(?:typos?|docstrings?|"
    r"(?:in|update|fix|improve|add|missing|wrong|outdated|incorrect|broken|clarify) (?:the )?"
    r"(?:docs?|documentation|readme|changelog)|"
    r"(?:docs?|documentation|readme) (?:is|are|says|should|page|example|section)s?)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Keyword extraction regexes (all linear-time; no nested ambiguous quantifiers)
# ---------------------------------------------------------------------------

_URL_RE = re.compile(r"(?:https?|ftp)://[^\s<>()\[\]`'\"]+|www\.[^\s<>()\[\]`'\"]+", re.IGNORECASE)
_GITHUB_BLOB_RE = re.compile(
    r"github\.com/[^/\s]+/[^/\s]+/(?:blob|tree|raw)/[^/\s]+/([^\s#?)\]>'\"`]+)", re.IGNORECASE
)
_INLINE_CODE_RE = re.compile(r"`([^`\n]{1,300})`")
_PY_FRAME_RE = re.compile(r'File "([^"\n]{1,400})", line (\d+)(?:, in ([A-Za-z_<][\w<>.]{0,120}))?')
_JS_FRAME_RE = re.compile(
    r"\bat\s+(?:(?:async\s+|new\s+)?([A-Za-z_$][\w$.<>\[\]]{0,150})\s*\()?"
    r"(?:file://)?((?:[A-Za-z]:)?[^\s():]{1,400}):(\d+)(?::\d+)?\)?"
)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_PATH_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-/\\~@+]+")
_ERROR_CLASS_RE = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:Error|Exception|Warning|Fault))\b")
_CLI_FLAG_RE = re.compile(r"(?<![\w-])--([A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+){0,6})(?![\w-])")
_CAMEL_PART_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_VERSION_RE = re.compile(r"^v?\d+(?:[._-]\d+)*[a-z]?\d*$")
_HEX_RE = re.compile(r"^(?:0x)?[0-9a-f]{7,64}$")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_FENCE_RE = re.compile(r"^\s{0,3}(```+|~~~+)")
_SPLIT_SEPARATORS_RE = re.compile(r"[_\-.]+")

_BUILTIN_ERRORS = {
    "keyerror", "typeerror", "valueerror", "attributeerror", "indexerror", "nameerror",
    "importerror", "modulenotfounderror", "runtimeerror", "oserror", "ioerror",
    "filenotfounderror", "zerodivisionerror", "assertionerror", "notimplementederror",
    "recursionerror", "stopiteration", "syntaxerror", "indentationerror", "unicodedecodeerror",
    "unicodeencodeerror", "permissionerror", "timeouterror", "connectionerror", "memoryerror",
    "overflowerror", "lookuperror", "referenceerror", "rangeerror", "exception", "error",
    "deprecationwarning", "userwarning", "futurewarning", "runtimewarning", "nullpointerexception",
    "illegalargumentexception", "illegalstateexception", "ioexception",
}

# Weights for keyword sources (higher = more trustworthy retrieval signal)
W_TRACE_PATH = 10.0
W_TRACE_FUNC = 9.0
W_CODE_SPAN = 8.0
W_FILE_MENTION = 8.0
W_TITLE_IDENT = 7.0
W_CUSTOM_ERROR = 7.0
W_FENCED_IDENT = 5.5
W_BODY_IDENT = 5.0
W_CLI_FLAG = 5.0
W_BUILTIN_ERROR = 4.0
W_TITLE_WORD = 3.0
W_FENCED_WORD = 2.0
W_BODY_WORD = 1.5
W_LABEL = 1.0
_PART_FACTOR = 0.5
_FREQ_BONUS = 0.35


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value if isinstance(value, str) else str(value)


def _label_texts(labels: Any) -> List[str]:
    out: List[str] = []
    if not labels:
        return out
    if isinstance(labels, (str, bytes)):
        labels = [labels]
    for lab in list(labels)[:30]:
        if isinstance(lab, dict):
            lab = lab.get("name", "")
        lab = _coerce_text(lab)
        if lab:
            out.append(lab[:100])
    return out


def _strip_html_comments(text: str) -> str:
    """Remove ``<!-- ... -->`` blocks (issue-template boilerplate) in linear time."""
    if "<!--" not in text:
        return text
    parts: List[str] = []
    pos = 0
    while True:
        start = text.find("<!--", pos)
        if start < 0:
            parts.append(text[pos:])
            break
        parts.append(text[pos:start])
        end = text.find("-->", start + 4)
        if end < 0:
            break
        pos = end + 3
    return " ".join(parts)


def _split_fenced_blocks(text: str) -> Tuple[str, str]:
    """Split markdown into (prose, fenced_code) using a linear line scan."""
    prose: List[str] = []
    code: List[str] = []
    in_fence = False
    fence_char = ""
    for line in text.split("\n"):
        m = _FENCE_RE.match(line)
        if m:
            marker = m.group(1)[0]
            if not in_fence:
                in_fence, fence_char = True, marker
                continue
            if marker == fence_char:
                in_fence = False
                continue
        (code if in_fence else prose).append(line)
    return "\n".join(prose), "\n".join(code)


def _split_identifier(token: str) -> List[str]:
    """Split snake_case / kebab-case / CamelCase identifiers into lowercase parts."""
    parts: List[str] = []
    for chunk in _SPLIT_SEPARATORS_RE.split(token):
        if not chunk:
            continue
        for p in _CAMEL_PART_RE.findall(chunk):
            parts.append(p.lower())
    return parts


def _is_camel(token: str) -> bool:
    has_lower = any(c.islower() for c in token)
    return has_lower and any(c.isupper() for c in token[1:])


def _is_compound(token: str) -> bool:
    core = token.strip("_")
    return "_" in core or "-" in core or _is_camel(core) or (
        any(c.isdigit() for c in core) and any(c.isalpha() for c in core)
    )


def _normalize_path_candidate(raw: str) -> str:
    """Normalize a path-ish token from issue text (strip ./, file://, venv prefixes...)."""
    p = raw.strip().strip("'\"`<>()[]{},;:").replace("\\", "/")
    p = p.rstrip(".")
    if p.lower().startswith("file://"):
        p = p[7:]
    while p.startswith("./"):
        p = p[2:]
    lower = p.lower()
    for marker in ("/site-packages/", "/dist-packages/", "/node_modules/"):
        idx = lower.rfind(marker)
        if idx >= 0:
            p = p[idx + len(marker):]
            lower = p.lower()
    m = re.search(r"/lib/python\d+(?:\.\d+)?/", lower)
    if m:
        p = p[m.end():]
    # Windows drive letters and leading slashes
    p = re.sub(r"^[A-Za-z]:/", "", p)
    p = re.sub(r"/{2,}", "/", p).lstrip("/")
    return p


def _has_known_extension(path: str) -> bool:
    base = path.rsplit("/", 1)[-1].lower()
    if base in EXTENSIONLESS_FILENAMES:
        return True
    ext = os.path.splitext(base)[1]
    return bool(ext) and ext in FILE_MENTION_EXTENSIONS and len(base) > len(ext)


def _is_absolute_like(raw: str) -> bool:
    raw = raw.strip()
    return raw.startswith(("/", "~", "\\")) or bool(re.match(r"^[A-Za-z]:[\\/]", raw))


class _KeywordAccumulator:
    """Collects weighted keyword candidates with deterministic ordering."""

    def __init__(self) -> None:
        self._data: Dict[str, List[float]] = {}  # kw -> [max_weight, count, first_order]
        self._order = 0

    @staticmethod
    def normalize(token: str) -> Optional[str]:
        t = token.strip().strip(".-_:/,;'\"`()[]{}<>").lower()
        if len(t) < 3 or len(t) > 100:
            return None
        if t in COMMON_STOP_WORDS:
            return None
        if t[0].isdigit() or t.isdigit() or _VERSION_RE.match(t):
            return None
        if _HEX_RE.match(t) and any(c.isdigit() for c in t):
            return None
        if _UUID_RE.match(t):
            return None
        if "://" in t or t.startswith("www."):
            return None
        if not any(c.isalpha() for c in t):
            return None
        return t

    def add(self, token: str, weight: float) -> None:
        t = self.normalize(token)
        if t is None:
            return
        entry = self._data.get(t)
        if entry is None:
            self._data[t] = [weight, 1.0, float(self._order)]
            self._order += 1
        else:
            if weight > entry[0]:
                entry[0] = weight
            entry[1] += 1

    def ranked(self, limit: int) -> List[Tuple[str, float]]:
        scored = [
            (kw, round(v[0] + _FREQ_BONUS * min(v[1] - 1, 6), 3), v[2])
            for kw, v in self._data.items()
        ]
        scored.sort(key=lambda x: (-x[1], x[2]))
        return [(kw, score) for kw, score, _ in scored[: max(0, limit)]]


def _add_identifier(acc: _KeywordAccumulator, token: str, weight: float, split: bool = True) -> None:
    token = token.strip("._-")
    if not token:
        return
    if "." in token:
        parts = [p for p in token.split(".") if p]
        while len(parts) > 1 and parts[0].lower() in ("self", "this", "cls"):
            parts = parts[1:]
        if len(parts) == 1:
            _add_identifier(acc, parts[0], weight, split=split)
            return
        token = ".".join(parts)
        if len(parts) >= 2 and all(len(p) >= 2 for p in parts) and max(len(p) for p in parts) >= 3:
            acc.add(token, weight)
        for i, part in enumerate(parts):
            factor = 0.8 if i == len(parts) - 1 else 0.55
            _add_identifier(acc, part, weight * factor, split=split)
        return
    lower = token.lower()
    if lower in _BUILTIN_ERRORS:
        acc.add(token, min(weight, W_BUILTIN_ERROR))
        return
    acc.add(token, weight)
    if split and _is_compound(token):
        for part in _split_identifier(token):
            acc.add(part, weight * _PART_FACTOR)


def _add_file_mention(acc: _KeywordAccumulator, raw: str, weight: float) -> None:
    absolute = _is_absolute_like(raw)
    path = _normalize_path_candidate(raw)
    if not path or not _has_known_extension(path):
        return
    segments = path.split("/")
    base = segments[-1]
    if not absolute and len(segments) <= 5 and len(segments) > 1:
        acc.add(path, weight)
    elif len(segments) > 1 and absolute:
        acc.add("/".join(segments[-2:]), weight * 0.8)
    acc.add(base, weight)
    stem = os.path.splitext(base)[0]
    if stem and stem.lower() not in {"__init__", "index", "__main__", "mod"}:
        _add_identifier(acc, stem, weight * 0.9)


def _process_text_tokens(
    acc: _KeywordAccumulator, text: str, ident_weight: float, word_weight: float
) -> None:
    """Add identifiers and plain words from a block of (URL-free) text."""
    for m in _PATH_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if ("/" in tok or "." in tok) and _has_known_extension(tok.rstrip(".,:;")):
            _add_file_mention(acc, tok, max(ident_weight, W_FILE_MENTION))
    for m in _IDENT_RE.finditer(text):
        tok = m.group(0)
        if "." in tok and _has_known_extension(tok):
            continue  # already handled as a file mention
        if "." in tok or _is_compound(tok):
            _add_identifier(acc, tok, ident_weight)
        else:
            acc.add(tok, word_weight)


def _extract_traceback_frames(text: str) -> Tuple[List[str], List[str]]:
    """Return (paths, function_names) from Python / JS / Java style stack frames."""
    paths: List[str] = []
    funcs: List[str] = []
    py_frames = _PY_FRAME_RE.findall(text)[-30:]
    for path, _line, func in py_frames:
        if not path.startswith("<"):
            paths.append(path)
        if func and not func.startswith("<") and not (func.startswith("__") and func.endswith("__")):
            funcs.append(func)
    for func, path, _line in _JS_FRAME_RE.findall(text)[:30]:
        if path and _has_known_extension(_normalize_path_candidate(path)):
            paths.append(path)
        if func:
            name = func.split(".")[-1]
            if name and not name.startswith("<") and name not in ("Object", "Module"):
                funcs.append(func if "." in func and "<" not in func else name)
    return paths, funcs


def extract_keywords_with_weights(
    title: Any,
    body: Any,
    labels: Optional[List[Any]] = None,
    max_keywords: int = MAX_KEYWORDS,
) -> List[Tuple[str, float]]:
    """Extract weighted keywords from issue text.

    Returns a list of ``(keyword, weight)`` tuples, sorted by weight descending
    (ties broken by first appearance), lowercased and de-duplicated.
    """
    title_text = _coerce_text(title)[:MAX_TITLE_CHARS]
    body_text = _coerce_text(body)[:MAX_ISSUE_TEXT_CHARS].replace("\r\n", "\n").replace("\r", "\n")
    label_texts = _label_texts(labels)
    acc = _KeywordAccumulator()

    raw_all = f"{title_text}\n{body_text}"

    # 1. Stack-trace frames (explicit file paths and function names)
    frame_paths, frame_funcs = _extract_traceback_frames(raw_all)
    n_paths = len(frame_paths)
    for i, path in enumerate(frame_paths):
        lowered = path.replace("\\", "/").lower()
        external = "site-packages/" in lowered or "/lib/python" in lowered or "node_modules/" in lowered
        weight = (W_TRACE_PATH - 2.5 if external else W_TRACE_PATH) + 0.01 * (i / max(1, n_paths))
        _add_file_mention(acc, path, weight)
    for func in frame_funcs:
        _add_identifier(acc, func, W_TRACE_FUNC)

    # 2. GitHub blob URLs carry explicit paths; then drop all URLs
    for m in _GITHUB_BLOB_RE.finditer(raw_all):
        _add_file_mention(acc, m.group(1), W_FILE_MENTION)
    body_clean = _URL_RE.sub(" ", _strip_html_comments(body_text))
    title_clean = _URL_RE.sub(" ", title_text)

    prose, fenced = _split_fenced_blocks(body_clean)

    # 3. Inline code spans (title and prose) -> highest-value identifiers
    for source in (title_clean, prose):
        for span in _INLINE_CODE_RE.findall(source):
            _process_text_tokens(acc, span, W_CODE_SPAN, W_CODE_SPAN * 0.75)
    title_prose = _INLINE_CODE_RE.sub(" ", title_clean)
    body_prose = _INLINE_CODE_RE.sub(" ", prose)

    # 4. Error class names and CLI flags anywhere in the text
    for m in _ERROR_CLASS_RE.finditer(f"{title_clean}\n{body_clean}"):
        name = m.group(1)
        if name.lower() in _BUILTIN_ERRORS:
            acc.add(name, W_BUILTIN_ERROR)
        else:
            _add_identifier(acc, name, W_CUSTOM_ERROR)
    for m in _CLI_FLAG_RE.finditer(f"{title_clean}\n{body_clean}"):
        flag = m.group(1)
        if "-" in flag or "_" in flag:
            acc.add(flag.replace("_", "-"), W_CLI_FLAG)
            acc.add(flag.replace("-", "_"), W_CLI_FLAG)
        else:
            acc.add(flag, W_CLI_FLAG * 0.8)

    # 5. Title, prose, and fenced code identifiers / words
    _process_text_tokens(acc, title_prose, W_TITLE_IDENT, W_TITLE_WORD)
    _process_text_tokens(acc, body_prose, W_BODY_IDENT, W_BODY_WORD)
    if fenced:
        _process_text_tokens(acc, fenced, W_FENCED_IDENT, W_FENCED_WORD)

    # 6. Labels (weak signal)
    for lab in label_texts:
        for part in re.split(r"[\s/:,|]+", lab):
            if part:
                acc.add(part, W_LABEL)

    return acc.ranked(max_keywords)


def extract_keywords(
    title: Any,
    body: Any,
    labels: Optional[List[str]] = None,
    max_keywords: int = MAX_KEYWORDS,
) -> List[str]:
    """Extract code identifiers, file mentions, and significant keywords from issue text.

    Returns ranked list (highest weight first) of unique lowercase keywords,
    bounded by ``max_keywords``.
    """
    return [kw for kw, _ in extract_keywords_with_weights(title, body, labels, max_keywords)]


# ---------------------------------------------------------------------------
# Path mentions
# ---------------------------------------------------------------------------

def extract_path_candidates(text: Any, max_candidates: int = 50) -> List[str]:
    """Return normalized file-path-like strings mentioned in ``text`` (not verified)."""
    text = _coerce_text(text)[: MAX_ISSUE_TEXT_CHARS + MAX_TITLE_CHARS]
    if not text:
        return []
    out: List[str] = []
    seen: Set[str] = set()

    def add(raw: str, require_ext: bool) -> None:
        p = _normalize_path_candidate(raw)
        if not p or len(p) > 300:
            return
        if require_ext and not _has_known_extension(p):
            return
        key = p.lower()
        if key not in seen:
            seen.add(key)
            out.append(p)

    frame_paths, _ = _extract_traceback_frames(text)
    for p in frame_paths:
        add(p, require_ext=True)
    for m in _GITHUB_BLOB_RE.finditer(text):
        add(m.group(1), require_ext=False)
    cleaned = _URL_RE.sub(" ", text)
    for m in _PATH_TOKEN_RE.finditer(cleaned):
        tok = m.group(0).rstrip(".,:;")
        if _has_known_extension(tok):
            add(tok, require_ext=True)
        elif "/" in tok.strip("/") and any(c.isalpha() for c in tok):
            add(tok, require_ext=False)
        if len(out) >= max_candidates:
            break
    return out[:max_candidates]


def _path_category(path_lower: str) -> Optional[str]:
    segments = path_lower.split("/")
    dirs = segments[:-1]
    base = segments[-1]
    for seg in dirs:
        if seg in _VENDOR_DIRS:
            return "vendored"
    if _GENERATED_FILE_RE.search(base) or any(seg in _GENERATED_DIRS for seg in dirs):
        return "generated"
    if any(seg in _TEST_DIRS for seg in dirs) or _TEST_FILE_RE.match(base):
        return "test"
    if any(seg in _MIGRATION_DIRS for seg in dirs):
        return "migration"
    if any(seg in _EXAMPLE_DIRS for seg in dirs):
        return "example"
    if any(seg in _DOC_DIRS for seg in dirs):
        return "docs"
    return None


def resolve_path_mentions(
    candidates: Iterable[str],
    file_tree: Sequence[str],
    max_mentions: int = MAX_PATH_MENTIONS,
) -> List[str]:
    """Resolve raw path mentions to real paths in ``file_tree`` (exact or suffix match).

    Bare filenames are accepted only when they identify a single non-test /
    non-docs file.  Returns tree paths (original casing) in mention order.
    """
    if not candidates or not file_tree:
        return []
    exact: Dict[str, str] = {}
    by_base: Dict[str, List[str]] = {}
    for p in file_tree:
        if not isinstance(p, str) or not p:
            continue
        low = p.replace("\\", "/").lower()
        if low in exact:
            continue
        exact[low] = p
        by_base.setdefault(low.rsplit("/", 1)[-1], []).append(low)

    resolved: List[str] = []
    seen: Set[str] = set()

    def accept(low: str) -> None:
        if low not in seen and not _BINARY_EXT_RE.search(low):
            seen.add(low)
            resolved.append(exact[low])

    for raw in candidates:
        if len(resolved) >= max_mentions:
            break
        cand = _normalize_path_candidate(_coerce_text(raw)).lower()
        if not cand:
            continue
        if cand in exact:
            accept(cand)
            continue
        # Diff-style prefixes: a/src/x.py, b/src/x.py
        if cand[:2] in ("a/", "b/") and cand[2:] in exact:
            accept(cand[2:])
            continue
        segs = cand.split("/")
        hits = by_base.get(segs[-1], [])
        if not hits:
            continue
        if len(segs) >= 2:
            suffix_hits = [h for h in hits if h.endswith("/" + cand)]
            if suffix_hits:
                accept(min(suffix_hits, key=lambda h: (h.count("/"), h)))
                continue
            best_len, best = 0, []
            for h in hits:
                hsegs = h.split("/")
                common = 0
                while common < min(len(hsegs), len(segs)) and hsegs[-1 - common] == segs[-1 - common]:
                    common += 1
                if common > best_len:
                    best_len, best = common, [h]
                elif common == best_len:
                    best.append(h)
            if best_len >= 2 and len(best) == 1:
                accept(best[0])
            continue
        # Bare filename
        if len(hits) == 1:
            accept(hits[0])
            continue
        primary = [h for h in hits if _path_category(h) is None and not is_ignored_path(h)]
        if len(primary) == 1:
            accept(primary[0])
    return resolved


def extract_path_mentions(
    text: Any, file_tree: Sequence[str], max_mentions: int = MAX_PATH_MENTIONS
) -> List[str]:
    """Find file paths mentioned in issue ``text`` that actually exist in ``file_tree``."""
    return resolve_path_mentions(extract_path_candidates(text), file_tree, max_mentions=max_mentions)


# ---------------------------------------------------------------------------
# Path scoring
# ---------------------------------------------------------------------------

def is_ignored_path(path: str) -> bool:
    """Check if file path belongs to ignored build/cache/vendor directories."""
    if not path:
        return True
    norm = path.replace("\\", "/").lower()
    segments = norm.split("/")
    if segments[-1] in _IGNORED_BASENAMES:
        return True
    if len(segments) > 1:
        if segments[0] in _IGNORED_ROOT_SEGMENTS:
            return True
        for seg in segments[:-1]:
            if seg in _IGNORED_DIR_SEGMENTS:
                return True
    return bool(_IGNORED_SUFFIX_RE.search(norm))


_COMPACT_TABLE = str.maketrans("", "", "_-. ")


def _compact(s: str) -> str:
    return s.translate(_COMPACT_TABLE)


class _PreparedKeyword:
    __slots__ = ("kw", "compact", "weight", "is_path", "has_slash", "module_path")

    def __init__(self, kw: str, weight: float) -> None:
        self.kw = kw
        self.weight = weight
        self.has_slash = "/" in kw
        self.is_path = self.has_slash or _has_known_extension(kw)
        self.compact = _compact(kw)
        self.module_path = None
        if not self.is_path and "." in kw:
            parts = [p for p in kw.split(".") if p]
            if len(parts) >= 2:
                self.module_path = "/".join(parts)


def _detect_intent(keywords: Sequence[str], issue_text: Optional[str] = None) -> Tuple[bool, bool]:
    tests = docs = False
    for kw in keywords:
        if kw in _TEST_INTENT_KEYWORDS or kw.startswith("test_") or kw.endswith("_test") \
                or "tests/" in kw or "test/" in kw or kw.startswith("test"):
            tests = True
        if kw in _DOC_INTENT_KEYWORDS or "docs/" in kw or kw.endswith((".md", ".rst")):
            docs = True
    if issue_text:
        snippet = issue_text[: MAX_ISSUE_TEXT_CHARS]
        if not tests and _TEST_INTENT_TEXT_RE.search(snippet):
            tests = True
        if not docs and _DOC_INTENT_TEXT_RE.search(snippet):
            docs = True
    return tests, docs


class _PathScorer:
    """Precomputes keyword data so that scoring many paths is cheap."""

    def __init__(self, keywords: Sequence[str], issue_text: Optional[str] = None,
                 test_intent: Optional[bool] = None, docs_intent: Optional[bool] = None) -> None:
        seen: Set[str] = set()
        prepared: List[_PreparedKeyword] = []
        for kw in keywords or []:
            if not isinstance(kw, str):
                continue
            k = kw.strip().lower()
            if len(k) < 2 or k in seen or k == ENTRYPOINT_KEYWORD:
                continue
            seen.add(k)
            weight = 1.0 / (1.0 + 0.08 * len(prepared))  # earlier keywords weigh more
            prepared.append(_PreparedKeyword(k, weight))
        self.keywords = prepared
        auto_tests, auto_docs = _detect_intent([p.kw for p in prepared], issue_text)
        self.test_intent = auto_tests if test_intent is None else test_intent
        self.docs_intent = auto_docs if docs_intent is None else docs_intent

    def score(self, path: str) -> Tuple[float, List[str]]:
        if not isinstance(path, str) or not path or is_ignored_path(path):
            return 0.0, []
        path_lower = path.lower().replace("\\", "/")
        path_compact = _compact(path_lower)
        stem_info = None
        score = 0.0
        matched: List[str] = []

        for pk in self.keywords:
            if pk.compact not in path_compact and (pk.module_path is None or pk.module_path not in path_lower):
                continue
            if stem_info is None:
                stem_info = self._stem_info(path_lower)
            basename, stem_compact, stem_tokens, dir_segments, dir_compact, path_noext = stem_info
            w = pk.weight
            gained = 0.0
            if pk.is_path:
                if path_lower == pk.kw or path_lower.endswith("/" + pk.kw):
                    gained = 10.0
                elif not pk.has_slash and basename == pk.kw:
                    gained = 7.0
                elif pk.compact == stem_compact:
                    gained = 4.0
                elif pk.kw in path_lower:
                    gained = 1.0
            elif pk.module_path is not None and (
                path_noext.endswith(pk.module_path) or ("/" + pk.module_path + "/") in ("/" + path_lower)
            ):
                gained = 7.0 if path_noext.endswith(pk.module_path) else 3.0
            elif pk.compact == stem_compact:
                gained = 6.0
            elif pk.compact in stem_tokens:
                gained = 3.5
            elif len(pk.compact) >= 4 and pk.compact in stem_compact:
                gained = 2.5
            elif pk.compact in dir_segments:
                gained = 2.0
            elif len(pk.compact) >= 4 and pk.compact in dir_compact:
                gained = 0.8
            if gained > 0:
                score += gained * w
                matched.append(pk.kw)

        if score <= 0:
            return 0.0, []
        return score * self._multiplier(path_lower), matched

    @staticmethod
    def _stem_info(path_lower: str):
        segments = path_lower.split("/")
        basename = segments[-1]
        stem = os.path.splitext(basename)[0]
        stem_tokens = {_compact(t) for t in _SPLIT_SEPARATORS_RE.split(stem) if t}
        dir_segments = {_compact(s) for s in segments[:-1]}
        dir_compact = _compact("/".join(segments[:-1]))
        path_noext = os.path.splitext(path_lower)[0]
        return basename, _compact(stem), stem_tokens, dir_segments, dir_compact, path_noext

    def _multiplier(self, path_lower: str) -> float:
        basename = path_lower.rsplit("/", 1)[-1]
        ext = os.path.splitext(basename)[1]
        if basename in _METADATA_BASENAMES:
            ext_weight = 0.5
        elif ext in SOURCE_EXTENSIONS:
            ext_weight = 1.0
        elif ext in CONFIG_EXTENSIONS:
            ext_weight = 0.65
        elif ext in DOC_EXTENSIONS:
            ext_weight = 0.9 if self.docs_intent else 0.4
        else:
            ext_weight = 0.4
        category = _path_category(path_lower)
        cat_weight = 1.0
        if category == "test" and not self.test_intent:
            cat_weight = _CATEGORY_MULTIPLIER["test"]
        elif category == "docs" and not self.docs_intent:
            cat_weight = _CATEGORY_MULTIPLIER["docs"]
        elif category in ("example", "migration", "vendored", "generated"):
            cat_weight = _CATEGORY_MULTIPLIER[category]
        depth = path_lower.count("/")
        depth_weight = max(0.85, 1.0 - 0.015 * max(0, depth - 4))
        return ext_weight * cat_weight * depth_weight


def score_file_path(
    path: str,
    keywords: List[str],
    *,
    issue_text: Optional[str] = None,
    test_intent: Optional[bool] = None,
    docs_intent: Optional[bool] = None,
) -> Tuple[float, List[str]]:
    """Score relevance of a file path based on matching keywords.

    Filename-stem matches outrank directory matches; tests/docs/examples/
    vendored/generated paths are deprioritized unless the issue is about them.

    Returns:
        Tuple[float, List[str]]: (score, matched_keywords)
    """
    scorer = _PathScorer(keywords, issue_text=issue_text, test_intent=test_intent, docs_intent=docs_intent)
    return scorer.score(path)


_ENTRYPOINT_STEMS = {"main": 0, "app": 0, "__main__": 1, "cli": 1, "server": 1, "index": 1,
                     "manage": 2, "core": 2, "lib": 2, "mod": 2, "__init__": 3, "setup": 4}


def rank_relevant_files(
    file_tree: List[str],
    keywords: List[str],
    top_n: int = 5,
    *,
    mentioned_paths: Optional[List[str]] = None,
    issue_text: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Find top relevant files in file tree matching issue keywords.

    Args:
        file_tree: Repository file paths.
        keywords: Ranked keywords (e.g. from :func:`extract_keywords`).
        top_n: Max results.
        mentioned_paths: Paths explicitly referenced in the issue (raw or
            resolved).  Those that exist in the tree are ranked first.
        issue_text: Optional raw issue text; used to auto-detect path mentions
            (when ``mentioned_paths`` is None) and test/docs intent.

    Returns list of dicts with keys ``path``, ``score``, ``matched_keywords``,
    ``explicit_mention`` (bool).
    """
    if not file_tree or top_n <= 0:
        return []
    tree: List[str] = []
    seen_paths: Set[str] = set()
    for p in file_tree:
        if isinstance(p, str) and p and p not in seen_paths:
            seen_paths.add(p)
            tree.append(p)

    if mentioned_paths is None and issue_text:
        mentioned = extract_path_mentions(issue_text, tree)
    elif mentioned_paths:
        mentioned = resolve_path_mentions(mentioned_paths, tree)
    else:
        mentioned = []
    mention_rank = {p: i for i, p in enumerate(mentioned)}

    scorer = _PathScorer(keywords, issue_text=issue_text)
    scored: List[Dict[str, Any]] = []
    for path in tree:
        if path in mention_rank:
            continue
        score, matched = scorer.score(path)
        if score > 0:
            scored.append({
                "path": path,
                "score": round(score, 2),
                "matched_keywords": matched,
                "explicit_mention": False,
            })
    scored.sort(key=lambda x: (-x["score"], x["path"]))

    mention_entries: List[Dict[str, Any]] = []
    for path in mentioned:
        score, matched = scorer.score(path)
        mention_entries.append({
            "path": path,
            "score": round(score + EXPLICIT_MENTION_BOOST, 2),
            "matched_keywords": matched,
            "explicit_mention": True,
        })
    mention_entries.sort(key=lambda x: (-x["score"], mention_rank[x["path"]]))
    # Leave at least one slot for keyword-ranked files when there are any.
    pin_limit = top_n if not scored or top_n == 1 else max(1, top_n - 1)
    results = mention_entries[:pin_limit] + scored
    if len(results) < top_n:
        results += mention_entries[pin_limit:]

    if not results:
        # No keyword matched: offer likely entrypoints as structural candidates.
        fallback: List[Tuple[int, int, str]] = []
        for p in tree:
            if is_ignored_path(p):
                continue
            low = p.lower()
            ext = os.path.splitext(low)[1]
            if ext not in SOURCE_EXTENSIONS or _path_category(low) is not None:
                continue
            stem = os.path.splitext(low.rsplit("/", 1)[-1])[0]
            fallback.append((_ENTRYPOINT_STEMS.get(stem, 5), low.count("/"), p))
        fallback.sort()
        for _, _, candidate in fallback[:top_n]:
            results.append({
                "path": candidate,
                "score": 0.5,
                "matched_keywords": [ENTRYPOINT_KEYWORD],
                "explicit_mention": False,
            })

    return results[:top_n]


# ---------------------------------------------------------------------------
# Snippet extraction
# ---------------------------------------------------------------------------

_DEF_RE = re.compile(
    r"^\s*(?:(?:export|default|public|private|protected|internal|static|final|abstract|async|override"
    r"|virtual|inline|extern|unsafe|open|sealed|suspend|pub(?:\([^)]{0,30}\))?)\s+){0,6}"
    r"(?:def|class|function\*?|func|fn|interface|struct|enum|trait|type|const|let|var|val|module"
    r"|object|record|namespace|impl)\s+(?:\([^)]{0,80}\)\s*)?\*?\s*([A-Za-z_$][\w$]*)"
)
_ASSIGN_RE = re.compile(r"^\s*(?:self\.|this\.|cls\.)?([A-Za-z_$][\w$]*)\s*(?::\s*[^=\n]{1,80})?=(?!=)")
_CSTYLE_DEF_RE = re.compile(r"^\s*(?:[\w<>\[\]*&:,]+\s+){1,4}\*?([A-Za-z_]\w*)\s*\(")
_NOT_DEF_PREFIXES = ("return ", "else", "new ", "await ", "throw ", "yield ", "case ", "print",
                     "echo ", "raise ", "assert ", "if ", "elif ", "while ", "for ", "not ", "delete ",
                     "with ", "except ", "catch", "from ", "import ", "#", "//", "*", "/*")


def _split_lines(content: str) -> List[str]:
    """Split text into lines exactly as GitHub numbers them (``\\n``, ``\\r\\n``, ``\\r``)."""
    if not content:
        return []
    text = content.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _defined_name(line: str) -> Optional[str]:
    head = line[:400]
    m = _DEF_RE.match(head)
    if m:
        return m.group(1).lower()
    stripped = head.lstrip()
    if stripped.startswith(_NOT_DEF_PREFIXES):
        return None
    m = _ASSIGN_RE.match(head)
    if m:
        return m.group(1).lower()
    m = _CSTYLE_DEF_RE.match(head)
    if m and head.rstrip().endswith(("{", ")", ":")):
        return m.group(1).lower()
    return None


def _format_line(num: int, text: str, width: int, max_chars: int) -> str:
    if max_chars and len(text) > max_chars:
        text = text[:max_chars] + " … [truncated]"
    return f"{num:>{width}} | {text}"


def _word_boundary_regex(kw: str) -> "re.Pattern[str]":
    return re.compile(r"(?<![A-Za-z0-9_$])" + re.escape(kw) + r"(?![A-Za-z0-9_$])")


def extract_evidence_snippets(
    file_content: str,
    keywords: List[str],
    max_snippets: int = 2,
    window_lines: int = 6,
    *,
    max_total_lines: Optional[int] = None,
    max_line_chars: int = MAX_SNIPPET_LINE_CHARS,
    fallback_lines: int = 15,
) -> List[Dict[str, Any]]:
    """Extract bounded code snippet windows with exact line numbers matching keywords.

    Line numbers are 1-indexed and match GitHub's ``#L`` anchors.  Overlapping
    windows are merged; windows around definitions of matched identifiers are
    preferred.  A snippet is ``verified`` only if it contains an issue keyword
    on a word boundary; otherwise it is ``inferred``.  When nothing matches,
    the top of the file is returned as a single ``inferred`` snippet.

    Returns:
        List of dicts (best first): {
            "start_line": int,
            "end_line": int,
            "snippet": str,
            "matched_keywords": List[str],
            "confidence_type": "verified" | "inferred",
            "verified_keywords": List[str],   # word-boundary matches in window
            "match_lines": List[int],         # lines containing verified matches
            "has_definition": bool,
        }
    """
    if not file_content or not isinstance(file_content, str) or not file_content.strip():
        return []
    lines = _split_lines(file_content)
    total_lines = len(lines)
    if total_lines == 0:
        return []
    max_snippets = max(1, int(max_snippets))
    window_lines = max(0, int(window_lines))
    window_size = 2 * window_lines + 1
    max_window = window_size + window_lines
    if max_total_lines is None:
        max_total_lines = max_snippets * window_size + window_lines
    max_total_lines = max(1, int(max_total_lines))
    width = max(4, len(str(total_lines)))

    # Prepare keywords: (kw, weight, boundary_regex)
    prepared: List[Tuple[str, float, Any]] = []
    seen: Set[str] = set()
    for kw in keywords or []:
        if not isinstance(kw, str):
            continue
        k = kw.strip().lower()
        if len(k) < 2 or k in seen or k == ENTRYPOINT_KEYWORD:
            continue
        seen.add(k)
        rank_w = 1.0 / (1.0 + 0.08 * len(prepared))
        prepared.append((k, rank_w * min(len(k), 20), _word_boundary_regex(k)))
    kw_rank = {k: i for i, (k, _, _) in enumerate(prepared)}

    # Score lines
    strong_by_line: Dict[int, List[str]] = {}
    weak_by_line: Dict[int, List[str]] = {}
    candidates: List[Tuple[float, int, bool]] = []  # (score, line_no, is_definition)
    for idx, line in enumerate(lines):
        if not line:
            continue
        line_lower = line.lower()
        strong: List[str] = []
        weak: List[str] = []
        score = 0.0
        for k, w, rx in prepared:
            if k in line_lower:
                if rx.search(line_lower):
                    strong.append(k)
                    score += w
                else:
                    weak.append(k)
                    score += 0.25 * w
        if not strong and not weak:
            continue
        line_no = idx + 1
        is_def = False
        if strong:
            strong_by_line[line_no] = strong
            name = _defined_name(line)
            if name and name in strong:
                is_def = True
                score *= 3.0
        if weak:
            weak_by_line[line_no] = weak
        candidates.append((score, line_no, is_def))

    windows: List[Dict[str, Any]] = []
    total_used = 0
    if candidates:
        any_strong = bool(strong_by_line)
        candidates.sort(key=lambda c: (-c[0], c[1]))
        for score, line_no, is_def in candidates[:300]:
            if any_strong and line_no not in strong_by_line:
                continue
            if is_def:
                before = min(2, window_lines)
                start, end = line_no - before, line_no + (window_size - 1 - before)
            else:
                start, end = line_no - window_lines, line_no + window_lines
            start, end = max(1, start), min(total_lines, end)

            merged = False
            for win in windows:
                if start <= win["end"] + 1 and end >= win["start"] - 1:
                    new_start, new_end = min(start, win["start"]), max(end, win["end"])
                    extra = (new_end - new_start) - (win["end"] - win["start"])
                    if extra == 0:
                        merged = True
                    elif (new_end - new_start + 1) <= max_window and total_used + extra <= max_total_lines:
                        win["start"], win["end"] = new_start, new_end
                        total_used += extra
                        merged = True
                    else:
                        merged = True  # overlapping but no room: anchor already shown nearby
                    if line_no >= win["start"] and line_no <= win["end"]:
                        win["is_def"] = win["is_def"] or is_def
                    break
            if merged:
                continue
            if len(windows) >= max_snippets:
                continue
            remaining = max_total_lines - total_used
            length = end - start + 1
            if length > remaining:
                if remaining < 3:
                    continue
                # Trim around the anchor line to fit the remaining budget.
                lead = min(2, remaining // 4) if is_def else (remaining - 1) // 2
                start = max(1, line_no - lead)
                end = start + remaining - 1
                if end > total_lines:
                    end = total_lines
                    start = max(1, end - remaining + 1)
                length = end - start + 1
            windows.append({"start": start, "end": end, "score": score, "is_def": is_def})
            total_used += length

    # Windows may have grown into each other: merge any that now overlap.
    windows.sort(key=lambda w: w["start"])
    combined: List[Dict[str, Any]] = []
    for win in windows:
        if combined and win["start"] <= combined[-1]["end"]:
            last = combined[-1]
            last["end"] = max(last["end"], win["end"])
            last["score"] = max(last["score"], win["score"])
            last["is_def"] = last["is_def"] or win["is_def"]
        else:
            combined.append(win)
    windows = combined

    snippets: List[Dict[str, Any]] = []
    for win in windows:
        start, end = win["start"], win["end"]
        verified: Set[str] = set()
        weak_set: Set[str] = set()
        match_lines: List[int] = []
        for n in range(start, end + 1):
            if n in strong_by_line:
                verified.update(strong_by_line[n])
                match_lines.append(n)
            if n in weak_by_line:
                weak_set.update(weak_by_line[n])
        verified_list = sorted(verified, key=lambda k: kw_rank.get(k, 1_000))
        weak_list = sorted(weak_set - verified, key=lambda k: kw_rank.get(k, 1_000))
        snippet_text = "\n".join(
            _format_line(n, lines[n - 1], width, max_line_chars) for n in range(start, end + 1)
        )
        snippets.append({
            "start_line": start,
            "end_line": end,
            "snippet": snippet_text,
            "matched_keywords": verified_list + weak_list,
            "confidence_type": "verified" if verified_list else "inferred",
            "verified_keywords": verified_list,
            "match_lines": match_lines[:20],
            "has_definition": bool(win["is_def"]),
            "_score": win["score"],
        })
    snippets.sort(key=lambda s: (-s["_score"], s["start_line"]))
    for s in snippets:
        s.pop("_score", None)

    # If no lines matched keywords directly, return the head of the file as inferred
    if not snippets:
        end = min(total_lines, max(1, fallback_lines))
        snippets.append({
            "start_line": 1,
            "end_line": end,
            "snippet": "\n".join(
                _format_line(i, lines[i - 1], width, max_line_chars) for i in range(1, end + 1)
            ),
            "matched_keywords": [],
            "confidence_type": "inferred",
            "verified_keywords": [],
            "match_lines": [],
            "has_definition": False,
        })

    return snippets


# ---------------------------------------------------------------------------
# Evidence assembly
# ---------------------------------------------------------------------------

_UNAVAILABLE_TEXT = "(Source content unavailable: binary, exceeded 60KB limit, or not found on branch)"


def _fetch_content(client: Any, owner: str, repo: str, path: str, branch: str) -> Tuple[Optional[str], Optional[str]]:
    """Fetch file content, never raising.  Returns (content, error_message)."""
    fetch = getattr(client, "get_file_content", None) or getattr(client, "fetch_file_content", None)
    if fetch is None:
        return None, "client has no file content method"
    try:
        content = fetch(owner, repo, path, branch=branch)
    except Exception as exc:  # one failing file must not abort the whole analysis
        return None, f"{type(exc).__name__}: {str(exc)[:200]}"
    if content is not None and not isinstance(content, str):
        if isinstance(content, bytes):
            try:
                content = content.decode("utf-8")
            except UnicodeDecodeError:
                return None, "binary content"
        else:
            content = str(content)
    if content is not None and "\x00" in content[:8000]:
        return None, "binary content"
    return content, None


def _clean_matched(matched: Sequence[str]) -> List[str]:
    return [m for m in matched if m and m != ENTRYPOINT_KEYWORD]


def build_repository_evidence(
    client: Any,
    owner: str,
    repo: str,
    branch: Optional[str],
    ranked_files: List[Dict[str, Any]],
    keywords: List[str],
    *,
    default_branch: Optional[str] = None,
    max_files: int = DEFAULT_MAX_EVIDENCE_FILES,
    max_workers: int = 4,
    max_snippets: int = 2,
    window_lines: int = 6,
) -> List[Dict[str, Any]]:
    """Fetch file contents and compile verified evidence for top ranked files.

    One failing fetch never aborts the batch; paths are de-duplicated and the
    number of fetched files is bounded by ``max_files``.  Files are fetched
    concurrently (``max_workers``) but results keep the ranking order.
    """
    ref = branch or default_branch or "main"
    unique: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for info in ranked_files or []:
        if not isinstance(info, dict):
            continue
        path = info.get("path")
        if not isinstance(path, str) or not path or path in seen:
            continue
        seen.add(path)
        unique.append(info)
        if len(unique) >= max(0, max_files):
            break
    if not unique:
        return []

    paths = [info["path"] for info in unique]
    if sys.platform == "emscripten":  # Pyodide (in-browser build): no threads
        max_workers = 1
    if max_workers and max_workers > 1 and len(paths) > 1:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(paths))) as pool:
            fetched = list(pool.map(lambda p: _fetch_content(client, owner, repo, p, ref), paths))
    else:
        fetched = [_fetch_content(client, owner, repo, p, ref) for p in paths]

    evidence_list: List[Dict[str, Any]] = []
    for file_info, (content, error) in zip(unique, fetched):
        path = file_info["path"]
        matched_kws = list(file_info.get("matched_keywords", []) or [])
        real_matched = _clean_matched(matched_kws)
        explicit = bool(file_info.get("explicit_mention", False))
        score = file_info.get("score", 0.0)

        if content is None:
            why = (
                f"Path matched issue keywords ({', '.join(real_matched)}), but file content was not retrievable."
                if real_matched else "Structural candidate; content not retrievable."
            )
            if explicit:
                why = "Explicitly referenced in the issue; file content was not retrievable."
            evidence_list.append({
                "path": path,
                "score": score,
                "matched_keywords": matched_kws,
                "has_content": False,
                "total_lines": 0,
                "start_line": 1,
                "end_line": 1,
                "snippet": _UNAVAILABLE_TEXT,
                "code_snippet": _UNAVAILABLE_TEXT,
                "confidence_type": "inferred",
                "relationship": "INFERRED",
                "why_relevant": why,
                "why_related": why,
                "explicit_mention": explicit,
                "verified_keywords": [],
                "match_lines": [],
                "snippets": [],
                "fetch_error": error,
            })
            continue

        try:
            snippets = extract_evidence_snippets(
                content, keywords, max_snippets=max_snippets, window_lines=window_lines
            )
        except Exception as exc:  # defensive: never let one file break the batch
            snippets = []
            error = f"snippet extraction failed: {type(exc).__name__}"
        primary = snippets[0] if snippets else None
        conf_type = primary["confidence_type"] if primary else "inferred"
        rel_type = "VERIFIED" if conf_type == "verified" else "INFERRED"
        if primary:
            snip_text = primary["snippet"]
        elif not content.strip():
            snip_text = "(Empty file)"
        else:
            snip_text = "(No text preview available)"

        why_text = (
            f"Matches issue keywords: {', '.join(real_matched)}"
            if real_matched else "Structural entrypoint candidate"
        )
        if explicit:
            why_text = "Explicitly referenced in the issue. " + why_text
        if primary and conf_type == "verified" and primary.get("match_lines"):
            shown = ", ".join(f"`{k}`" for k in primary["verified_keywords"][:3])
            why_text += f" — {shown} found at L{primary['match_lines'][0]}"
        elif primary and real_matched:
            why_text += " — path match only; no identifier found in file content (inferred)"

        evidence_list.append({
            "path": path,
            "score": score,
            "matched_keywords": matched_kws,
            "has_content": True,
            "total_lines": len(_split_lines(content)),
            "start_line": primary["start_line"] if primary else 1,
            "end_line": primary["end_line"] if primary else 1,
            "snippet": snip_text,
            "code_snippet": snip_text,
            "confidence_type": conf_type,
            "relationship": rel_type,
            "why_relevant": why_text,
            "why_related": why_text,
            "explicit_mention": explicit,
            "verified_keywords": primary["verified_keywords"] if primary else [],
            "match_lines": primary["match_lines"] if primary else [],
            "snippets": snippets,
            "fetch_error": error,
        })

    return evidence_list


class RepositoryAnalyzer:
    """Keyword-based repository analyzer for grounding issue context."""

    def __init__(self, max_file_candidates: int = 4, max_snippet_lines: int = 80):
        self.max_file_candidates = max_file_candidates
        self.max_snippet_lines = max_snippet_lines

    def extract_keywords_and_mentions(
        self,
        title: str,
        body: str,
        labels: List[str]
    ) -> Tuple[List[str], List[str]]:
        """Extract high-value keywords and explicitly cited files."""
        keywords = extract_keywords(title, body, labels)
        combined_text = f"{_coerce_text(title)}\n{_coerce_text(body)}"
        mentioned_files = [
            p for p in extract_path_candidates(combined_text) if _has_known_extension(p)
        ]
        return keywords, mentioned_files

    def rank_candidate_files(
        self,
        file_tree: List[str],
        keywords: List[str],
        mentioned_files: Optional[List[str]] = None
    ) -> List[Tuple[str, float, str]]:
        """Rank repository files against issue keywords."""
        ranked_dicts = rank_relevant_files(
            file_tree, keywords, top_n=self.max_file_candidates, mentioned_paths=mentioned_files or []
        )
        results = []
        for d in ranked_dicts:
            matched = _clean_matched(d.get("matched_keywords", []))
            if d.get("explicit_mention"):
                reason = "Explicitly referenced in the issue"
                if matched:
                    reason += f"; matched issue keywords: {', '.join(matched)}"
            elif matched:
                reason = f"Matched issue keywords: {', '.join(matched)}"
            else:
                reason = "Structural relevance"
            results.append((d["path"], d["score"], reason))
        return results

    def extract_snippet_from_content(
        self,
        path: str,
        content: str,
        keywords: List[str],
        evidence_reason: str
    ) -> FileSnippet:
        """Extract line-numbered snippet matching keywords."""
        content = content or ""
        lines = _split_lines(content)
        total_lines = len(lines)
        snippets = extract_evidence_snippets(
            content, keywords, max_snippets=1, window_lines=max(1, self.max_snippet_lines // 2),
            max_total_lines=max(1, self.max_snippet_lines),
        )
        if snippets:
            s = snippets[0]
            return FileSnippet(
                path=path,
                content=s["snippet"],
                start_line=s["start_line"],
                end_line=s["end_line"],
                total_lines=total_lines,
                is_truncated=total_lines > (s["end_line"] - s["start_line"] + 1),
                evidence_reason=evidence_reason
            )
        end = min(total_lines, 20)
        width = max(4, len(str(total_lines)))
        preview = "\n".join(
            _format_line(i, lines[i - 1], width, MAX_SNIPPET_LINE_CHARS) for i in range(1, end + 1)
        )
        return FileSnippet(
            path=path,
            content=preview,
            start_line=1 if end else 0,
            end_line=end,
            total_lines=total_lines,
            is_truncated=total_lines > end,
            evidence_reason=evidence_reason
        )

    def retrieve_evidence(
        self,
        client: Any,
        owner: str,
        repo: str,
        file_tree: List[str],
        keywords: List[str],
        mentioned_files: Optional[List[str]] = None,
        default_branch: str = "main"
    ) -> List[FileSnippet]:
        """Retrieve evidence snippets for top candidate files."""
        ranked = self.rank_candidate_files(file_tree, keywords, mentioned_files)
        file_snippets: List[FileSnippet] = []
        seen: Set[str] = set()
        for path, _score, reason in ranked:
            if path in seen:
                continue
            seen.add(path)
            fetch = getattr(client, "fetch_file_content", None) or getattr(client, "get_file_content", None)
            if fetch is None:
                break
            try:
                content = fetch(owner, repo, path, ref=default_branch or "main")
            except TypeError:
                try:
                    content = fetch(owner, repo, path, branch=default_branch or "main")
                except Exception:
                    content = None
            except Exception:
                content = None
            if isinstance(content, str):
                try:
                    snippet = self.extract_snippet_from_content(path, content, keywords, reason)
                except Exception:
                    continue
                file_snippets.append(snippet)
        return file_snippets
