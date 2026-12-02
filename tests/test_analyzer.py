"""Tests for analyzer.py: keyword extraction, path mentions, ranking, snippets, evidence."""

import random
import time

import pytest

from analyzer import (
    ENTRYPOINT_KEYWORD,
    MAX_KEYWORDS,
    RepositoryAnalyzer,
    build_repository_evidence,
    extract_evidence_snippets,
    extract_keywords,
    extract_keywords_with_weights,
    extract_path_candidates,
    extract_path_mentions,
    is_ignored_path,
    rank_relevant_files,
    resolve_path_mentions,
    score_file_path,
)


# ---------------------------------------------------------------------------
# Keyword extraction
# ---------------------------------------------------------------------------

class TestExtractKeywords:
    def test_none_and_empty_inputs(self):
        assert extract_keywords(None, None, None) == []
        assert extract_keywords("", "", []) == []
        assert extract_keywords_with_weights(None, None) == []

    def test_backtick_identifiers_rank_first(self):
        kws = extract_keywords(
            "Something is slow",
            "The function `load_user_settings` is called twice by the scheduler when startup occurs.",
        )
        assert kws[0] == "load_user_settings"
        # snake_case parts are also included, full identifier kept
        assert "settings" in kws

    def test_fenced_code_identifiers(self):
        body = "Example:\n\n```python\nclient = HttpSessionPool(max_retries=3)\n```\n"
        kws = extract_keywords("Pool leaks", body)
        assert "httpsessionpool" in kws
        assert "max_retries" in kws

    def test_python_traceback_frames(self):
        body = (
            "```\nTraceback (most recent call last):\n"
            '  File "src/pkg/loader.py", line 12, in parse_config\n'
            "    raise KeyError(name)\n"
            "KeyError: 'name'\n```"
        )
        kws = extract_keywords("Crash on start", body)
        assert "src/pkg/loader.py" in kws
        assert "loader.py" in kws
        assert "parse_config" in kws
        assert "keyerror" in kws
        # traceback paths/functions are the strongest signals
        assert kws.index("src/pkg/loader.py") < kws.index("keyerror")

    def test_absolute_traceback_paths_are_reduced(self):
        body = 'File "/home/me/.venv/lib/python3.11/site-packages/requests/adapters.py", line 5, in send'
        kws = extract_keywords("x", body)
        assert "adapters.py" in kws
        assert not any(k.startswith("home/") or "/home/" in k for k in kws)

    def test_js_stack_frames(self):
        body = "TypeError: x is undefined\n    at renderWidget (src/ui/widget.js:10:5)\n    at src/ui/index.js:3:1"
        kws = extract_keywords("UI crash", body)
        assert "renderwidget" in kws
        assert "widget.js" in kws
        assert "src/ui/widget.js" in kws
        assert "typeerror" in kws

    def test_dotted_camel_snake_splitting(self):
        kws = extract_keywords("Deprecate JSON_AS_ASCII in config.py",
                               "Calling `app.json.ensure_ascii` should be preferred over `UserSessionManager`.")
        for expected in ("config.py", "app.json.ensure_ascii", "json_as_ascii", "ensure_ascii",
                         "json", "usersessionmanager", "session", "manager"):
            assert expected in kws, expected

    def test_self_prefix_is_stripped(self):
        kws = extract_keywords("x", "`self.cache_backend.flush` fails")
        assert "cache_backend.flush" in kws
        assert not any(k.startswith("self.") for k in kws)

    def test_custom_error_classes(self):
        kws = extract_keywords("Raises ConfigLoadError on empty file", "")
        assert "configloaderror" in kws

    def test_cli_flags(self):
        kws = extract_keywords("Flag ignored", "Running `tool --dry-run` and also --max-workers=4 does nothing")
        assert "dry-run" in kws and "dry_run" in kws
        assert "max_workers" in kws

    def test_noise_filtered(self):
        body = (
            "See https://example.com/some/very_long_path_here for details. Commit 3f2a9b1c4d5e. "
            "Version 2.3.1 and 12345. The the the a an."
        )
        kws = extract_keywords("", body)
        assert "12345" not in kws
        assert "3f2a9b1c4d5e" not in kws
        assert "2.3.1" not in kws
        assert not any("example.com" in k or "very_long_path_here" in k for k in kws)
        assert "the" not in kws
        assert all(len(k) >= 3 for k in kws)

    def test_html_comments_from_templates_ignored(self):
        body = "<!-- Describe the frobnicator_template_hint here -->\nThe `real_identifier` breaks."
        kws = extract_keywords("", body)
        assert "real_identifier" in kws
        assert "frobnicator_template_hint" not in kws

    def test_dedupe_and_lowercase(self):
        kws = extract_keywords("UserService userservice USERSERVICE", "`UserService`")
        assert kws.count("userservice") == 1
        assert all(k == k.lower() for k in kws)

    def test_bounded_and_deterministic(self):
        body = " ".join(f"identifier_{chr(97 + i % 26)}{i}_name" for i in range(200))
        a = extract_keywords("t", body)
        b = extract_keywords("t", body)
        assert a == b
        assert len(a) <= MAX_KEYWORDS
        assert len(extract_keywords("t", body, max_keywords=5)) == 5

    def test_weights_sorted_descending(self):
        weighted = extract_keywords_with_weights("Fix `parse_header`", "parse header plain words here")
        weights = [w for _, w in weighted]
        assert weights == sorted(weights, reverse=True)

    def test_labels_dicts_and_strings(self):
        kws = extract_keywords("x", "", [{"name": "area/serializer"}, "component: router"])
        assert "serializer" in kws and "router" in kws

    def test_huge_body_is_fast(self):
        body = ("word_" * 20000) + ("`a` " * 5000) + ('File "' * 3000) + ("<!--" * 3000) + ("at " * 5000)
        start = time.perf_counter()
        extract_keywords("title", body * 3)
        assert time.perf_counter() - start < 1.0

    def test_pathological_path_token_is_fast(self):
        body = "/".join(["ab"] * 10000) + ".py " + "a" * 50000
        start = time.perf_counter()
        extract_keywords("x", body)
        extract_path_candidates(body)
        assert time.perf_counter() - start < 1.0


# ---------------------------------------------------------------------------
# Ignored paths
# ---------------------------------------------------------------------------

class TestIgnoredPaths:
    @pytest.mark.parametrize("path", [
        "node_modules/package/index.js",
        "packages/web/node_modules/x/index.js",
        ".git/HEAD",
        "dist/bundle.min.js",
        "assets/logo.png",
        "build/lib/foo.py",
        "pkg/build/out.js",
        "venv/lib/python3.11/x.py",
        "env/bin/activate",
        "yarn.lock",
        "frontend/package-lock.json",
        "static/app.min.css",
        "src/__pycache__/m.cpython-311.pyc",
    ])
    def test_ignored(self, path):
        assert is_ignored_path(path)

    @pytest.mark.parametrize("path", [
        "src/flask/config.py",
        "src/rebuild/step.py",
        "tools/redist/pack.py",
        "src/environment/settings.py",
        "src/myenv/loader.py",
        "src/dev_env/loader.py",
        "src/buildinfo.py",
        "lib/vendors_list.py",
        "src/app/env.py",
    ])
    def test_not_ignored_segment_boundaries(self, path):
        assert not is_ignored_path(path)

    def test_fast_path_matches_documented_patterns(self):
        import analyzer
        samples = [
            "node_modules/a.js", "x/node_modules/a.js", "a/.git/HEAD", ".github/workflows/ci.yml",
            "vendor/x.go", "src/vendor/x.go", "src/vendors/x.go", "dist/a.js", "redist/a.js",
            "build/x", "rebuild/x", "src/build.py", ".next/x", "__pycache__/a.pyc", ".tox/x",
            ".venv/x", "venv/x", "myvenv/x", "env/x", ".env/x", "src/env/x.py", "env.py", ".env",
            "site-packages/x.py", "yarn.lock", "web/yarn.lock", "myyarn.lock", "go.sum", "Cargo.lock",
            "a.min.js", "a.min.css", "a.js.map", "img/a.PNG", "a.pyc", "src/main.py", "README.md",
        ]
        for path in samples:
            assert is_ignored_path(path) == bool(analyzer._IGNORED_RE.search(path)), path

    def test_windows_separators(self):
        assert is_ignored_path("node_modules\\x\\y.js")
        assert not is_ignored_path("src\\pkg\\mod.py")


# ---------------------------------------------------------------------------
# Path mentions
# ---------------------------------------------------------------------------

TREE = [
    "src/flask/app.py",
    "src/flask/config.py",
    "src/flask/json/provider.py",
    "src/flask/json/__init__.py",
    "src/flask/helpers.py",
    "tests/test_config.py",
    "tests/test_json.py",
    "examples/tutorial/flaskr/config.py",
    "docs/config.rst",
    "README.md",
]


class TestPathMentions:
    def test_exact_and_suffix(self):
        text = "Bug in src/flask/config.py and also flask/json/provider.py"
        assert extract_path_mentions(text, TREE) == ["src/flask/config.py", "src/flask/json/provider.py"]

    def test_bare_filename_unique_primary(self):
        # config.py exists in src/ and examples/, but only one non-example match
        assert extract_path_mentions("Look at `config.py`", TREE) == ["src/flask/config.py"]

    def test_nonexistent_not_returned(self):
        assert extract_path_mentions("see src/flask/missing.py and other.ts", TREE) == []

    def test_traceback_absolute_path_resolves(self):
        text = 'File "/home/u/proj/src/flask/helpers.py", line 3, in get_root_path'
        assert extract_path_mentions(text, TREE) == ["src/flask/helpers.py"]

    def test_github_blob_url(self):
        text = "https://github.com/pallets/flask/blob/main/src/flask/app.py#L120"
        assert extract_path_mentions(text, TREE) == ["src/flask/app.py"]

    def test_diff_prefix_and_dot_slash(self):
        assert resolve_path_mentions(["a/src/flask/app.py", "./README.md"], TREE) == [
            "src/flask/app.py", "README.md"]

    def test_empty_inputs(self):
        assert extract_path_mentions(None, TREE) == []
        assert extract_path_mentions("src/flask/app.py", []) == []


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

class TestRanking:
    def test_mentioned_paths_rank_first(self):
        kws = ["config", "flask", "json"]
        ranked = rank_relevant_files(TREE, kws, top_n=4, mentioned_paths=["src/flask/helpers.py"])
        assert ranked[0]["path"] == "src/flask/helpers.py"
        assert ranked[0]["explicit_mention"] is True
        assert all(r["explicit_mention"] is False for r in ranked[1:])

    def test_issue_text_mentions_autodetected(self):
        ranked = rank_relevant_files(TREE, ["json"], top_n=3, issue_text="Broken in src/flask/helpers.py")
        assert ranked[0]["path"] == "src/flask/helpers.py"

    def test_mentions_leave_room_for_keyword_matches(self):
        mentions = ["src/flask/app.py", "src/flask/helpers.py", "README.md"]
        ranked = rank_relevant_files(TREE, ["provider"], top_n=3, mentioned_paths=mentions)
        assert "src/flask/json/provider.py" in [r["path"] for r in ranked]

    def test_stem_beats_directory(self):
        tree = ["src/config/loader.py", "src/app/config.py"]
        ranked = rank_relevant_files(tree, ["config"], top_n=2)
        assert ranked[0]["path"] == "src/app/config.py"

    def test_exact_identifier_equals_stem(self):
        tree = ["src/user_service.py", "src/user_service_helpers.py", "src/service.py"]
        ranked = rank_relevant_files(tree, ["userservice"], top_n=3)
        assert ranked[0]["path"] == "src/user_service.py"

    def test_dotted_module_maps_to_path(self):
        ranked = rank_relevant_files(TREE, ["flask.json.provider"], top_n=1)
        assert ranked[0]["path"] == "src/flask/json/provider.py"

    def test_tests_deprioritized(self):
        ranked = rank_relevant_files(TREE, ["config"], top_n=5)
        paths = [r["path"] for r in ranked]
        assert paths[0] == "src/flask/config.py"
        assert paths.index("src/flask/config.py") < paths.index("tests/test_config.py")
        assert paths.index("src/flask/config.py") < paths.index("examples/tutorial/flaskr/config.py")

    def test_tests_allowed_with_test_intent(self):
        tree = ["src/parser.py", "tests/test_parser.py"]
        plain = dict((r["path"], r["score"]) for r in rank_relevant_files(tree, ["parser"], top_n=2))
        intent = dict((r["path"], r["score"]) for r in rank_relevant_files(
            tree, ["parser", "pytest"], top_n=2))
        assert intent["tests/test_parser.py"] > plain["tests/test_parser.py"]

    def test_docs_deprioritized_unless_docs_intent(self):
        tree = ["src/pkg/routing.py", "docs/routing.md"]
        assert rank_relevant_files(tree, ["routing"], top_n=2)[0]["path"] == "src/pkg/routing.py"
        s_plain, _ = score_file_path("docs/routing.md", ["routing"])
        s_docs, _ = score_file_path("docs/routing.md", ["routing", "documentation"])
        assert s_docs > s_plain

    def test_source_preferred_over_config_and_markdown(self):
        tree = ["config/settings.yaml", "notes/settings.md", "src/settings.py"]
        assert rank_relevant_files(tree, ["settings"], top_n=3)[0]["path"] == "src/settings.py"

    def test_deterministic_tie_break_by_path(self):
        tree = ["b/widget.py", "a/widget.py", "c/widget.py"]
        ranked = rank_relevant_files(tree, ["widget"], top_n=3)
        assert [r["path"] for r in ranked] == ["a/widget.py", "b/widget.py", "c/widget.py"]

    def test_ignored_and_duplicates(self):
        tree = ["node_modules/config/index.js", "src/config.js", "src/config.js", None]
        ranked = rank_relevant_files(tree, ["config"], top_n=5)
        assert [r["path"] for r in ranked] == ["src/config.js"]

    def test_fallback_entrypoints(self):
        tree = ["docs/index.md", "src/pkg/util.py", "main.py", "tests/test_x.py"]
        ranked = rank_relevant_files(tree, ["zzzunmatched"], top_n=2)
        assert ranked[0]["path"] == "main.py"
        assert ranked[0]["matched_keywords"] == [ENTRYPOINT_KEYWORD]
        assert all(not r["path"].startswith(("docs/", "tests/")) for r in ranked)

    def test_empty_inputs(self):
        assert rank_relevant_files([], ["x"]) == []
        assert rank_relevant_files(["a.py"], ["x"], top_n=0) == []

    def test_score_file_path_compat(self):
        score, matched = score_file_path("src/flask/config.py", ["config", "flask"])
        assert score > 0 and matched == ["config", "flask"]
        assert score_file_path("node_modules/x/config.js", ["config"]) == (0.0, [])

    def test_performance_5000_paths_25_keywords(self):
        rnd = random.Random(42)
        words = ["auth", "config", "user", "service", "router", "model", "view", "util", "core",
                 "api", "client", "server", "handler", "parser", "cache", "db", "session"]
        tree = []
        for i in range(5000):
            depth = rnd.randint(1, 6)
            dirs = "/".join(rnd.choice(words) for _ in range(depth))
            tree.append(f"{dirs}/{rnd.choice(words)}_{i}.{rnd.choice(['py', 'js', 'ts', 'md', 'json'])}")
        keywords = [f"{rnd.choice(words)}_{rnd.choice(words)}" for _ in range(15)] + words[:10]
        assert len(keywords) == 25
        start = time.perf_counter()
        ranked = rank_relevant_files(tree, keywords, top_n=10, issue_text="some text about auth_service")
        elapsed = time.perf_counter() - start
        assert ranked
        assert elapsed < 0.5, f"ranking took {elapsed:.3f}s"


# ---------------------------------------------------------------------------
# Snippets
# ---------------------------------------------------------------------------

def _make_file(n: int, inserts: dict, newline: str = "\n") -> str:
    lines = [inserts.get(i, f"# filler line {i}") for i in range(1, n + 1)]
    return newline.join(lines) + newline


class TestSnippets:
    def test_exact_line_numbers(self):
        content = _make_file(200, {95: "def handle_proxy_auth(request):"})
        snips = extract_evidence_snippets(content, ["handle_proxy_auth"], max_snippets=1, window_lines=3)
        s = snips[0]
        assert s["confidence_type"] == "verified"
        assert 95 in s["match_lines"]
        assert "  95 | def handle_proxy_auth(request):" in s["snippet"].split("\n")
        first = s["snippet"].split("\n")[0]
        assert first.startswith(f"{s['start_line']:>4} | ")
        assert s["end_line"] - s["start_line"] + 1 == len(s["snippet"].split("\n"))

    def test_line_numbers_match_source(self):
        content = _make_file(50, {10: "x = target_name()", 40: "y = target_name"})
        for s in extract_evidence_snippets(content, ["target_name"], max_snippets=2, window_lines=2):
            for row in s["snippet"].split("\n"):
                num, text = row.split(" | ", 1)
                assert content.split("\n")[int(num) - 1] == text

    def test_crlf_and_cr(self):
        for nl in ("\r\n", "\r"):
            content = _make_file(30, {12: "value = compute_total()"}, newline=nl)
            s = extract_evidence_snippets(content, ["compute_total"], window_lines=1)[0]
            assert (s["start_line"], s["end_line"]) == (11, 13)
            assert "\r" not in s["snippet"]
            assert "  12 | value = compute_total()" in s["snippet"]

    def test_form_feed_does_not_shift_lines(self):
        # str.splitlines() would split on \x0c / \x0b and break GitHub line numbers
        content = "a = 1\x0c\nb = 2\nc = special_marker\n"
        s = extract_evidence_snippets(content, ["special_marker"], window_lines=0)[0]
        assert s["start_line"] == 3

    def test_tabs_preserved(self):
        content = "def f():\n\treturn tab_value\n"
        s = extract_evidence_snippets(content, ["tab_value"], window_lines=0)[0]
        assert s["snippet"] == "   2 | \treturn tab_value"

    def test_merge_overlapping_windows(self):
        content = _make_file(100, {50: "a = merge_key", 53: "b = merge_key"})
        snips = extract_evidence_snippets(content, ["merge_key"], max_snippets=2, window_lines=4)
        assert len(snips) == 1
        assert snips[0]["start_line"] <= 49 and snips[0]["end_line"] >= 54
        assert snips[0]["match_lines"] == [50, 53]

    def test_non_overlapping_windows_and_no_duplicate_lines(self):
        content = _make_file(300, {20: "use far_key", 250: "use far_key"})
        snips = extract_evidence_snippets(content, ["far_key"], max_snippets=2, window_lines=3)
        assert len(snips) == 2
        ranges = sorted((s["start_line"], s["end_line"]) for s in snips)
        assert ranges[0][1] < ranges[1][0]

    def test_prefers_definition(self):
        content = _make_file(120, {
            10: "result = build_index(data)",
            80: "def build_index(items):",
            81: "    return sorted(items)",
        })
        s = extract_evidence_snippets(content, ["build_index"], max_snippets=1, window_lines=3)[0]
        assert s["has_definition"] is True
        assert s["start_line"] <= 80 <= s["end_line"]

    def test_js_const_definition(self):
        content = _make_file(60, {5: "renderList(items)", 40: "export const renderList = (items) => {"})
        s = extract_evidence_snippets(content, ["renderlist"], max_snippets=1, window_lines=2)[0]
        assert 40 in s["match_lines"] and s["has_definition"]

    def test_bounded_total_lines(self):
        inserts = {i: "hit = bounded_kw" for i in range(10, 1000, 40)}
        content = _make_file(1000, inserts)
        snips = extract_evidence_snippets(content, ["bounded_kw"], max_snippets=3, window_lines=5,
                                          max_total_lines=20)
        total = sum(s["end_line"] - s["start_line"] + 1 for s in snips)
        assert total <= 20
        assert len(snips) <= 3

    def test_verified_requires_word_boundary(self):
        content = "class MyJSONEncoder:\n    pass\n"
        s = extract_evidence_snippets(content, ["json"], window_lines=1)[0]
        assert s["confidence_type"] == "inferred"
        assert s["verified_keywords"] == []
        s2 = extract_evidence_snippets("import json\n", ["json"], window_lines=1)[0]
        assert s2["confidence_type"] == "verified"

    def test_no_match_returns_inferred_head(self):
        content = _make_file(40, {})
        snips = extract_evidence_snippets(content, ["nothing_matches_here"])
        assert len(snips) == 1
        assert snips[0]["confidence_type"] == "inferred"
        assert (snips[0]["start_line"], snips[0]["end_line"]) == (1, 15)
        assert snips[0]["matched_keywords"] == []

    def test_empty_content(self):
        assert extract_evidence_snippets("", ["x"]) == []
        assert extract_evidence_snippets(None, ["x"]) == []
        assert extract_evidence_snippets("   \n\n", ["x"]) == []

    def test_long_lines_truncated(self):
        content = "minified_call(" + "x" * 5000 + ")\n"
        s = extract_evidence_snippets(content, ["minified_call"], window_lines=0)[0]
        assert len(s["snippet"]) < 400
        assert "[truncated]" in s["snippet"]
        assert s["confidence_type"] == "verified"

    def test_gutter_widens_for_large_files(self):
        content = _make_file(12000, {11000: "deep_marker = 1"})
        s = extract_evidence_snippets(content, ["deep_marker"], window_lines=0)[0]
        assert s["snippet"] == "11000 | deep_marker = 1"


# ---------------------------------------------------------------------------
# Evidence assembly
# ---------------------------------------------------------------------------

class FakeClient:
    def __init__(self, files, fail=()):
        self.files = files
        self.fail = set(fail)
        self.calls = []

    def get_file_content(self, owner, repo, path, ref=None, branch=None):
        self.calls.append((path, branch or ref))
        if path in self.fail:
            raise RuntimeError("network down")
        return self.files.get(path)

    fetch_file_content = get_file_content


class TestBuildEvidence:
    REQUIRED_KEYS = {"path", "score", "matched_keywords", "has_content", "total_lines", "start_line",
                     "end_line", "snippet", "code_snippet", "confidence_type", "relationship",
                     "why_relevant", "why_related"}

    def test_failure_does_not_abort_and_order_kept(self):
        client = FakeClient(
            {"a.py": "def alpha_func():\n    pass\n", "c.py": "x = 1\n"},
            fail={"b.py"},
        )
        ranked = [{"path": p, "score": 1.0, "matched_keywords": ["alpha_func"]} for p in ("a.py", "b.py", "c.py")]
        ev = build_repository_evidence(client, "o", "r", "dev", ranked, ["alpha_func"])
        assert [e["path"] for e in ev] == ["a.py", "b.py", "c.py"]
        for e in ev:
            assert self.REQUIRED_KEYS <= set(e)
        assert ev[0]["confidence_type"] == "verified" and ev[0]["relationship"] == "VERIFIED"
        assert ev[1]["has_content"] is False and "RuntimeError" in ev[1]["fetch_error"]
        assert ev[2]["confidence_type"] == "inferred"
        assert all(branch == "dev" for _, branch in client.calls)

    def test_dedupe_bound_and_default_branch(self):
        client = FakeClient({f"f{i}.py": "x\n" for i in range(20)})
        ranked = [{"path": "f0.py"}, {"path": "f0.py"}] + [{"path": f"f{i}.py"} for i in range(1, 20)]
        ev = build_repository_evidence(client, "o", "r", None, ranked, ["x"], default_branch="trunk", max_files=5)
        assert [e["path"] for e in ev] == ["f0.py", "f1.py", "f2.py", "f3.py", "f4.py"]
        assert {b for _, b in client.calls} == {"trunk"}

    def test_sequential_mode_and_entrypoint_reason(self):
        client = FakeClient({"main.py": "print('hi')\n"})
        ranked = [{"path": "main.py", "score": 0.5, "matched_keywords": [ENTRYPOINT_KEYWORD]}]
        ev = build_repository_evidence(client, "o", "r", "main", ranked, [], max_workers=1)
        assert ev[0]["why_relevant"] == "Structural entrypoint candidate"
        assert ev[0]["start_line"] == 1

    def test_binary_and_empty(self):
        client = FakeClient({"bin.dat": "\x00\x01\x02", "empty.py": ""})
        ranked = [{"path": "bin.dat"}, {"path": "empty.py"}]
        ev = build_repository_evidence(client, "o", "r", "main", ranked, ["x"])
        assert ev[0]["has_content"] is False
        assert ev[1]["has_content"] is True and ev[1]["confidence_type"] == "inferred"

    def test_explicit_mention_flag_propagates(self):
        client = FakeClient({"src/a.py": "def run_job():\n    pass\n"})
        ranked = [{"path": "src/a.py", "score": 30, "matched_keywords": [], "explicit_mention": True}]
        ev = build_repository_evidence(client, "o", "r", "main", ranked, ["run_job"])
        assert ev[0]["explicit_mention"] is True
        assert ev[0]["why_relevant"].startswith("Explicitly referenced in the issue")


class TestRepositoryAnalyzer:
    def test_end_to_end(self):
        client = FakeClient({
            "src/flask/config.py": "class Config(dict):\n    def from_envvar(self, name):\n        pass\n",
            "src/flask/app.py": "app = 1\n",
        })
        analyzer = RepositoryAnalyzer(max_file_candidates=2, max_snippet_lines=10)
        kws, mentions = analyzer.extract_keywords_and_mentions(
            "from_envvar broken", "See `src/flask/config.py`", ["bug"])
        assert "src/flask/config.py" in mentions
        assert "from_envvar" in kws
        snippets = analyzer.retrieve_evidence(client, "o", "r", TREE, kws, mentions, default_branch="main")
        assert snippets[0].path == "src/flask/config.py"
        assert snippets[0].start_line == 1
        assert "from_envvar" in snippets[0].content

    def test_fetch_exception_skipped(self):
        client = FakeClient({}, fail={"src/flask/config.py"})
        analyzer = RepositoryAnalyzer(max_file_candidates=1)
        assert analyzer.retrieve_evidence(client, "o", "r", TREE, ["config"]) == []

    def test_snippet_from_empty_content(self):
        snip = RepositoryAnalyzer().extract_snippet_from_content("a.py", "", ["x"], "r")
        assert snip.total_lines == 0 and snip.content == ""
