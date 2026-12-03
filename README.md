# IssueLens 🔎

**Paste a GitHub issue → get a beginner-friendly contribution guide grounded in the real code.**

[![CI](https://github.com/MAYANKKONTEY/issue-lens-helpe/actions/workflows/ci.yml/badge.svg)](https://github.com/MAYANKKONTEY/issue-lens-helpe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-red.svg)](https://streamlit.io/)

### ▶️ [Open IssueLens in your browser](https://mayankkontey.github.io/issue-lens-helpe/)
No install and no sign-up: it runs entirely in your browser. Add your own free Gemini key in the sidebar for AI guides.

IssueLens helps first-time open-source contributors understand an issue, find the files that matter, and prepare a pull request, without guessing or making up file names.

> **Analogy:** a generic chatbot is a tour guide who has never visited the city. IssueLens walks the actual streets first (the repository on GitHub), takes photos (line-numbered code snippets), and only then gives directions, labelling which directions are confirmed and which are educated guesses.

---

## What you get

| Tab | Contents |
|---|---|
| **Overview** | Plain-English explanation, plus what is *known* from the issue vs. *observed* in code vs. *only a hypothesis* |
| **Files & Evidence** | Real repository files with line-numbered snippets and links to GitHub (`#L95-L106`), marked *verified* or *inferred* |
| **Roadmap** | Investigation steps and a file-by-file implementation plan |
| **Tests** | Concrete test scenarios: input, expected output, where the test belongs |
| **PR Checklist** | Interactive checklist: files, tests to run, docs, regressions, PR hygiene |
| **Export** | Download the guide as Markdown or JSON |

Every result can be shared with a link: `https://<your-app>/?issue=owner/repo#123`.

## How it works

```mermaid
flowchart LR
    U[Issue URL] --> P[pipeline.py]
    P --> G[github_client.py<br/>issue, repo, tree, files<br/>retries + rate-limit aware]
    P --> A[analyzer.py<br/>keywords, stack traces, path mentions<br/>ranked files + line-numbered snippets]
    P --> E[ai_engine.py<br/>Gemma 4 via google-genai<br/>grounding filter + schema validation]
    P --> C[(Shared result cache)]
    P --> UI[app.py<br/>Streamlit UI]
```

**Grounding rules enforced in code, not only in the prompt:**
- A file the model suggests that is not in the repository tree is **removed** and listed as an unverified hypothesis.
- A file is only marked *verified* if a retrieved snippet actually contains an identifier from the issue (whole-word match).
- Issue text, comments and the README are fenced off as untrusted data, to resist prompt injection.

**Three modes, always labelled in the UI:**
- 🟢 **Live** uses the Gemma 4 model (needs `GEMINI_API_KEY`).
- 🧮 **Offline** is deterministic, built from retrieved evidence, and used when no key is set or the AI is unavailable.
- 📌 **Demo** shows pre-computed samples for instant exploration.

## Quick start (local)

```bash
git clone https://github.com/MAYANKKONTEY/issue-lens-helpe.git
```

```bash
cd issue-lens-helpe
```

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
```

```bash
pip install -r requirements.txt
```

```bash
cp .env.example .env   # then put your keys in .env
```

```bash
streamlit run app.py
```

Then open http://localhost:8501. The app works without any keys: offline mode and demo samples. Add keys for full AI analysis:

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemma 4 analysis. Get one at https://aistudio.google.com/apikey |
| `GITHUB_TOKEN` | Raises GitHub's limit from 60 to 5,000 requests/hour. **Required for a public deployment.** A fine-grained token with public read-only access is enough |
| `GEMMA_MODEL` | Model id (default `gemma-4-26b-a4b-it`) |

All other settings (cache TTL, per-user limits, AI concurrency) are documented in [`.env.example`](.env.example).

## Deploy it for everyone (24/7)

See **[DEPLOY.md](DEPLOY.md)** for step-by-step guides. There are two flavours:
- **Server version** (full app, shared cache, your server's Gemini key).
- **In-browser version** on GitHub Pages (`.github/workflows/pages.yml`): free, never sleeps, visitors bring their own key.

Hosting options:
- **Streamlit Community Cloud** (free, easiest).
- **Render**, using the included `render.yaml`.
- **Docker**, anywhere.
- **Hugging Face Spaces**.
- **GitHub Pages** (in-browser build, `scripts/build_web.py`).

**Built for 100–500 users on a single instance:**
- **Shared result cache:** popular issues are computed once and served instantly to everyone. Concurrent requests for the same issue share one computation.
- **Server-side keys never reach the browser.** Users may optionally bring their own Gemini key for their session only.
- **Per-session limits** (10 analyses/hour by default) and a **cap on concurrent AI calls**, with a friendly "busy, retry" message.
- **Automatic retries** on GitHub and Gemini hiccups, rate-limit-aware errors, and a health endpoint at `/_stcore/health`.

The practical ceiling is your **Gemini API quota**, not the server. See the capacity notes in DEPLOY.md.

## Development

```bash
pip install -r requirements-dev.txt
```

```bash
python -m pytest -q          # 300+ unit/integration tests, no network needed
```

```bash
ruff check .
```

```bash
python tests/e2e/run_e2e.py  # real-browser end-to-end test against a fake GitHub server (needs Playwright)
python tests/e2e/run_web_e2e.py  # boots the in-browser (GitHub Pages) build in Chromium
```

CI (`.github/workflows/ci.yml`) runs lint, tests on Python 3.10–3.13, a server smoke test, and a Docker build on every push.

### Project layout

```
app.py              Streamlit UI (no business logic)
pipeline.py         Orchestration, shared cache, quotas, AI concurrency, Markdown/JSON export
config.py           Settings from st.secrets / environment / .env
github_client.py    GitHub REST client (retries, rate limits, URL parsing)
analyzer.py         Keyword extraction, file ranking, evidence snippets
ai_engine.py        Gemma 4 prompt, retries, JSON repair, grounding enforcement
sample_data.py      Pre-computed demo samples
tests/              Unit, integration, Streamlit AppTest, e2e (browser), load scripts
docs/               Demo script, quality report, archived notes
```

## Limitations

- Public repositories only (a token with `repo` scope is needed for private ones).
- File ranking uses paths plus identifiers in the issue. A function living in an unrelated file name (e.g. `utils.py`) can be missed.
- Very large repositories are sampled (the tree is capped at 4,000 files, and files are capped at 60 KB).
- AI output is a starting point for investigation, not a verified fix. Always read the linked code.

## License

[MIT](LICENSE)
