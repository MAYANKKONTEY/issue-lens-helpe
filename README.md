<div align="center">

<h1>🔎 IssueLens</h1>

<p><b>Paste a GitHub issue. Get a beginner-friendly contribution guide grounded in the real code.</b></p>

[![CI](https://github.com/MAYANKKONTEY/issue-lens-helpe/actions/workflows/ci.yml/badge.svg)](https://github.com/MAYANKKONTEY/issue-lens-helpe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10--3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemma 4](https://img.shields.io/badge/AI-Gemma%204-4285F4?logo=google&logoColor=white)](https://aistudio.google.com/apikey)

<h3><a href="https://mayankkontey.github.io/issue-lens-helpe/">▶️ Try it in your browser</a></h3>
<sub>No install, no sign-up. Runs entirely in your browser. Add your own free Gemini key in the sidebar for AI guides.</sub>

<p>
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-features">Features</a> ·
  <a href="#-how-it-works">How it works</a> ·
  <a href="#-deploy">Deploy</a> ·
  <a href="#-development">Development</a>
</p>

<img src="./assets/demo-result.png" alt="IssueLens analysing pallets/flask issue #5000: issue card, labels, metrics and the result tabs" width="100%">

</div>

---

## 💡 Why

GitHub issues are written for maintainers: full of shorthand, with no pointer to where the code lives in a repo of thousands of files. Paste one into a generic chatbot and it will happily invent file names that don't exist.

IssueLens reads the actual repository first, pulls line-numbered snippets, and only then writes the guide. Every claim is labelled as **known** (from the issue), **observed** (in the code) or **hypothesis** (a guess).

> **Analogy:** a generic chatbot is a tour guide who has never visited the city. IssueLens walks the streets first, takes photos, and only then gives directions, telling you which ones are confirmed.

## ✨ Features

- **Plain-English overview**: what the issue means, split into known / observed / hypothesis.
- **Files & evidence**: real repo files with line-numbered snippets and deep links (`#L95-L106`), marked *verified* or *inferred*.
- **Roadmap**: investigation steps plus a file-by-file implementation plan.
- **Test specs**: concrete scenarios with input, expected output and where the test belongs.
- **Interactive PR checklist**: files, tests, docs, regressions and PR hygiene.
- **Export & share**: download as Markdown or JSON, or share a link like `?issue=owner/repo#123`.
- **Grounding enforced in code**: hallucinated files are stripped, and issue text is fenced off against prompt injection.
- **Works without keys**: offline mode and pre-computed demo samples need no API key at all.

<table>
  <tr>
    <td width="50%"><img src="./assets/tab-overview.png" alt="Overview tab: summary, plain-words explanation, what is known, observed in code and hypotheses"></td>
    <td width="50%"><img src="./assets/tab-evidence.png" alt="Files and Evidence tab: src/flask/config.py with line-numbered code snippet and View on GitHub link"></td>
  </tr>
  <tr>
    <td align="center"><sub>Overview: known vs. observed vs. hypothesis</sub></td>
    <td align="center"><sub>Files & Evidence: real code, real line numbers</sub></td>
  </tr>
</table>

## 🚀 Quick start

```bash
git clone https://github.com/MAYANKKONTEY/issue-lens-helpe.git
cd issue-lens-helpe
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env                                # optional: add your keys
streamlit run app.py
```

Open http://localhost:8501 and click a demo chip (`pallets/flask#5000`, `psf/requests#4200`, `encode/httpx#1000`) or paste any public issue URL.

<details>
<summary><b>Environment variables</b></summary>

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Gemma 4 analysis. Free key at https://aistudio.google.com/apikey |
| `GITHUB_TOKEN` | Raises GitHub's limit from 60 to 5,000 requests/hour. **Required for a public deployment.** A fine-grained token with no scopes is enough |
| `GEMMA_MODEL` | Model id (default `gemma-4-26b-a4b-it`) |

Cache TTL, per-session limits, AI concurrency and user-supplied keys are all documented in [`.env.example`](./.env.example).

</details>

<details>
<summary><b>Make shortcuts</b></summary>

```bash
make install       # runtime deps
make dev           # runtime + dev deps
make run           # streamlit on :8501
make test          # pytest
make lint          # ruff
make docker-build && make docker-run
```

</details>

## 🧭 Usage

1. Open any issue in a public GitHub repo (try the `good first issue` label).
2. Paste the URL, or the short form `owner/repo#123`, and press **Analyze**.
3. Read the tabs left to right: **Overview → Files & Evidence → Roadmap → Tests → PR Checklist → Export**.

Every mode is labelled in the UI:

| Mode | When | What you get |
|---|---|---|
| 🟢 **Live** | `GEMINI_API_KEY` is set | Full Gemma 4 guide, grounded and schema-validated |
| 🧮 **Offline** | No key, or the AI is unavailable | Deterministic guide built only from retrieved evidence |
| 📌 **Demo** | Click a sample chip | Pre-computed guides, shown instantly |

## ⚙️ How it works

```mermaid
flowchart LR
    U[Issue URL] --> P[pipeline.py]
    P --> G[github_client.py<br/>issue, repo, tree, files<br/>retries + rate limits]
    P --> A[analyzer.py<br/>keywords, stack traces, paths<br/>ranked files + snippets]
    P --> E[ai_engine.py<br/>Gemma 4 via google-genai<br/>grounding + schema checks]
    P --> C[(Shared result cache)]
    P --> UI[app.py<br/>Streamlit UI]
```

`pipeline.py` fetches the issue and repository tree, `analyzer.py` ranks the files and extracts line-numbered snippets, and `ai_engine.py` turns that evidence into a guide. Then the grounding rules run:

- A suggested file that isn't in the repo tree is **removed** and listed as an unverified hypothesis.
- A file is marked *verified* only if a retrieved snippet contains an identifier from the issue (whole-word match).
- Issue text, comments and the README are fenced off as untrusted data.

## 🌍 Deploy

Two flavours, both covered step by step in **[DEPLOY.md](./DEPLOY.md)**:

- **Server version**: full app, shared cache, your server's Gemini key. Runs on Streamlit Community Cloud, Render (`render.yaml`), Docker or Hugging Face Spaces.
- **In-browser version**: GitHub Pages via [`pages.yml`](./.github/workflows/pages.yml) and [`scripts/build_web.py`](./scripts/build_web.py). Free, never sleeps, visitors bring their own key.

<details>
<summary><b>Built for 100–500 users on one instance</b></summary>

- **Shared result cache**: popular issues are computed once; concurrent requests for the same issue share one computation.
- **Server keys never reach the browser**; users may bring their own Gemini key for their session only.
- **Per-session limits** (10 analyses/hour by default) and a **cap on concurrent AI calls**, with a friendly "busy, retry" message.
- **Automatic retries** on GitHub and Gemini hiccups, plus a health endpoint at `/_stcore/health`.

The practical ceiling is your Gemini API quota, not the server. See the capacity notes in DEPLOY.md.

</details>

## 🧪 Development

```bash
pip install -r requirements-dev.txt
python -m pytest -q              # 353 unit/integration tests, no network needed
ruff check .
python tests/e2e/run_e2e.py      # real-browser e2e against a fake GitHub (needs Playwright)
python tests/e2e/run_web_e2e.py  # boots the GitHub Pages build in Chromium
```

CI ([`ci.yml`](./.github/workflows/ci.yml)) runs lint, tests on Python 3.10–3.13, a server smoke test and a Docker build on every push.

## 📁 Project structure

```
app.py              Streamlit UI (no business logic)
pipeline.py         Orchestration, shared cache, quotas, AI concurrency, export
config.py           Settings from st.secrets / environment / .env
github_client.py    GitHub REST client (retries, rate limits, URL parsing)
analyzer.py         Keyword extraction, file ranking, evidence snippets
ai_engine.py        Gemma 4 prompt, retries, JSON repair, grounding enforcement
sample_data.py      Pre-computed demo samples
web/                In-browser (stlite) build for GitHub Pages
scripts/            Web build + architecture PDF generator
tests/              Unit, integration, AppTest, e2e and load tests
docs/               Demo script, quality report, architecture PDF
```

## 🛠️ Tech stack

**Python** · **Streamlit** · **Gemma 4** (`google-genai`) · **Pydantic** · **Requests** · **stlite** (in-browser build) · **pytest** + **Playwright** · **ruff** · **Docker** · **GitHub Actions**

## ⚠️ Limitations

- Public repositories only (a token with `repo` scope is needed for private ones).
- Ranking uses paths and identifiers from the issue, so a function in an unrelated file name (e.g. `utils.py`) can be missed.
- Very large repos are sampled: the tree is capped at 4,000 files and files at 60 KB.
- AI output is a starting point, not a verified fix. Always read the linked code.

## 🤝 Contributing

Issues and PRs are welcome. Run `make lint` and `make test` before opening one.

## 📄 License

[MIT](./LICENSE)

---

<div align="center">
<sub>Built by <a href="https://www.linkedin.com/in/mayank-kontey-312770370/">Mayank Kontey</a> · <a href="https://github.com/MAYANKKONTEY">@MAYANKKONTEY</a></sub>
</div>
