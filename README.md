# repo-assist

**Ask a GitHub repository anything, and get answers you can check.** Every answer links to the exact lines, commits,
issues or pull requests it came from.

**[Try it live →](https://repo-assist.onrender.com)** No login needed for the saved answers and search. The free server
sleeps when idle, so the first visit can take a minute.

[![Asking a question, opening its sources, and comparing the two modes](docs/demo.gif)](docs/demo.mp4)

<sub>The real app, with the waiting time cut. This answer took 18 seconds. Click for the sharper video.</sub>

- **Answers "why", not just "what".** It traces lines of code to the commits that changed them, then to the pull
  requests and issues where the reasons were discussed.
- **Citations are checked in code.** An answer can't cite something the model was never shown, and quoted reasons must
  match the source word for word.
- **Two ways to answer.** An agent that investigates with tools, or RAG-Fusion: several searches merged by rank, then
  one answer.
- **Bring your own key.** Claude, OpenAI or Gemini on the live demo, and any small public repository.

## Results

39 held-out questions on three repositories the project had never been run on. Claude Sonnet 5.6 answered for every
system, and Claude Opus 5.6 graded.

| | RAG-Fusion | Agent | Standard RAG | No retrieval |
|---|---|---|---|---|
| **All 39 questions** | **89%** | 76% | 68% | 57% |
| 30 answerable questions | **96%** | 89% | 62% | 51% |

**The simpler design beat my agent.** Writing several searches and reading long context in one pass was more accurate
than a step-by-step tool loop, with fewer model calls. Both clearly beat standard RAG on answerable questions.

It is a small test, run once, and no person has graded the answers yet.
[Method, confidence intervals and known problems →](docs/evaluation.md)

## How it works

```mermaid
flowchart LR
    A[GitHub repo] --> B[Code by function<br/>docs, commits, issues, PRs]
    B --> C[(Keyword index<br/>+ embeddings)]
    Q[Question] --> D{Mode}
    D -->|Agent| E[Tool loop: search, read,<br/>grep, trace history]
    D -->|RAG-Fusion| F[Several searches,<br/>merged by rank]
    C --> E
    C --> F
    E --> G[Citation and quote checks]
    F --> G
    G -->|fails| D
    G -->|passes| H[Answer with links]
```

**Python, Pydantic AI, FastAPI, React, SQLite, tree-sitter, Qdrant (optional).** Search combines BM25 and local
embeddings. Code is split by function in 14 languages. [Design decisions →](docs/design.md)

## Run it yourself

You need Python 3.12, Node 20+, and Claude: either `ANTHROPIC_API_KEY`, or [Claude Code](https://code.claude.com)
signed in on your machine. A GitHub token adds issues and pull requests.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt
(cd frontend && npm ci && npm run build)
export GITHUB_TOKEN=$(gh auth token)

repo-assist ingest encode/httpx
repo-assist ask httpx "Why was sync support dropped in httpx 0.8?"
repo-assist serve        # web app on http://127.0.0.1:8000, API docs at /docs
```

Or, with Docker and Qdrant: copy `.env.example` to `.env`, fill it in, and run `docker compose up --build`.

## Good to know

- Adding a repository to the live demo gives a light index: code, docs and recent commits with keyword search only.
- On the live demo your API key stays in your browser tab and is sent with each question. It is never stored or logged.
- Repository text is untrusted input. The agent's tools are read-only, but a malicious repository could still mislead an
  answer. Set `REPO_ASSIST_API_TOKEN` before exposing your own server.

[MIT license](LICENSE)
