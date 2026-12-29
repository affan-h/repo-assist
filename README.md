# repo-assist

**An AI assistant that explains why a codebase is the way it is, and proves it.** Ask a question about a GitHub
repository and get an answer linked to the exact lines, commits, issues and pull requests behind it.

[![CI](https://github.com/affan-h/repo-assist/actions/workflows/ci.yml/badge.svg)](https://github.com/affan-h/repo-assist/actions/workflows/ci.yml)

### [Try the live demo](https://repo-assist.onrender.com)

No sign-up needed to open saved answers or search. Add your own Claude, OpenAI or Gemini key to ask anything. The free
server sleeps when idle, so the first visit can take a minute.

[![Asking a question, opening its sources, and comparing the two modes](docs/demo.gif)](docs/demo.mp4)

<sub>Real app, waiting time cut. This answer took 18 seconds. Click for the sharper video.</sub>

## Highlights

- **RAG-Fusion vs agent, tested head to head.** RAG-Fusion scored 89% and the tool-using agent 76% on 39 held-out
  questions, with fewer model calls and faster answers. Both are in the app to compare.
- **Citations are enforced in code, not just requested in a prompt.** An answer that cites something the model was never
  shown, or misquotes a maintainer, is sent back.
- **Answers "why" questions from project history.** It can follow a line of code to the commits that changed it, then to
  the issues and pull requests where the decision was discussed.
- **Built end to end:** ingestion, search, two answering systems, evaluation, API, web app and deployment. 212 automated
  tests, and CI runs the demo inside the live server's 512 MB memory limit.

## The problem

Code search tells you *what* the code does. The reason it was written that way is usually buried in an old pull request
or issue. A general chatbot will offer a reason either way, and you can't tell a real one from a guess.

repo-assist indexes the code and its history together, and answers only from what it finds. For example:

> **Why was sync support dropped in httpx 0.8?**
>
> httpx 0.8.0 removed the sync API so the maintainers could rebuild sync and async support in a fundamentally different way.
>
> *"The synchronous API has been removed, in order to allow us to fundamentally change how we approach supporting both
> sync and async variants."* (`CHANGELOG.md:967-971`)

## Evaluation

I compared four ways of answering the same 39 questions about argparse (C++), Roda (Ruby) and Clikt (Kotlin). All used the
same model, Claude Sonnet 5.6. The questions were kept aside until the system was final, then run once.

| | RAG-Fusion | Agent | Standard RAG | No retrieval |
|---|:---:|:---:|:---:|:---:|
| **Overall correctness** | **89%** | 76% | 68% | 57% |
| "Why" questions (15) | **100%** | 93% | 80% | 39% |
| Other code questions (15) | **92%** | 84% | 44% | 63% |
| Unanswerable, correctly declined (9) | 67% | 33% | **89%** | 78% |
| Found and cited the right source | **100%** | 97% | 63% | – |
| Wrongly said "I don't know" | **0%** | 3% | 27% | 20% |
| Median response time | 13.9 s | 19.4 s | 6.7 s | 6.7 s |
| Model calls per question | 2.3 | 3.9 | 1.1 | 1.0 |

**What I learned**

- **The simpler design won.** Planning several searches up front and reading the results together was more accurate than a
  step-by-step agent, and faster, with fewer model calls. The app offers both, so you can compare them.
- **Weak retrieval can be worse than none.** Standard RAG failed to cite the right source on over a third of questions. On
  code questions other than "why", it scored below the same model answering from memory (44% vs 63%).
- **Knowing when to say no is still the weak spot.** On 6 of the 9 unanswerable questions, the agent said the feature
  didn't exist but failed to mark its answer as declined, which counts as wrong.

**How far to trust this:** it is a small test, run once. Claude Opus 5.6 graded the answers and a second Claude model agreed
on 98% of its decisions, but no person has graded them. RAG-Fusion's lead over the agent is statistically significant
(p = 0.03). The agent's overall lead over standard RAG is not.
[Confidence intervals, method and known problems](docs/evaluation.md)

### Search quality

How often the right source appears in the top 5 results, before any language model is involved (86 development questions):

| Keyword (BM25) | Vector | Combined |
|:---:|:---:|:---:|
| 76% | 63% | **79%** |

## How it works

```mermaid
flowchart TD
    A[GitHub repo<br/>code, docs, issues, PRs] --> B[(Search index<br/>keywords + embeddings)]
    B --> C{Your question}
    C -->|Agent| D[Investigates with tools:<br/>search, read, trace history]
    C -->|RAG-Fusion| E[Runs several searches,<br/>merges them by rank]
    D --> F[Citations checked;<br/>failures are sent back]
    E --> F
    F --> G[Answer with links to sources]
```

1. **Index.** Code is split by function and class in 14 languages with tree-sitter. Commits, issues, pull requests and
   discussions are indexed next to it, up to the same point in time.
2. **Search.** Keyword search catches exact names and embeddings catch meaning. Reciprocal rank fusion merges the two.
3. **Answer.** The agent chooses its own tools within a step limit. RAG-Fusion writes several queries, then answers once
   from up to 60,000 characters of evidence.
4. **Check.** Every citation must match evidence the model was shown, every paragraph needs one, and "why" answers must
   quote the reason word for word.

## Engineering decisions

| Decision | Reason |
|---|---|
| **One agent instead of five** | An earlier version with a planner, three specialists and a verifier scored lower than a simple pipeline (35.7% vs 41.1%), so I replaced it. |
| **Exact search by default, Qdrant optional** | I benchmarked both. At 13,000 vectors, exact search took 2 ms and Qdrant 12 ms. Qdrant wins from roughly 100,000. |
| **Embeddings run locally** | No cost or rate limit per text, which matters when indexing thousands of pieces of code. |
| **Visitors bring their own key** | The public demo can't run up a bill. Keys stay in the browser tab and are never stored or logged by the server. |
| **Repositories are untrusted input** | Agent tools are read-only and answers can link only to GitHub, which limits what text planted in a repository can do. |

[More on design and security](docs/design.md)

## Tech stack

| | |
|---|---|
| **AI** | Claude, Pydantic AI, bge-small embeddings (ONNX) |
| **Search** | SQLite FTS5 (BM25), NumPy, Qdrant, tree-sitter |
| **Backend** | Python, FastAPI, server-sent events |
| **Frontend** | React, Vite |
| **Delivery** | Docker, GitHub Actions, Render |

## Run it locally

You need Python 3.12, Node 20+ and Claude access: an `ANTHROPIC_API_KEY`, or [Claude Code](https://code.claude.com) signed
in on your machine.

```bash
git clone https://github.com/affan-h/repo-assist && cd repo-assist
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt
(cd frontend && npm ci && npm run build)
export GITHUB_TOKEN=$(gh auth token)      # for issues and pull requests

repo-assist ingest pallets/itsdangerous
repo-assist serve                         # http://127.0.0.1:8000, API docs at /docs
```

With Docker and Qdrant instead: copy `.env.example` to `.env`, fill it in, and run `docker compose up --build`.

## Current limits

- Repositories added on the live demo get a lighter index: code, docs and recent commits, with keyword search only.
- Indexing is slow on a laptop. httpx with its full history took about 20 minutes, mostly spent on embeddings.
- The checks prove that a source is real and a quote is exact, not that the source supports the sentence. In the
  evaluation, about 92% of claims were supported by their source.

## License

[MIT](LICENSE)
