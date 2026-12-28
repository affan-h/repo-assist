# repo-assist

**Agentic RAG over GitHub repositories.** Ask what a codebase does, where something lives, how it works,
or *why* it was designed that way. Answers cite the lines, commits, issues, PRs, discussions or release notes
they came from. Code checks that every citation points at something the model was actually shown, and that
quoted reasons are verbatim. If it doesn't find the evidence, it is told to say so.

![repo-assist answering a question about go-chi/chi: live tool calls, a cited answer, a verified quote and its sources](docs/demo.gif)

```text
$ repo-assist ask httpx "Why was sync support dropped in httpx 0.8?"
  -> search_history(query='sync support httpx 0.8')
     8 results
  -> read_thread(ref='PR#544')
     Drop sync (chars 0-1317 of 1317)
  -> read_thread(ref='issue#522')
     Discussion about dropping sync support. (chars 0-6000 of 30000)

  16.5s, 5 LLM calls, 3 tool calls, 21446 tokens

  In httpx 0.8, sync support was dropped so that the project could focus exclusively on providing an
  async client and simplify the codebase [issue#587, PR#544].

  According to the maintainers, maintaining both sync and async support resulted in awkward subclasses
  and abstractions (such as `BaseRequest`, `BaseResponse`, `AsyncRequest`, `AsyncResponse`, `Client`,
  `AsyncClient`, and separate dispatchers), complex bridging code, and differing type annotations [...]

  > "Subclassing in order to provide sync+async, leaading to BaseRequest, BaseResponse, AsyncRequest,
  >  AsyncResponse, Request, Response, Client, AsyncClient, Dispatcher, AsyncDispatcher just *doesn't*
  >  feel legible when getting to grips with any particular part of the codebase. [...]"  (PR#544)

Sources:
  [1] PR#544     https://github.com/encode/httpx/pull/544
  [2] issue#522  https://github.com/encode/httpx/issues/522
  [3] issue#587  https://github.com/encode/httpx/issues/587
```

(Real output, line-wrapped and shortened where marked `[...]`; the quote's typo is the maintainer's.)

It extracts symbols from code in **14 languages** (Python, JavaScript, TypeScript, Go, Java, Kotlin, Rust, C, C++, C#,
Ruby, PHP, Swift, Scala). Other text source files are indexed as plain chunks. History comes from git and GitHub.
It runs on the Gemini free tier with local embeddings and SQLite. Vector search is exact and in-process by
default, or uses Qdrant if you point it at a server (docker-compose does).

**Results so far:** on the 37 questions of the first test split the agent scored **75% vs 56%** for single-shot RAG
over the same index (+19 points, 95% CI +3 to +35). Read that with its caveats: the questions were drafted by an AI
assistant and not reviewed by a person, one label was corrected after the run (+14 points, CI −4 to +30, without the
correction), and the gain isn't uniform: the baseline was ahead on httpx. That split is now retired. A new one, on
three unseen repositories, is approved and frozen but has not been run yet. [Details](#evaluation).

## How it works

```text
                ┌──────────────────────────── ingest (once per repo, pinned commit) ────────────────────────────┐
 GitHub repo ──▶│ git clone ──▶ tree-sitter: symbol-level code chunks, symbol table, call sites (14 languages)      │
                │           ──▶ Markdown, AsciiDoc, RDoc: doc chunks                                              │
                │           ──▶ git log: one chunk per commit message                                             │
                │ GraphQL  ──▶ issues, PRs + reviews, discussions, release notes, up to the commit's date           │
                │              also split into comment-sized passages for keyword search                           │
                │ bge-small (local ONNX) embeddings ──▶ SQLite: chunks · FTS5 (BM25) · embeddings · symbols · calls  │
                │                                    ──▶ Qdrant: one HNSW collection per repo (rebuilt from SQLite)  │
                └────────────────────────────────────────────────────────────────────────────────────────────────────┘

 question ──▶ Agent (pydantic-ai, Gemini) ── bounded tool loop ─────────────────────────────────────────────┐
                 search_code      hybrid BM25 + dense, fused with reciprocal rank fusion                    │
                 search_history   commits / issues / PRs / discussions / releases, down to the comment      │
                 read_thread      a thread, paged, with the threads it links to                             │
                 code_history     git log -L: lines of code -> commits that changed them -> linked PRs      │
                 find_symbol      definition + call sites                                                   │
                 read_file, grep, list_files   the pinned checkout                                           │
              every tool records what it showed the model ──▶ evidence ledger ─────────────────────────────┘
                                                                         │
              Answer {answer, citations[], rationale_quotes[], abstained} ──▶ grounding checks (in code):
                  · each citation must resolve to the ledger (code: inside lines the model actually read)
                  · each paragraph or bullet must carry a citation
                  · a "why" answer must quote the stated reason verbatim from evidence it read
                  failures go back to the model as a retry ──▶ answer + quotes + GitHub permalinks
```

**Ingestion** (`src/repo_assist/ingest/`) clones a repository at a pinned commit and splits it along its own
structure. Each function and method becomes a chunk with its exact line range, classes get a header chunk, and
Markdown, AsciiDoc and RDoc are split by heading. Grammars come from `tree-sitter-language-pack`. Languages without a symbol spec are
still indexed, as line windows. History comes from `git log` and the GitHub GraphQL API. Threads, comments and reviews
written after the indexed commit are dropped, so history matches the code snapshot. Each indexed commit has its own
checkout, so a failed re-index leaves the old index and the old files in place together. Long threads are also split into comment-sized
passages. These are keyword-indexed only, so they don't slow embedding, and they let a search land on the comment
that contains the answer instead of the start of a 40-comment thread.

**Retrieval** (`retrieval.py`) runs BM25 (SQLite FTS5, with `camelCase`/`snake_case` identifiers split into words)
and vector search, and fuses the two rankings with reciprocal rank fusion. History results are reduced to one entry
per thread *before* fusion, so a thread with many matching comments can't crowd out the others.

**Vector search** (`vectors.py`) has one interface with two backends. With `REPO_ASSIST_QDRANT_URL` set (as in
docker-compose) it uses **Qdrant**: one collection per repository with an HNSW index and a `kind` payload index, so
"code only" or "history only" is filtered inside the database. Without it, it uses exact cosine search in-process
with numpy, so local development needs no extra service. SQLite stays the source of record for embeddings, and a
Qdrant collection is a derived index. Re-indexing is blue/green: a new collection is built next to the old one,
and the repository's alias is switched to it in one atomic step, only after SQLite has committed. Searches never
see a half-built index, a failed ingest leaves the previous one in place, and a missing collection is rebuilt from
SQLite on first use.

**The agent** (`agent.py`, `tools.py`) is one pydantic-ai agent with a hard step budget. For "why" questions it has
a path most retrieval systems lack. `code_history` runs `git log -L` on specific lines, so the agent can go from
code, to the commits that changed it, to the PRs and issues those commits reference, which is how a developer
answers "why is this code like this?". If the step budget runs out, the agent answers from the evidence it has
gathered instead of returning nothing.

**Grounding is enforced in code** (`grounding.py`). Every tool writes what it returned into an evidence ledger. The
final answer is a typed object that an output validator checks:

- every citation must resolve to the ledger, and a code citation like `httpx/_client.py:762-765` must lie inside
  lines the model was actually shown;
- every paragraph or bullet that makes a claim must carry a citation;
- an answer to a rationale question must include `rationale_quotes`: the maintainer's own words, copied verbatim
  from evidence the agent read (matching ignores whitespace, case and Markdown).

These checks prove that a citation is *real* and that a quote is *verbatim*. They don't prove that the cited text
supports the sentence next to it: that is measured in the evaluation instead ("claims supported").

Failures go back to the model as a retry, with the problems and valid refs listed. The quote rule targets the
main failure found in evaluation: presenting a description of behaviour, or an announcement, as if it were the
reason. A reason that can't be quoted from a source is an inference, and the model is told to abstain.

**What it is compared with.** All systems share the index, answer schema, grounding checks and model:

- `baseline`: classic single-shot RAG. One hybrid retrieval with the question as the query, one LLM call. History
  results are excerpts, which often stop short of the sentence that answers the question.
- `strong_rag`: a fairer opponent. The model writes the search queries, and the answer call gets whole chunks and
  long thread windows (up to 60,000 characters). It separates "the agent loop helps" from "more context helps".
- `closed_book`: no evidence at all. It shows how much the model already remembers about a public repository.

## Security

The indexed repository is untrusted input, and so is everything people wrote in its issues.

- Symlinks and submodules are never followed or checked out, and file reads can't leave the checkout.
- The UI renders answers without images or raw HTML and links only to github.com, so a prompt injection in an issue
  can't make the browser send data elsewhere. The agent's tools are read-only and local to the indexed repository.
- The server listens on localhost. To expose it, set `REPO_ASSIST_API_TOKEN`; every API call then needs it as a
  bearer token. There are no user accounts and no per-user rate limits.
- On Gemini's free tier, Google may use prompts to improve its products. Don't index private code with a free key.

A prompt injection can still make an *answer* wrong. The prompt tells the model to treat repository text as data, but
that is mitigation, not a guarantee.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| **One agent, not several** | An earlier version had a planner, three "specialist" agents and a verifier. Its own evaluation scored it *below* the simpler pipeline (35.7% vs 41.1%), and most specialists wrapped the same functions. One agent with good tools is easier to reason about and measure. | No parallel specialists. |
| **Grounding checks in code** | Prompts ask; validators enforce. Citations and rationale quotes are checked against what tools actually returned, so the model can't cite something it was never shown or misquote a maintainer. Whether the citation *supports* the claim is measured, not enforced. | Extra model retries when the model gets it wrong; "why" answers need a quotable source. |
| **History as first-class evidence** | "Why" questions are where code search alone fails: the reasons live in PRs, issues, release notes and commit messages. Comment-level passages and `code_history` make them reachable. | Needs a GitHub token; large repos take minutes to fetch. |
| **Qdrant for vectors, SQLite as the source of record** | Qdrant gives approximate (HNSW) search that stays fast as the index grows, filtering by payload, and one index shared by the API, CLI and eval processes. Embeddings also stay in SQLite next to the chunks and BM25 index, so a collection can always be rebuilt and a re-index is one SQLite transaction plus an atomic alias switch. [Benchmarked](#vector-search-exact-vs-hnsw): at one repository's size, exact in-process search is faster (2 ms vs 12 ms); HNSW pulls ahead past about 100k vectors. | Two stores to keep consistent (handled by the blue/green rebuild); an extra service in deployment, which is why exact search remains the zero-setup default. |
| **Local embeddings (bge-small, ONNX)** | Gemini's free tier counts each embedded text as a request (100/min), which makes indexing thousands of chunks take hours. Larger local models were 3–10× slower on the CPU this was built on. Identifiers are handled by BM25 and grep. | 512-token context; weaker on code than code-specific models. |
| **Name-matched call sites, verified by reading** | A per-language type-resolved call graph is a large project of its own. Name matching plus `read_file` gets the agent to the right code. | Common names give false positives (the tool says so). |
| **pydantic-ai, model as a config string** | Typed outputs, output validators with retry, usage limits, and testable with scripted models. Changing provider is one environment variable. | Defaults tuned for Gemini 3.5 Flash-Lite. |

## Evaluation

**Questions** (`evals/questions.json`) are pinned to exact commits, in three splits:

| Split | Questions | Status |
|---|---|---|
| `dev` | 56 on httpx (Python) and got (TypeScript) | Used while building the system |
| `test1` | 37 on httpx, got and chi (Go), 25 of them "why" questions | Held out for one run in October 2026. Its failures have since been read and acted on, so it now counts as development data |
| `test2` | 39 on argparse (C++), Roda (Ruby) and Clikt (Kotlin), 9 of them unanswerable | **Not run yet.** AI-drafted; approved by the author on 2026-12-28, before any run, from a sheet of source excerpts |

**The questions, reference answers and key facts were drafted by an AI assistant** from the pinned sources. "Why"
candidates were mined without an LLM (`evals/mine_rationale.py`) from sentences in which maintainers state reasons.
`evals/review.py` shows each question next to its source and records a person's approval in `evals/reviews/`; editing
a question withdraws its approval, and reports carry a warning until every question in the split is approved.

**How answers are scored** (`evals/report.py`):

| Metric | How | |
|---|---|---|
| Correctness | answerable: share of the reference's key facts the answer states (0 if it declined or contradicts the reference); unanswerable: 1 if it declined | judge / exact |
| Correct declines, false declines | from the answer's `abstained` flag | exact |
| Gold evidence cited | a citation overlaps the gold evidence (line ranges or thread refs) | exact |
| Why: rationale from a gold source | the verbatim quote comes from a gold source | exact |
| Claims supported | each claim checked against only the evidence the answer cited | judge |
| Latency | excludes replayed calls and time spent waiting for rate limits | exact |

The judge (`evals/judge.py`) only decides which key facts an answer states and whether its claims are supported. Two
checks on it: `evals/judge_audit.py` has a second free model (Gemma 4) redo every key-fact decision, and
`evals/review.py grades` lets a person grade answers without seeing the judge's verdict.

Differences are paired by question. Because several questions come from the same document, the report also gives an
interval that resamples whole sources, a sign-flip test that uses partial credit, and McNemar's test on questions
solved by only one system. `--runs N` takes independent samples, averaged per question.

### Retrieval ablation (no LLM)

Recall@5 with the raw question as the query: is a chunk overlapping the gold evidence in the top 5?
(`evals/retrieval_eval.py`, exact vector search)

| Questions | n | BM25 | Dense | Hybrid |
|---|---|---|---|---|
| dev, code and docs | 38 | 29 (76%) | 23 (61%) | 30 (79%) |
| dev, history | 13 | 6 (46%) | 8 (62%) | 9 (69%) |
| test1, code and docs | 17 | 15 (88%) | 13 (76%) | 16 (94%) |
| test1, history | 18 | 15 (83%) | 10 (56%) | 13 (72%) |
| **all** | 86 | 65 (76%) | 54 (63%) | 68 (79%) |

Hybrid finds slightly more than keyword search alone, but the difference is a few questions and depends on the subset:
BM25 is better on `test1` history, where questions were mined from the maintainers' own sentences and reuse their
wording. Hybrid is the default because it is the steadier of the two, not because it wins everywhere. Fusing history
by thread was chosen on `dev`; both splits are development data now, so none of these are held-out numbers.

### First test split (`test1`)

37 questions, one run per system, on the version from October 2026 (before the changes to retrieval, grounding and
prompts that followed). Full report: [`evals/results/test1/report.md`](evals/results/test1/report.md). Every answer,
trace and judgement is in `answers.jsonl` next to it.

| Metric | Agent | Single-shot RAG |
|---|---|---|
| **Correctness** | **75%** [62–88] | 56% [41–72] |
| on chi (17) / got (12) / httpx (8) | 86% / 64% / 69% | 53% / 47% / **77%** |
| "Why" questions (25) | 69% | 55% |
| False declines (35 answerable) | 17% | 43% |
| Claims supported by the cited evidence | 98% | 95% |
| LLM calls / tokens per question | 5.5 / 26k | 1.1 / 3.8k |

- **The difference is +19 points, and it is not certain.** The 95% interval is +3 to +35 over questions, but −1 to
  +38 when questions from the same source are kept together. Sign-flip p = 0.04; McNemar p = 0.065 (9 vs 2 solved alone).
- **One label was changed after the run, and it matters.** "Why is the router called chi?" was written as unanswerable;
  the agent found a maintainer comment that answers it. With the original label the difference is +14 points
  [−4, +30], p = 0.17. The report gives both versions.
- **Most of the gain is not from finding better documents.** In 7 of the 9 questions only the agent solved, the baseline
  had retrieved the right source, but its excerpt often didn't include the answer. Reading further is what helped,
  which is why `strong_rag` now exists.
- **The judge is slightly lenient.** Gemma 4 agrees on 91% of 116 decisions (Cohen's kappa 0.51). Under its verdicts
  the scores are 71% and 52%, with the same gap.
- **Only 2 questions were unanswerable**, too few to say anything about how well it declines. `test2` has 9.

### Development split, current version

Not run yet on the current version, so there is no published end-to-end number for it. The changes since `test1`
(thread-level fusion, stricter citation checks, linking PRs to the releases that shipped them, two new systems to
compare with) are covered by offline tests only.

### Vector search: exact vs HNSW

`evals/vector_bench.py` (no LLM) compares exact search with Qdrant's HNSW index. Recall@10 is the share of the true
top 10 (from exact search) that a method returns. Qdrant ran in Docker on the same laptop, so its latency includes
an HTTP round trip of about 10 ms.

On the **13,251 real chunk embeddings** from the three indexed repositories, with 393 queries (the 93 evaluation
questions plus 300 chunks held out of the index):

| Method | Recall@10 | Latency p50 |
|---|---|---|
| Exact, in-process (numpy) | 1.000 | **1.9 ms** |
| Qdrant, exact | 0.993 | 14.2 ms |
| Qdrant, HNSW (ef=16) | 0.940 | 10.6 ms |
| Qdrant, HNSW (ef=64) | 0.986 | 12.0 ms |
| Qdrant, HNSW (ef=128) | 0.990 | 11.2 ms |

At **larger sizes** (random vectors of the same dimension, latency only, because recall on random data says
nothing about real embeddings):

| Vectors | Exact, in-process | Qdrant HNSW (ef=64) | HNSW build time |
|---|---|---|---|
| 10,000 | **1.4 ms** | 12.3 ms | 20s |
| 50,000 | **6.4 ms** | 12.0 ms | 136s |
| 200,000 | 28.5 ms | **13.7 ms** | 692s |

Exact search grows linearly with the index and HNSW stays flat, so they cross at roughly 100k vectors. One
repository is far below that, and either backend is negligible next to a multi-second LLM call. Qdrant earns its
place as the index grows (many repositories, monorepos) and as a shared service. HNSW's small recall loss can be
traded for speed with `ef`. The few "misses" of Qdrant's exact mode are ties: identical texts, such as a PR and
its merge commit, ordered differently.
The retrieval numbers above were measured with exact search, not Qdrant.

## Quick start

You need a [Gemini API key](https://aistudio.google.com/apikey) (the free tier works) and, for issue/PR/discussion
history, a GitHub token (`export GITHUB_TOKEN=$(gh auth token)` works).

```bash
cp .env.example .env        # add GEMINI_API_KEY and GITHUB_TOKEN
```

### Docker

```bash
docker compose up --build   # app on http://localhost:8000, plus Qdrant for vector search
# index a repo from the UI, or:
docker compose exec app repo-assist ingest go-chi/chi
```

### Local

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cd frontend && npm ci && npm run build && cd ..

repo-assist ingest encode/httpx --ref b5addb64f0161ff6bfe94c124ef76f6a1fba5254
repo-assist ask httpx "Where does httpx decode response text using the Content-Type charset?"
repo-assist serve                                    # web UI + API on http://127.0.0.1:8000
repo-assist refresh httpx --check                    # has the upstream branch moved since indexing?
```

For frontend development, run `npm run dev` in `frontend/` (it proxies `/api` to port 8000).

### API

| Method | Path | |
|---|---|---|
| `GET` | `/api/repos` | List repositories with status and index stats |
| `POST` | `/api/repos` | `{"url": "owner/name", "ref": "optional"}`: index in the background (202) |
| `GET` | `/api/repos/{id}` | Status, current stage, stats |
| `GET` | `/api/repos/{id}/freshness` | Whether upstream has newer commits than the index |
| `POST` | `/api/repos/{id}/ask` | `{"question": "..."}`: JSON answer with citations, quotes, trace and usage |
| `POST` | `/api/repos/{id}/ask/stream` | Same, as server-sent events: `tool_call`, `tool_result`, `answer`, `done` |

Interactive docs are at `/docs`.

### Reproducing the evaluation

```bash
repo-assist ingest encode/httpx         --ref b5addb64f0161ff6bfe94c124ef76f6a1fba5254
repo-assist ingest sindresorhus/got     --ref 66ca4e025622e1dd71f4e4f13aa6e1b79d61b069
repo-assist ingest go-chi/chi           --ref v5.5.0
repo-assist ingest p-ranav/argparse     --ref 7d093f8e1201db2dded2eee94de77665698ee9dc
repo-assist ingest jeremyevans/roda     --ref b102e9ac646a49c47eb99c8774ad3c261d1589ec
repo-assist ingest ajalt/clikt          --ref 2abee8970c351100a07a7ea5f627fda56088b115
python evals/retrieval_eval.py --split dev       # retrieval ablation, no LLM
python evals/run_eval.py --split dev             # all systems; resumable, cached
python evals/judge_audit.py --split dev          # second-judge agreement
python evals/review.py questions --split test2   # approve the held-out questions, then:
python evals/run_eval.py --split test2 --runs 3
pytest                                           # offline unit/integration tests
```

The free tier allows 500 Gemini Flash-Lite requests a day. A question costs about 15 across all four systems and
the judge, so one run of a split takes one or two days. Runs stop cleanly at the daily quota and resume from the cache.

## Project layout

```text
src/repo_assist/
  ingest/        clone, tree-sitter parsing (14 languages), docs, git + GitHub history, passages, pipeline
  store.py       SQLite schema (chunks, passages, FTS5, embeddings, symbols, call sites)
  vectors.py     vector search: Qdrant (HNSW, blue/green rebuilds) or exact in-process
  embeddings.py  local ONNX embeddings with a content-hash cache
  retrieval.py   BM25, dense, RRF fusion, passage-aware history search, symbols, grep, file reads
  grounding.py   answer schema; citation, coverage and rationale-quote checks
  tools.py       evidence ledger and agent tools
  agent.py       prompts, the agent and the systems it is compared with, run loop
  retry.py       retries rate-limited model calls after the delay the provider asks for
  api.py         FastAPI (JSON + SSE) and static UI
  cli.py         repo-assist ingest | refresh | ask | repos | serve
frontend/        React + Vite UI
evals/           questions, human review, runner, report, judge + judge audit, retrieval ablation,
                 vector benchmark, statistics, LLM cache, rationale miner, results
tests/           offline tests (fixture git repos, hash embedder, scripted models)
docs/demo.gif    the UI answering a question
```

## Limitations

- **No human-verified result yet.** Every published number rests on AI-drafted questions and an LLM judge from the same
  model family as the agent (the free tier allows only 20 requests a day on stronger models).
- **Small evaluation sets.** Read the intervals, not the point estimates.
- **Public repositories may be in the model's training data.** `closed_book` measures this; earlier results didn't.
- **Mined questions share wording with their sources**, which flatters keyword retrieval.
- **Indexing is slow on CPU.** Embedding is the bottleneck: a small library takes a few minutes, and httpx with its full
  history took about 20 minutes on a 2015 dual-core laptop the first time (re-indexing reuses cached embeddings).
- **History coverage is bounded.** Up to 30 comments per thread are fetched, and only the most recent threads of each kind in very large repositories. Rationale kept outside GitHub (chat, blog
  posts, external gists) is invisible, and the system should abstain.
- **Call sites are matched by name, not resolved by type.**
- **Single-node.** Ingestion runs in one background worker inside the API process. Concurrent multi-user ingestion
  would need a job queue.

## License

[MIT](LICENSE)
