# repo-assist

**[Try the live demo](https://repo-assist.onrender.com)**: saved answers and search need no login. It sleeps when idle, so the
first visit can take a minute.

**Agentic RAG over GitHub repositories.** Ask what a codebase does, where something lives, how it works,
or *why* it was designed that way. Answers cite the lines, commits, issues, PRs, discussions or release notes
they came from. Code checks that every citation points at something the model was actually shown, and that
quoted reasons are verbatim. If it doesn't find the evidence, it is told to say so.

![An answer about p-ranav/argparse in the web UI, with verified quotes and linked sources](docs/demo.jpg)

```text
$ repo-assist ask httpx "Why was sync support dropped in httpx 0.8?"
  -> read_thread(ref='release:v0.8.0')
  -> search_history(query='drop sync client support, async only, 0.8')
  -> read_thread(ref='issue#522')
  -> read_thread(ref='PR#544')
  [...]
  29.6s, 5 LLM calls, 7 tool calls, 46632 tokens

  The sync API was removed in 0.8.0 (November 27, 2019) so the maintainers could rethink how to support
  both sync and async, rather than keep the design they had [1].

  - **Code complexity:** PR #544 says providing both through subclassing had produced parallel classes
    (`BaseRequest`/`AsyncRequest`, `Client`/`AsyncClient`, `Dispatcher`/`AsyncDispatcher` and so on) that made
    the codebase hard to follow [2].
  - **Focus for 1.0:** The author wanted to slim down for a tight 1.0 and get asyncio and trio support solid
    first. [...]

  > "The synchronous API has been removed, in order to allow us to fundamentally change how we approach
  >  supporting both sync and async variants."  (CHANGELOG.md:967-971)

Sources:
  [1] CHANGELOG.md:967-971  https://github.com/encode/httpx/blob/b5addb64.../CHANGELOG.md#L967-L971
  [2] PR#544                https://github.com/encode/httpx/pull/544
  [3] issue#522             https://github.com/encode/httpx/issues/522
  [4] commit:ee37a762ef     https://github.com/encode/httpx/commit/ee37a762ef
```

(Real output with Claude Sonnet 5.6, line-wrapped and shortened where marked `[...]`.)

It extracts symbols from code in **14 languages** (Python, JavaScript, TypeScript, Go, Java, Kotlin, Rust, C, C++, C#,
Ruby, PHP, Swift, Scala). Other text source files are indexed as plain chunks. History comes from git and GitHub.
It runs on Claude, through the API or your own signed-in Claude Code CLI, with local embeddings and SQLite. Vector search is exact and in-process by
default, or uses Qdrant if you point it at a server (docker-compose does).

**Results** on 39 held-out questions about three repositories the project had never been run on, one run each, with
the same model (Claude Sonnet 5.6) behind every system:

| | Agent | RAG-Fusion, long context | Single-shot RAG | No evidence |
|---|---|---|---|---|
| Correctness, all 39 | 76% | **89%** | 68% | 57% |
| Correctness, 30 answerable | 89% | **96%** | 62% | 51% |

**The agent did not win.** Letting the model write the queries and read whole threads in one pass was more accurate
than the tool loop, with fewer calls. Both beat single-shot RAG clearly on answerable questions. With a weaker model
(Gemini 3.5 Flash-Lite) the agent had been ahead on development questions. [Details](#held-out-split-test2).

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

 question ──▶ Agent (pydantic-ai, Claude) ─ bounded tool loop ─────────────────────────────────────────────┐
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
- `strong_rag`: a fairer opponent, usually called **RAG-Fusion** and shown under that name in the app. The model writes the search queries, and the answer call gets whole chunks and
  long thread windows (up to 60,000 characters). It separates "the agent loop helps" from "more context helps".
- `closed_book`: no evidence at all. It shows how much the model already remembers about a public repository.

## Security

The indexed repository is untrusted input, and so is everything people wrote in its issues.

- Symlinks and submodules are never followed or checked out, and file reads can't leave the checkout.
- The UI renders answers without images or raw HTML and links only to github.com, so a prompt injection in an issue
  can't make the browser send data elsewhere. The agent's tools are read-only and local to the indexed repository.
- The server listens on localhost. To expose it, set `REPO_ASSIST_API_TOKEN`; every API call then needs it as a
  bearer token. There are no user accounts and no per-user rate limits.
- `REPO_ASSIST_PUBLIC=1` is for a demo open to strangers. The server's own model is never used, repositories
  that visitors add are size-limited and visible to everyone, and visitors send their own provider key with each question. The key stays in their browser tab, is used for that
  request, and is never stored or logged. They still have to trust whoever runs the server.
- Questions and the excerpts the agent reads are sent to Anthropic, or to the provider whose key you enter. Check your plan's data settings before indexing
  private code. With the CLI backend, Claude Code's own tools, settings and MCP servers are switched off, so indexed
  text can't make it act on your machine.

A prompt injection can still make an *answer* wrong. The prompt tells the model to treat repository text as data, but
that is mitigation, not a guarantee.

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| **One agent, not several** | An earlier version had a planner, three "specialist" agents and a verifier. Its own evaluation scored it *below* the simpler pipeline (35.7% vs 41.1%), and most specialists wrapped the same functions. One agent with good tools is easier to reason about and measure. | No parallel specialists. |
| **Grounding checks in code** | Prompts ask; validators enforce. Citations and rationale quotes are checked against what tools actually returned, so the model can't cite something it was never shown or misquote a maintainer. Whether the citation *supports* the claim is measured, not enforced. | Extra model retries when the model gets it wrong; "why" answers need a quotable source. |
| **History as first-class evidence** | "Why" questions are where code search alone fails: the reasons live in PRs, issues, release notes and commit messages. Comment-level passages and `code_history` make them reachable. | Needs a GitHub token; large repos take minutes to fetch. |
| **Qdrant for vectors, SQLite as the source of record** | Qdrant gives approximate (HNSW) search that stays fast as the index grows, filtering by payload, and one index shared by the API, CLI and eval processes. Embeddings also stay in SQLite next to the chunks and BM25 index, so a collection can always be rebuilt and a re-index is one SQLite transaction plus an atomic alias switch. [Benchmarked](#vector-search-exact-vs-hnsw): at one repository's size, exact in-process search is faster (2 ms vs 12 ms); HNSW pulls ahead past about 100k vectors. | Two stores to keep consistent (handled by the blue/green rebuild); an extra service in deployment, which is why exact search remains the zero-setup default. |
| **Local embeddings (bge-small, ONNX)** | No per-text cost or rate limit, which matters when indexing thousands of chunks. Larger local models were 3–10× slower on the CPU this was built on. Identifiers are handled by BM25 and grep. | 512-token context; weaker on code than code-specific models. |
| **Name-matched call sites, verified by reading** | A per-language type-resolved call graph is a large project of its own. Name matching plus `read_file` gets the agent to the right code. | Common names give false positives (the tool says so). |
| **pydantic-ai, model as a config string** | Typed outputs, output validators with retry, usage limits, and testable with scripted models. Changing provider is one environment variable. | Prompts were first tuned for Gemini 3.5 Flash-Lite, then moved to Claude with little retuning. |

## Evaluation

**Questions** (`evals/questions.json`) are pinned to exact commits, in three splits:

| Split | Questions | Status |
|---|---|---|
| `dev` | 56 on httpx (Python) and got (TypeScript) | Used while building the system |
| `test1` | 37 on httpx, got and chi (Go), 25 of them "why" questions | Held out for one run in October 2026. Its failures have since been read and acted on, so it now counts as development data |
| `test2` | 39 on argparse (C++), Roda (Ruby) and Clikt (Kotlin), 9 of them unanswerable | **Run once, on 2026-12-29**, with the system frozen at `c90b9d06`. AI-drafted; approved by the author the day before from a sheet of source excerpts |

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
checks on it: `evals/judge_audit.py` has a second model (Haiku 5.5; Gemma 4 for `test1`) redo every key-fact decision, and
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

### Held-out split (`test2`)

39 questions, one run per system. Sonnet 5.6 answers for every system, Opus 5.6 judges. Full report:
[`evals/results/test2/report.md`](evals/results/test2/report.md).

| Metric | Agent | `strong_rag` | `baseline` | `closed_book` |
|---|---|---|---|---|
| **Correctness** (39) | 76% [62–88] | **89%** [80–97] | 68% [54–82] | 57% [44–71] |
| Correctness, answerable (30) | 89% [77–99] | **96%** [91–100] | 62% [45–79] | 51% [36–67] |
| Flagged as declined, unanswerable (9) | 33% | 67% | **89%** | 78% |
| Gold evidence cited | 97% | 100% | 63% | 0% |
| Claims supported by the cited evidence | 93% | 92% | 90% | – |
| LLM calls / tokens per question | 3.9 / 35k | 2.3 / 33k | 1.1 / 7k | 1.0 / 2k |

- **The agent lost to `strong_rag`**: −13 points [−25, −3], p = 0.03. On answerable questions alone the gap is −7
  [−19, +2], which could be chance.
- **Against single-shot RAG** the agent is +8 points [−11, +26] over all questions, which is not significant, and +27
  [+11, +43] on answerable ones.
- **Most of the agent's loss is a missing flag, not invented answers.** On 6 of 9 unanswerable questions it said that
  the feature doesn't exist but left `abstained` false, which the scoring rule set beforehand counts as wrong.
  Counting those as right, a rule chosen *after* seeing the results, gives 92% agent, 97% `strong_rag`, 71% `baseline`
  and 60% `closed_book`. The order doesn't change.
- **One reference answer is wrong.** For CL8 the agent said the last option *declared* wins, not the last one typed.
  The code agrees with it; Clikt's comment and our reference don't. The score was left as it was.
- **The model already knows some of this.** With no evidence it still scored 51% on answerable questions.
- **One run per question**, so run-to-run variation isn't measured.
- **A second judge gives the same scores.** Haiku 5.5 agrees with Opus 5.6 on 98% of 246 key-fact decisions (Cohen's
  kappa 0.92); only `closed_book` changes, from 57% to 53%. Both are Claude models, so this is not independent
  confirmation. A person hasn't graded these answers yet.

### Development questions

Results from different models are kept apart. With **Gemini 3.5 Flash-Lite** (56 questions, one run,
[`dev-gemini`](evals/results/dev-gemini/report.md)) the agent scored 79%, `strong_rag` 65%, `baseline` 48% and
`closed_book` 23%. With **Sonnet 5.6** only 12 were run, as a rehearsal: 92%, 92%, 63% and 61%. The tool loop helped the
weaker model; the stronger one did as well from a single large context.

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

You need Claude access and, for issue/PR/discussion history, a GitHub token (`export GITHUB_TOKEN=$(gh auth token)`
works). For Claude, either:

- set `ANTHROPIC_API_KEY` (billed per token). Docker and any server used by other people need this; or
- install [Claude Code](https://code.claude.com) and sign in. Without a key the app runs `claude -p` with your own
  login. That is for your own use on your own machine, and counts against your plan's limits.

The evaluation used the second way. The API path is covered by offline checks only.

```bash
cp .env.example .env        # add GITHUB_TOKEN, and ANTHROPIC_API_KEY if you use the API
```

### Docker

```bash
docker compose up --build   # app on http://localhost:8000, plus Qdrant for vector search
# index a repo from the UI, or:
docker compose exec app repo-assist ingest go-chi/chi
```

### Public demo

`render.yaml` deploys a free demo on Render with four prebuilt repositories and no secrets. Without a key, visitors can
open saved answers from the evaluation and search the evidence. With their own Claude, OpenAI or Gemini API key they
can ask anything, answered by the agent or by RAG-Fusion. The saved answers are to questions both modes got fully right, so they don't show the average quality;
the results table does. All evaluation scores are for Claude: other providers are supported but not measured in this version.

Visitors can also add a small public GitHub repository. It gets a light index: code, docs and the last 1,000 commits, with
keyword search only, because embedding on the free instance's fraction of a CPU would take far too long. The evaluation
scores don't apply to light indexes. Repositories are limited to 60 MB of history, 3,000 files and 80 MB of files, one is
indexed at a time, the newest three are kept, only the browser that added one can remove it, and all are lost when the server restarts.

`python evals/build_demo_bundle.py out.tar.gz` builds the index archive that `render.yaml` points to.

### Local

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt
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
| `DELETE` | `/api/repos/{id}` | Remove a repository and its index |
| `GET` | `/api/repos/{id}/freshness` | Whether upstream has newer commits than the index |
| `POST` | `/api/repos/{id}/ask` | `{"question": "...", "mode": "agent"}` (or `"rag_fusion"`): JSON answer with citations, quotes, trace and usage |
| `POST` | `/api/repos/{id}/ask/stream` | Same, as server-sent events: `tool_call`, `tool_result`, `answer`, `done` |
| `POST` | `/api/repos/{id}/search` | `{"question": "..."}`: the matching evidence, without a language model |
| `GET` | `/api/repos/{id}/examples` | Saved answers to sample questions |
| `GET` | `/api/config` | Whether this is a public demo, and the providers a visitor can use |

To use your own key for one question, send `X-Model-Provider` (`anthropic`, `openai` or `google`), `X-Model-Key` and,
optionally, `X-Model-Name`.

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
python evals/run_eval.py --split test2
pytest                                           # offline unit/integration tests
```

One run of `test2` made 439 model calls and took about 50 minutes through the CLI. It counts against your plan's usage
limits; a run that hits them stops cleanly and resumes from the cache.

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
  claude_cli.py  the signed-in Claude Code CLI as a plain model (local, personal use)
  retry.py       retries rate-limited model calls after the delay the provider asks for
  api.py         FastAPI (JSON + SSE) and static UI
  cli.py         repo-assist ingest | refresh | ask | repos | serve
frontend/        React + Vite UI
evals/           questions, human review, runner, report, judge + judge audit, retrieval ablation,
                 vector benchmark, statistics, LLM cache, rationale miner, results
tests/           offline tests (fixture git repos, hash embedder, scripted models)
docs/demo.jpg    the UI showing an answer
```

## Limitations

- **No human-graded result yet.** The questions were drafted by an AI assistant (`test2` was then approved by the
  author), and answers, judge and judge audit all use Claude models.
- **Small evaluation sets.** Read the intervals, not the point estimates.
- **Public repositories may be in the model's training data.** `closed_book` measures this for everything after `test1`.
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
