# Design decisions

| Decision | Why | Cost |
|---|---|---|
| **One agent, not several** | An earlier version had a planner, three specialists and a verifier. It scored below a simpler pipeline (35.7% vs 41.1%). | No parallel work |
| **Citations checked in code** | Every tool records what it showed the model. An answer that cites anything else, leaves a paragraph uncited or misquotes a source is sent back. | Some extra model calls |
| **History is evidence** | The reason for a piece of code is usually in a commit, issue or PR. `code_history` follows `git log -L` from lines to commits to the threads they mention. | Needs a GitHub token |
| **Keyword and vector search together** | Identifiers need exact matching and questions need meaning. The two rankings are merged with reciprocal rank fusion. | Embedding is slow on a CPU |
| **SQLite first, Qdrant optional** | Exact search in memory takes 2 ms at one repository's size, against 12 ms for Qdrant. Qdrant is faster from roughly 100,000 vectors. | Two backends to maintain |
| **Local embeddings** (bge-small) | No rate limits or cost per text. | Weaker on code than larger models |
| **Calls matched by name** | Resolving types in every language is a project of its own. The agent reads the code to confirm. | False matches on common names |

**What the checks prove:** that a citation is real and a quote is exact. They don't prove that the source supports the
sentence next to it. The [evaluation](evaluation.md) measures that.

**Re-indexing** never breaks a working index. Each commit has its own checkout, and the new index replaces the old one in
a single step once it is complete.

## Security

- Symlinks and submodules are never followed, and file reads can't leave the checkout.
- Answers are shown without images or raw HTML and link only to GitHub, so text planted in a repository can't make the
  browser send data elsewhere.
- With the Claude Code CLI, its own tools, settings and MCP servers are switched off.
- Questions and the text the model reads go to the model provider. Check your plan's data settings before indexing private code.

## The public demo

`render.yaml` runs it on Render's free plan with `REPO_ASSIST_PUBLIC=1`, which means the server never uses a model of its
own. Four repositories are prebuilt with `evals/build_demo_bundle.py`. The saved answers are to questions both modes got
fully right, so they don't show average quality.

Visitors' repositories are limited to 60 MB of history, 3,000 files and 80 MB of files. One is indexed at a time and the
newest three are kept until the server restarts. Everyone can see them, but only the browser that added one can remove it.

## Code map

```text
src/repo_assist/
  ingest/       clone, parse code and docs, git and GitHub history
  retrieval.py  keyword, vector and merged search; symbols, grep, file reads
  vectors.py    exact search or Qdrant
  agent.py      prompts, the agent, RAG-Fusion and the other compared systems
  tools.py      the agent's tools and the record of what it was shown
  grounding.py  citation and quote checks
  visitor.py    visitors' own model keys
  api.py        web API         cli.py  command line
frontend/       React app
evals/          questions, runner, judge, statistics, results
```
