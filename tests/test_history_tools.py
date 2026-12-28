"""Passage-level history search, git-backed tools, and agent variant toolsets."""

import asyncio
import subprocess

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from repo_assist import agent, embeddings, retrieval, store, tools
from repo_assist.config import get_settings
from repo_assist.ingest import github
from tests.conftest import HashEmbedder

DEEP_COMMENT = "We deliberately chose a five second default because hung connections block worker pools."
LONG_ISSUE = "Default timeouts\nissue#7 by @alice on 2025-01-01\n\nShould the client time out by default?\n\n" + \
    "\n\n".join(f"--- comment by @user{i} ---\n" + "Unrelated discussion about logging formats. " * 12
                for i in range(6)) + f"\n\n--- comment by @maintainer ---\n{DEEP_COMMENT}"


@pytest.fixture
def repo_with_history(data_dir, fixture_repo, monkeypatch):
    """Fixture repo with a long issue thread, a PR, and a second commit that links them."""
    from repo_assist import ingest
    from repo_assist.ingest import git

    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    get_settings.cache_clear()
    threads = [
        store.Chunk(kind="issue", ref="issue#7", title="Default timeouts", text=LONG_ISSUE,
                    created_at="2025-01-01T00:00:00Z", embed_text="Default timeouts"),
        store.Chunk(kind="pr", ref="PR#12", title="Make timeout configurable", text="Make timeout configurable\n\nFixes #7.",
                    created_at="2025-01-02T00:00:00Z"),
    ]
    monkeypatch.setattr(github, "fetch_thread_chunks", lambda *a, **k: list(threads))

    def fake_clone(owner, name, dest, ref=None):
        import shutil
        if not dest.exists():
            shutil.copytree(fixture_repo, dest)
            path = dest / "pkg" / "client.py"
            path.write_text(path.read_text().replace("DEFAULT_TIMEOUT = 5.0", "DEFAULT_TIMEOUT = 5.0  # seconds"))
            env = {"GIT_AUTHOR_NAME": "Dev", "GIT_AUTHOR_EMAIL": "d@x", "GIT_COMMITTER_NAME": "Dev",
                   "GIT_COMMITTER_EMAIL": "d@x", "PATH": "/usr/bin:/bin:/usr/local/bin"}
            subprocess.run(["git", "-C", str(dest), "commit", "-qam", "Make timeout configurable (#12)\n\nFixes #7"],
                           check=True, env=env)
        sha = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        return git.Checkout(path=dest, sha=sha, date="2026-01-01T00:00:00+00:00")

    monkeypatch.setattr(git, "clone", fake_clone)
    monkeypatch.setattr(embeddings, "_embedder", HashEmbedder())
    repo_id = ingest.register_repo("acme/widget")
    ingest.ingest(repo_id, embedder=HashEmbedder())
    return repo_id


def test_long_threads_get_keyword_passages(repo_with_history):
    with store.session() as conn:
        passages = conn.execute("SELECT ref, parent, embedding FROM chunks WHERE kind = 'passage'").fetchall()
    assert passages and all(p["parent"] == "issue#7" and p["embedding"] is None for p in passages)


@pytest.mark.parametrize("mode", ["bm25", "hybrid"])
def test_history_search_lands_on_the_matching_comment(repo_with_history, mode):
    # In hybrid mode the thread can also rank via its whole-text embedding; the result must still
    # show the matching comment rather than the start of the thread.
    hits = retrieval.search_history(repo_with_history, "five second default hung connections worker pools",
                                    mode=mode)
    top = next(h for h in hits[:3] if h.ref == "issue#7")
    assert top.kind == "issue"
    assert DEEP_COMMENT in top.text and top.passage_offset > 0
    assert LONG_ISSUE[top.passage_offset:].lstrip().startswith("--- comment by @maintainer")


def _run(repo_id, mode, calls, question="What changed the timeout?"):
    seen = {}

    def respond(messages, info):
        seen.setdefault("tools", {t.name for t in info.function_tools})
        returns = [p for m in messages for p in m.parts if isinstance(p, ToolReturnPart)]
        seen["returns"] = [r.content for r in returns]
        nxt = next(calls, None)
        if nxt is not None:
            return ModelResponse(parts=[nxt])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {
            "answer": "Unknown.", "citations": [], "abstained": True})])

    result = asyncio.run(agent.answer(repo_id, question, mode=mode, model=FunctionModel(respond)))
    return result, seen


def test_code_history_traces_lines_to_linked_threads(repo_with_history):
    with store.session() as conn:
        line = next(r["start_line"] for r in conn.execute(
            "SELECT start_line FROM chunks WHERE path = 'pkg/client.py' AND text LIKE '%DEFAULT_TIMEOUT = 5.0%'"))
    result, seen = _run(repo_with_history, "agent", iter([
        ToolCallPart("code_history", {"path": "pkg/client.py", "start_line": line, "end_line": line + 3}),
        ToolCallPart("read_thread", {"ref": "PR#12"}),
    ]))
    history = seen["returns"][0]
    assert "Make timeout configurable (#12)" in history and "linked: issue#7, PR#12" in history
    assert "Linked threads mentioned here: issue#7" in seen["returns"][1]
    assert any(ref.startswith("commit:") for ref in result.evidence)


def test_fusion_credits_a_thread_found_by_both_retrievers(repo_with_history, monkeypatch):
    """Keywords match a passage and vectors match its thread: different chunks, but the same thread."""
    with store.session() as conn:
        ids = {r["ref"]: r["id"] for r in conn.execute("SELECT ref, id FROM chunks")}
    passage = next(i for ref, i in ids.items() if ref.startswith("issue#7@"))
    commits = [i for ref, i in ids.items() if ref.startswith("commit:")]
    monkeypatch.setattr(retrieval, "bm25_search", lambda *a, **k: [(commits[0], 3.0), (passage, 2.0)])
    monkeypatch.setattr(retrieval, "dense_search", lambda *a, **k: [(ids["PR#12"], 0.9), (ids["issue#7"], 0.8)])
    hits = retrieval.search_history(repo_with_history, "anything")
    assert hits[0].ref == "issue#7" and hits[0].score == pytest.approx(2 / 62)
    assert hits[0].passage_offset is not None


def test_releases_mentioning(repo_with_history):
    with store.session() as conn:
        store.insert_chunks(conn, repo_with_history, [
            store.Chunk(kind="release", ref="release:v2", text="- Configurable timeouts (#12)", created_at="2025-02-01"),
            store.Chunk(kind="release", ref="release:v3", text="- Unrelated (#120)", created_at="2025-03-01"),
            store.Chunk(kind="release", ref="release:v4", text="- By @x in https://github.com/a/b/pull/12", created_at="2025-04-01"),
        ], [None, None, None])
    assert retrieval.releases_mentioning(repo_with_history, 12) == ["release:v2", "release:v4"]


def test_agent_toolset():
    assert {t.__name__ for t in tools.TOOLS} == {
        "search_code", "search_history", "read_thread", "code_history", "find_symbol", "read_file", "grep", "list_files"}
