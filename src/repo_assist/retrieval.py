"""Evidence retrieval: hybrid search (BM25 + dense, fused with RRF), symbol lookup, grep, file reads.

Every result carries a `ref` (e.g. "httpx/_client.py:760-769", "PR#1274") that the
agent cites; the citation validator only accepts refs that a retrieval call
actually returned during the run.
"""

import re
import sqlite3
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path
from typing import Literal

import numpy as np

from repo_assist import store, vectors
from repo_assist.config import get_settings
from repo_assist.embeddings import Embedder, get_embedder
from repo_assist.ingest import git

CODE_KINDS = ("code", "doc")
HISTORY_KINDS = ("commit", "issue", "pr", "discussion", "release")
RRF_K = 60            # standard reciprocal-rank-fusion constant
CANDIDATES = 50       # per-retriever candidates fed into fusion
HISTORY_CANDIDATES = 200  # keyword hits are passages; many can belong to one thread

SearchMode = Literal["hybrid", "bm25", "dense"]

_STOPWORDS = set("""
a an and are as at be but by can could did do does doing for from had has have how i if in into is it
its me my not of on or our should so that the their them then there these they this to too was we were
what when where which who whom why will with would you your about exactly specific specifically
explain describe list name
""".split())


@dataclass
class Hit:
    id: int
    ref: str
    kind: str
    path: str | None
    start_line: int | None
    end_line: int | None
    symbol: str | None
    title: str | None
    text: str
    created_at: str | None
    parent: str | None = None
    score: float = 0.0
    passage_offset: int | None = None  # history hits found via a passage: where in the thread it is


# ---------------------------------------------------------------------------
# BM25 (SQLite FTS5)
# ---------------------------------------------------------------------------

def fts_query(query: str) -> str | None:
    terms = [t for t in dict.fromkeys(store.search_terms(query)) if t not in _STOPWORDS and len(t) > 1]
    return " OR ".join(f'"{t}"' for t in terms) or None


def bm25_search(conn: sqlite3.Connection, repo_id: str, query: str, kinds: tuple[str, ...],
                limit: int = CANDIDATES) -> list[tuple[int, float]]:
    match = fts_query(query)
    if match is None:
        return []
    rows = conn.execute(
        f"""SELECT c.id, bm25(chunks_fts) AS score
            FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid
            WHERE chunks_fts MATCH ? AND c.repo_id = ? AND c.kind IN ({','.join('?' * len(kinds))})
            ORDER BY score LIMIT ?""",
        (match, repo_id, *kinds, limit),
    ).fetchall()
    return [(r["id"], -r["score"]) for r in rows]  # FTS5 bm25: lower is better


# ---------------------------------------------------------------------------
# Dense (vectors.py: Qdrant HNSW, or exact cosine in-process)
# ---------------------------------------------------------------------------

def dense_search(conn: sqlite3.Connection, repo_id: str, query: str, kinds: tuple[str, ...],
                 embedder: Embedder | None = None, limit: int = CANDIDATES) -> list[tuple[int, float]]:
    if conn.execute("SELECT 1 FROM chunks WHERE repo_id = ? AND embedding IS NOT NULL LIMIT 1", (repo_id,)).fetchone() is None:
        return []  # a light index: keyword search only
    query_vector = (embedder or get_embedder()).embed_query(query)
    return vectors.get_index().search(conn, repo_id, np.asarray(query_vector, dtype=np.float32), kinds, limit)


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Score(d) = sum over rankings of 1 / (k + rank(d)). Robust to incomparable score scales."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


def search(repo_id: str, query: str, kinds: tuple[str, ...] = CODE_KINDS, k: int = 8,
           mode: SearchMode = "hybrid", embedder: Embedder | None = None,
           conn: sqlite3.Connection | None = None) -> list[Hit]:
    own_conn = conn is None
    conn = conn or store.connect()
    try:
        if mode == "bm25":
            ranked = bm25_search(conn, repo_id, query, kinds)
        elif mode == "dense":
            ranked = dense_search(conn, repo_id, query, kinds, embedder)
        else:
            lexical = [i for i, _ in bm25_search(conn, repo_id, query, kinds)]
            semantic = [i for i, _ in dense_search(conn, repo_id, query, kinds, embedder)]
            ranked = reciprocal_rank_fusion([lexical, semantic])
        return _load_hits(conn, ranked[:k])
    finally:
        if own_conn:
            conn.close()


def _load_hits(conn: sqlite3.Connection, ranked: list[tuple[int, float]]) -> list[Hit]:
    if not ranked:
        return []
    ids = [i for i, _ in ranked]
    rows = conn.execute(
        f"""SELECT id, ref, kind, path, start_line, end_line, symbol, title, text, created_at, parent
            FROM chunks WHERE id IN ({','.join('?' * len(ids))})""", ids,
    ).fetchall()
    by_id = {r["id"]: r for r in rows}
    return [Hit(**dict(by_id[i]), score=s) for i, s in ranked if i in by_id]


def search_history(repo_id: str, query: str, k: int = 8, mode: SearchMode = "hybrid",
                   embedder: Embedder | None = None, conn: sqlite3.Connection | None = None) -> list[Hit]:
    """Search threads, commits and releases, matching keywords at passage (comment) level.

    Keyword search ranks passages and vector search ranks whole threads, so each ranking is
    first reduced to threads (a thread ranks where its best passage does) and the two are then
    fused. Fusing raw chunk ids would never credit a thread for being found both ways.

    Returns one hit per thread, best first. When a passage matched, the hit's text is
    that passage and `passage_offset` says where it sits in the thread.
    """
    own_conn = conn is None
    conn = conn or store.connect()
    kinds = (*HISTORY_KINDS, "passage")
    try:
        rankings = []
        if mode != "dense":
            rankings.append([i for i, _ in bm25_search(conn, repo_id, query, kinds, HISTORY_CANDIDATES)])
        if mode != "bm25":
            rankings.append([i for i, _ in dense_search(conn, repo_id, query, kinds, embedder)])
        found = {h.id: h for h in _load_hits(conn, [(i, 0.0) for i in {i for r in rankings for i in r}])}

        best_passage: dict[str, Hit] = {}
        threads: list[list[str]] = []
        for ranking in rankings:
            refs: dict[str, None] = {}
            for hit in (found[i] for i in ranking if i in found):
                ref = hit.parent or hit.ref
                refs.setdefault(ref)
                if hit.kind == "passage":
                    best_passage.setdefault(ref, hit)
            threads.append(list(refs))

        results = []
        for ref, score in reciprocal_rank_fusion(threads)[:k]:
            thread = _chunk_by_ref(conn, repo_id, ref)
            if thread is None:
                continue
            thread.score = score
            passage = best_passage.get(ref)
            if passage is not None:  # show the comment that matched, not the start of the thread
                thread.text, thread.passage_offset = passage.text, int(passage.ref.rsplit("@", 1)[1])
            results.append(thread)
        return results
    finally:
        if own_conn:
            conn.close()


def _chunk_by_ref(conn: sqlite3.Connection, repo_id: str, ref: str) -> Hit | None:
    row = conn.execute(
        """SELECT id, ref, kind, path, start_line, end_line, symbol, title, text, created_at, parent
           FROM chunks WHERE repo_id = ? AND ref = ?""", (repo_id, ref)).fetchone()
    return Hit(**dict(row)) if row else None


def releases_mentioning(repo_id: str, number: int, limit: int = 3) -> list[str]:
    """Releases whose notes mention '#number', oldest first: usually the one that shipped the change."""
    with store.session() as conn:
        rows = conn.execute("""SELECT ref, text FROM chunks WHERE repo_id = ? AND kind = 'release' AND text LIKE ?
                               ORDER BY created_at""", (repo_id, f"%#{number}%")).fetchall()
        pulls = conn.execute("""SELECT ref, text FROM chunks WHERE repo_id = ? AND kind = 'release' AND text LIKE ?
                                ORDER BY created_at""", (repo_id, f"%/{number}%")).fetchall()
    pattern = re.compile(rf"(?:#|/pull/|/issues/){number}\b")
    return list(dict.fromkeys(r["ref"] for r in (*rows, *pulls) if pattern.search(r["text"])))[:limit]


def get_chunk(repo_id: str, ref: str) -> Hit | None:
    with store.session() as conn:
        row = conn.execute(
            """SELECT id, ref, kind, path, start_line, end_line, symbol, title, text, created_at, parent
               FROM chunks WHERE repo_id = ? AND lower(ref) = lower(?)""", (repo_id, ref),
        ).fetchone()
    return Hit(**dict(row)) if row else None


# ---------------------------------------------------------------------------
# Symbols
# ---------------------------------------------------------------------------

def find_definitions(repo_id: str, name: str, limit: int = 10) -> list[dict]:
    """Match `name` against simple and qualified names ("get", "Client.get", "httpx.Client.get")."""
    short = name.strip().strip("`").split("(")[0].split(".")[-1]
    with store.session() as conn:
        rows = conn.execute(
            "SELECT * FROM symbols WHERE repo_id = ? AND name = ? ORDER BY length(qualified_name) LIMIT 50",
            (repo_id, short),
        ).fetchall()
    qualified = name.strip().strip("`").split("(")[0]
    exact = [dict(r) for r in rows if qualified.endswith(r["qualified_name"])]
    return (exact or [dict(r) for r in rows])[:limit]


def find_callers(repo_id: str, name: str, limit: int = 30) -> list[dict]:
    short = name.strip().strip("`").split("(")[0].split(".")[-1]
    with store.session() as conn:
        rows = conn.execute(
            "SELECT caller, path, line FROM calls WHERE repo_id = ? AND callee = ? ORDER BY path, line LIMIT ?",
            (repo_id, short, limit),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Raw repository access (pinned checkout)
# ---------------------------------------------------------------------------

_tracked_cache: dict[str, tuple[str, list[str]]] = {}


def repo_dir(repo_id: str) -> Path:
    """The working tree of the commit the current index was built from."""
    clone_dir = get_settings().repos_dir / repo_id
    with store.session() as conn:
        repo = store.get_repo(conn, repo_id)
    if repo and repo["commit_sha"]:
        tree = git.checkout_dir(clone_dir, repo["commit_sha"])
        if tree.is_dir():
            return tree
    return clone_dir  # indexed before per-commit checkouts existed


def clean_path(path: str) -> str:
    """'./src/a.py' and '/src/a.py' -> 'src/a.py'; dotfiles such as '.github/x.yml' keep their dot."""
    path = path.strip().strip("`")
    while path.startswith(("./", "/")):
        path = path.removeprefix("./").lstrip("/")
    return path


def _read_bytes(root: Path, path: str) -> bytes:
    """Read a tracked file, refusing anything that resolves outside the checkout."""
    full = root / path
    if full.is_symlink() or not full.resolve().is_relative_to(root.resolve()):
        raise KeyError(path)
    return full.read_bytes()


def tracked_files(repo_id: str) -> list[str]:
    root = repo_dir(repo_id)
    head = git._git(root, "rev-parse", "HEAD").strip()
    cached = _tracked_cache.get(repo_id)
    if cached is None or cached[0] != head:
        _tracked_cache[repo_id] = cached = (head, git.tracked_files(root))
    return cached[1]


def read_lines(repo_id: str, path: str, start: int, end: int) -> tuple[list[str], int, int, int]:
    """Return (lines, start, end, total_lines) for a tracked file. Raises KeyError if not tracked."""
    path = clean_path(path)
    if path not in set(tracked_files(repo_id)):
        raise KeyError(path)
    lines = _read_bytes(repo_dir(repo_id), path).decode("utf-8", errors="replace").splitlines()
    start = max(1, start)
    end = min(len(lines), max(start, end))
    return lines[start - 1:end], start, end, len(lines)


def grep(repo_id: str, pattern: str, path_glob: str | None = None, ignore_case: bool = False,
         max_matches: int = 40) -> tuple[list[tuple[str, int, str]], int]:
    """Regex search over tracked text files. Returns (matches, total_match_count)."""
    regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    root = repo_dir(repo_id)
    matches, total = [], 0
    for path in tracked_files(repo_id):
        if path_glob and not fnmatch(path, path_glob):
            continue
        file_path = root / path
        try:
            if file_path.stat().st_size > 1_000_000:
                continue
            text = _read_bytes(root, path).decode("utf-8")
        except (UnicodeDecodeError, OSError, KeyError):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                total += 1
                if len(matches) < max_matches:
                    matches.append((path, lineno, line.strip()[:200]))
    return matches, total
