"""Fetch issues, pull requests, discussions (with comments) and releases via the GitHub GraphQL API.

Threads, comments and reviews written after the indexed commit are skipped, so the
history index matches the code snapshot. (GitHub only serves the current text of a
post, so a later edit to an older post can't be undone.)
"""

import re
import time
from collections.abc import Callable

import httpx

from repo_assist.store import Chunk

GRAPHQL_URL = "https://api.github.com/graphql"
MAX_THREAD_CHARS = 30_000
COMMENTS_PER_THREAD = 30
REVIEWS_PER_PR = 15
REVIEW_THREADS_PER_PR = 20       # line-level review discussions, where many design decisions are argued
COMMENTS_PER_REVIEW_THREAD = 6
MAX_RATE_LIMIT_WAIT = 900        # seconds; beyond this the fetch stops and the index is marked partial

_POST = "body createdAt author { login }"
_COMMENTS = f"comments(first: {COMMENTS_PER_THREAD}) {{ nodes {{ {_POST} }} }}"
_REVIEWS = (f"reviews(first: {REVIEWS_PER_PR}) {{ nodes {{ {_POST} }} }} "
            f"reviewThreads(first: {REVIEW_THREADS_PER_PR}) {{ nodes {{ path "
            f"comments(first: {COMMENTS_PER_REVIEW_THREAD}) {{ nodes {{ {_POST} }} }} }} }}")
_FIELDS = {
    "issues": f"number title body createdAt author {{ login }} {_COMMENTS}",
    "pullRequests": f"number title body createdAt mergedAt author {{ login }} {_COMMENTS} {_REVIEWS}",
    "discussions": f"number title body createdAt author {{ login }} answer {{ body createdAt author {{ login }} }} {_COMMENTS}",
    "releases": "tagName name description createdAt",
}
_KIND = {"issues": "issue", "pullRequests": "pr", "discussions": "discussion", "releases": "release"}
_REF_PREFIX = {"issue": "issue#", "pr": "PR#", "discussion": "discussion#"}

_QUERY = """
query($owner: String!, $name: String!, $cursor: String, $pageSize: Int!) {
  repository(owner: $owner, name: $name) {
    %(connection)s(first: $pageSize, after: $cursor, orderBy: {field: CREATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes { %(fields)s }
    }
  }
}
"""

_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def thread_ref(kind: str, number: int) -> str:
    return f"{_REF_PREFIX[kind]}{number}"


def fetch_thread_chunks(owner: str, name: str, token: str, created_before: str, max_threads: int,
                        progress: Callable[[str], None] = lambda _: None,
                        warnings: list[str] | None = None) -> list[Chunk]:
    """All threads up to `created_before`. `max_threads` applies to each kind separately, so a repo
    with many issues still gets its pull requests. What had to be left out is added to `warnings`."""
    chunks: list[Chunk] = []
    warnings = warnings if warnings is not None else []
    with httpx.Client(headers={"Authorization": f"Bearer {token}"}, timeout=60) as client:
        for connection in ("releases", "issues", "pullRequests", "discussions"):
            kind_chunks: list[Chunk] = []
            try:
                truncated = _fetch_connection(client, owner, name, connection, created_before, max_threads, kind_chunks)
                if truncated:
                    warnings.append(f"Only the newest {max_threads} {connection} are indexed")
            except (httpx.TransportError, RuntimeError) as exc:  # keep what was fetched, and the other kinds
                warnings.append(f"{connection} are incomplete ({len(kind_chunks)} fetched): {exc}")
            chunks.extend(kind_chunks)
            progress(f"Fetched {len(kind_chunks)} {connection}")
    return chunks


def _fetch_connection(client: httpx.Client, owner: str, name: str, connection: str,
                      created_before: str, limit: int, chunks: list[Chunk]) -> bool:
    """Append threads to `chunks`, newest first. Returns True if `limit` cut older ones off."""
    query = _QUERY % {"connection": connection, "fields": _FIELDS[connection]}
    cursor, page_size = None, 25
    while True:
        data = _graphql(client, query, {"owner": owner, "name": name, "cursor": cursor, "pageSize": page_size})
        if data is None:  # page too heavy for GitHub's timeout: retry it smaller
            if page_size <= 10:
                raise RuntimeError(f"GitHub GraphQL kept failing for {connection}")
            page_size //= 2
            continue
        page = data["repository"][connection]
        for node in page["nodes"]:
            if node["createdAt"] > created_before:
                continue
            if len(chunks) >= limit:
                return True
            kind = _KIND[connection]
            chunks.append(_release_chunk(node) if kind == "release" else _thread_chunk(kind, node, created_before))
        if not page["pageInfo"]["hasNextPage"]:
            return False
        cursor = page["pageInfo"]["endCursor"]


def _graphql(client: httpx.Client, query: str, variables: dict) -> dict | None:
    for attempt in range(4):
        response = client.post(GRAPHQL_URL, json={"query": query, "variables": variables})
        if response.status_code in (502, 504):
            return None
        if response.status_code in (403, 429) and "rate limit" in response.text.lower():
            _wait_for_rate_limit(response, attempt)
            continue
        response.raise_for_status()
        payload = response.json()
        # The hourly GraphQL budget running out is reported as a 200 with an error in the body.
        if any(e.get("type") == "RATE_LIMITED" for e in payload.get("errors") or []):
            _wait_for_rate_limit(response, attempt)
            continue
        if payload.get("errors"):
            message = payload["errors"][0].get("message", "")
            if "timeout" in message.lower() or "something went wrong" in message.lower():
                return None
            raise RuntimeError(f"GitHub GraphQL error: {message}")
        return payload["data"]
    raise RuntimeError("GitHub GraphQL rate limit not recovering")


def _wait_for_rate_limit(response: httpx.Response, attempt: int) -> None:
    delay = 30 * (attempt + 1)
    if "retry-after" in response.headers:
        delay = int(response.headers["retry-after"])
    elif response.headers.get("x-ratelimit-remaining") == "0" and "x-ratelimit-reset" in response.headers:
        delay = max(1, int(response.headers["x-ratelimit-reset"]) - int(time.time()) + 1)
    if delay > MAX_RATE_LIMIT_WAIT:
        raise RuntimeError(f"GitHub rate limit resets in {delay // 60} minutes; re-index after that")
    time.sleep(delay)


def _clean(text: str | None) -> str:
    return _HTML_COMMENT.sub("", text or "").strip()


def _posts(connection: dict | None, created_before: str) -> list[tuple[str, str]]:
    """(author, text) of the non-empty posts written up to `created_before`."""
    return [((p.get("author") or {}).get("login", "ghost"), _clean(p["body"]))
            for p in (connection or {}).get("nodes", [])
            if p.get("createdAt", "") <= created_before and _clean(p["body"])]


def _thread_chunk(kind: str, node: dict, created_before: str = "9999") -> Chunk:
    author = (node.get("author") or {}).get("login", "ghost")
    title, body = node["title"], _clean(node["body"])
    status = ""
    if kind == "pr":
        status = " (merged)" if node.get("mergedAt") else " (closed without merge)"
    parts = [f"{title}\n{_REF_PREFIX[kind]}{node['number']} by @{author} on {node['createdAt'][:10]}{status}",
             body]
    answer = node.get("answer")
    if answer and answer.get("createdAt", "") <= created_before:
        parts.append(f"--- accepted answer by @{(answer.get('author') or {}).get('login', 'ghost')} ---\n"
                     f"{_clean(answer['body'])}")
    for commenter, comment in _posts(node["comments"], created_before):
        parts.append(f"--- comment by @{commenter} ---\n{comment}")
    for reviewer, review in _posts(node.get("reviews"), created_before):
        parts.append(f"--- review by @{reviewer} ---\n{review}")
    for thread in (node.get("reviewThreads") or {}).get("nodes", []):
        for reviewer, comment in _posts(thread["comments"], created_before):
            parts.append(f"--- review comment by @{reviewer} on {thread['path']} ---\n{comment}")
    text = "\n\n".join(p for p in parts if p)[:MAX_THREAD_CHARS]
    return Chunk(
        kind=kind, ref=thread_ref(kind, node["number"]), title=title, text=text,
        created_at=node["createdAt"], embed_text=f"{title}\n{body}"[:2000],
    )


def _release_chunk(node: dict) -> Chunk:
    tag, title = node["tagName"], node["name"] or node["tagName"]
    body = _clean(node["description"])
    return Chunk(
        kind="release", ref=f"release:{tag}", title=title, created_at=node["createdAt"],
        text=f"{title}\nRelease {tag} on {node['createdAt'][:10]}\n\n{body}"[:MAX_THREAD_CHARS],
        embed_text=f"Release {title}\n{body}"[:2000],
    )


PASSAGE_CHARS = 1200
PASSAGE_KINDS = {"issue", "pr", "discussion", "release"}
_SEGMENT_BOUNDARY = re.compile(r"\n\n(?=--- )")


def split_passages(chunk: Chunk) -> list[Chunk]:
    """Split a long thread into comment-sized passages for keyword search.

    Each passage keeps its character offset in the thread (ref "issue#572@4810"),
    so search can point the agent at the exact comment instead of the thread's start.
    """
    if chunk.kind not in PASSAGE_KINDS or len(chunk.text) <= PASSAGE_CHARS:
        return []
    passages = []
    for segment in _segments(chunk.text):
        start, text = segment
        passages.append(Chunk(
            kind="passage", ref=f"{chunk.ref}@{start}", title=chunk.title, text=text,
            created_at=chunk.created_at, parent=chunk.ref,
        ))
    return passages


def _segments(text: str) -> list[tuple[int, str]]:
    """(offset, text) pieces: one per comment, long comments split at paragraph breaks."""
    bounds = [0] + [m.start() + 2 for m in _SEGMENT_BOUNDARY.finditer(text)] + [len(text)]
    pieces = []
    for seg_start, seg_end in zip(bounds, bounds[1:]):
        start = seg_start
        while start < seg_end:
            end = min(start + PASSAGE_CHARS, seg_end)
            if end < seg_end:  # prefer to break at a paragraph, then a line
                cut = max(text.rfind("\n\n", start + PASSAGE_CHARS // 2, end), text.rfind("\n", start + PASSAGE_CHARS // 2, end))
                end = cut if cut > start else end
            piece = text[start:end].strip()
            if piece:
                pieces.append((start, piece))
            start = end
    return pieces
