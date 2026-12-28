import json

import httpx

from repo_assist.ingest import github


def _post(body, created="2026-01-10T00:00:00Z", author="bob"):
    return {"body": body, "createdAt": created, "author": {"login": author}}


def _node(number, created, title="Title", body="Body <!-- template -->", comments=()):
    return {"number": number, "title": title, "body": body, "createdAt": created, "mergedAt": None,
            "author": {"login": "alice"}, "answer": None,
            "comments": {"nodes": [_post(c) for c in comments]}}


def _page(nodes, has_next=False, cursor=None):
    return {"pageInfo": {"hasNextPage": has_next, "endCursor": cursor}, "nodes": nodes}


def test_fetch_threads_skips_future_threads_and_paginates(monkeypatch):
    pages = {
        ("issues", None): _page([_node(9, "2026-03-01T00:00:00Z"), _node(5, "2026-01-05T00:00:00Z",
                                 comments=["Because it is faster."])], True, "c1"),
        ("issues", "c1"): _page([_node(1, "2025-01-01T00:00:00Z")]),
        ("pullRequests", None): _page([_node(7, "2026-01-02T00:00:00Z", title="Add retries")]),
        ("discussions", None): _page([]),
        ("releases", None): _page([{"tagName": "v1.0.0", "name": "1.0", "description": "Why: simpler API.",
                                    "createdAt": "2025-06-01T00:00:00Z"}]),
    }
    requested_sizes = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        connection = next(c for c in ("issues", "pullRequests", "discussions", "releases") if f"{c}(first" in payload["query"])
        requested_sizes.append(payload["variables"]["pageSize"])
        page = pages[(connection, payload["variables"]["cursor"])]
        return httpx.Response(200, json={"data": {"repository": {connection: page}}})

    real_client = httpx.Client
    monkeypatch.setattr(github.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    chunks = github.fetch_thread_chunks("acme", "widget", "token", "2026-02-01T00:00:00Z", max_threads=100)
    refs = [c.ref for c in chunks]
    assert refs == ["release:v1.0.0", "issue#5", "issue#1", "PR#7"]   # issue#9 is after the cutoff

    issue = chunks[1]
    assert "template" not in issue.text                               # HTML comments stripped
    assert "--- comment by @bob ---\nBecause it is faster." in issue.text
    assert issue.embed_text.startswith("Title\nBody")                 # embeddings use title + body only
    assert "(closed without merge)" in chunks[3].text
    assert chunks[0].kind == "release" and "Why: simpler API." in chunks[0].text


def test_heavy_pages_are_retried_smaller(monkeypatch):
    sizes = []

    def handler(request):
        size = json.loads(request.content)["variables"]["pageSize"]
        sizes.append(size)
        if size > 10:
            return httpx.Response(502)
        return httpx.Response(200, json={"data": {"repository": {"issues": _page([_node(1, "2020-01-01T00:00:00Z")])}}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        chunks = []
        truncated = github._fetch_connection(client, "a", "b", "issues", "2030-01-01T00:00:00Z", 10, chunks)
        assert not truncated
    assert sizes == [25, 12, 6] and [c.ref for c in chunks] == ["issue#1"]


def _serve(monkeypatch, handler):
    real_client = httpx.Client
    monkeypatch.setattr(github.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))


def _connection(request):
    query = json.loads(request.content)["query"]
    return next(c for c in ("issues", "pullRequests", "discussions", "releases") if f"{c}(first: $pageSize" in query)


def test_comments_and_reviews_after_the_cutoff_are_dropped():
    late = "2026-06-01T00:00:00Z"
    node = _node(7, "2026-01-02T00:00:00Z") | {
        "comments": {"nodes": [_post("Early comment"), _post("Written after the snapshot", late)]},
        "reviews": {"nodes": [_post("Looks right"), _post("", "2026-01-03T00:00:00Z")]},
        "reviewThreads": {"nodes": [{"path": "src/a.py", "comments": {"nodes": [
            _post("Keep this lazy so imports stay fast."), _post("Late reply", late)]}}]}}
    text = github._thread_chunk("pr", node, "2026-02-01T00:00:00Z").text
    assert "Early comment" in text and "--- review by @bob ---\nLooks right" in text
    assert "--- review comment by @bob on src/a.py ---\nKeep this lazy" in text
    assert "after the snapshot" not in text and "Late reply" not in text


def test_many_issues_do_not_crowd_out_pull_requests(monkeypatch):
    def handler(request):
        connection = _connection(request)
        nodes = [_node(n, "2020-01-01T00:00:00Z") for n in range(1, 21)] if connection == "issues" else \
            [_node(99, "2020-01-01T00:00:00Z")] if connection == "pullRequests" else []
        return httpx.Response(200, json={"data": {"repository": {connection: _page(nodes)}}})

    _serve(monkeypatch, handler)
    warnings = []
    chunks = github.fetch_thread_chunks("a", "b", "t", "2030-01-01T00:00:00Z", max_threads=5, warnings=warnings)
    assert [c.ref for c in chunks] == [f"issue#{n}" for n in range(1, 6)] + ["PR#99"]
    assert warnings == ["Only the newest 5 issues are indexed"]


def test_graphql_rate_limit_waits_then_continues(monkeypatch):
    waits, calls = [], []
    monkeypatch.setattr(github.time, "sleep", waits.append)

    def handler(request):
        calls.append(1)
        if len(calls) == 1:  # GitHub reports an exhausted hourly budget as a 200
            return httpx.Response(200, headers={"retry-after": "7"},
                                  json={"errors": [{"type": "RATE_LIMITED", "message": "API rate limit exceeded"}]})
        return httpx.Response(200, json={"data": {"repository": {_connection(request): _page([])}}})

    _serve(monkeypatch, handler)
    warnings = []
    github.fetch_thread_chunks("a", "b", "t", "2030-01-01T00:00:00Z", max_threads=5, warnings=warnings)
    assert waits == [7] and warnings == []


def test_one_failing_kind_keeps_the_others(monkeypatch):
    def handler(request):
        connection = _connection(request)
        if connection == "issues":
            return httpx.Response(200, json={"errors": [{"message": "boom"}]})
        nodes = [_node(3, "2020-01-01T00:00:00Z")] if connection == "pullRequests" else []
        return httpx.Response(200, json={"data": {"repository": {connection: _page(nodes)}}})

    _serve(monkeypatch, handler)
    warnings = []
    chunks = github.fetch_thread_chunks("a", "b", "t", "2030-01-01T00:00:00Z", max_threads=5, warnings=warnings)
    assert [c.ref for c in chunks] == ["PR#3"] and "issues are incomplete" in warnings[0]
