import json

import pytest
from fastapi.testclient import TestClient

from repo_assist import api, store, vectors


@pytest.fixture
def client(data_dir):
    with TestClient(api.app) as c:
        yield c


def test_list_and_get_repo(ingested_repo, client):
    repos = client.get("/api/repos").json()
    assert [r["id"] for r in repos] == [ingested_repo]
    assert client.get(f"/api/repos/{ingested_repo}").json()["status"] == "ready"
    assert client.get("/api/repos/nope").status_code == 404


@pytest.mark.parametrize("backend", ["exact", "qdrant"], indirect=True)
def test_remove_repo_deletes_its_index_and_files(ingested_repo, client, data_dir):
    assert client.delete(f"/api/repos/{ingested_repo}").status_code == 204
    assert client.get("/api/repos").json() == []
    assert list((data_dir / "repos").glob(f"{ingested_repo}*")) == []
    with store.session() as conn:
        assert conn.execute("SELECT (SELECT count(*) FROM chunks) + (SELECT count(*) FROM chunks_fts)").fetchone()[0] == 0
    if vectors.get_index().name == "qdrant":
        assert vectors.get_index().client.get_collections().collections == []


def test_create_repo_rejects_bad_urls(client):
    assert client.post("/api/repos", json={"url": "not a repo"}).status_code == 400


def test_ask_requires_indexed_repo(client):
    with store.session() as conn:
        store.upsert_repo(conn, "pending", "acme", "pending", "https://github.com/acme/pending")
    assert client.post("/api/repos/pending/ask", json={"question": "what is this?"}).status_code == 409
    assert client.post("/api/repos/missing/ask", json={"question": "what is this?"}).status_code == 404


def test_startup_marks_interrupted_ingests_failed(data_dir):
    with store.session() as conn:
        store.upsert_repo(conn, "stuck", "acme", "stuck", "https://github.com/acme/stuck")
        store.update_repo(conn, "stuck", status="ingesting")
    with TestClient(api.app) as c:
        repo = c.get("/api/repos/stuck").json()
    assert repo["status"] == "failed" and "restart" in repo["error"]


def test_stream_emits_tool_events_then_answer(ingested_repo, client, monkeypatch):
    async def fake_answer(repo_id, question, mode="agent", model=None, on_event=None):
        on_event({"type": "tool_call", "id": "1", "tool": "search_code", "args": {"query": question}})
        on_event({"type": "tool_result", "id": "1", "summary": "3 results", "refs": []})
        on_event({"type": "answer", "result": {"answer": "ok", "citations": []}})

    monkeypatch.setattr(api.agent, "answer", fake_answer)
    response = client.post(f"/api/repos/{ingested_repo}/ask/stream", json={"question": "how are timeouts set?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[len("data: "):]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["tool_call", "tool_result", "answer", "done"]


def test_stream_reports_errors(ingested_repo, client, monkeypatch):
    async def failing_answer(*args, **kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(api.agent, "answer", failing_answer)
    response = client.post(f"/api/repos/{ingested_repo}/ask/stream", json={"question": "anything?"})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[0]["type"] == "error"
    assert "model unavailable" not in events[0]["message"]  # internals go to the log, not to clients
    assert events[-1]["type"] == "done"


@pytest.mark.parametrize("status, body, expected_status, expected_text", [
    (429, "quotaId: GenerateRequestsPerDayPerProject", 503, "daily quota"),
    (429, "slow down", 503, "rate-limiting"),
    (403, "bad key", 502, "ANTHROPIC_API_KEY"),
])
def test_ask_explains_provider_failures(ingested_repo, client, monkeypatch, status, body, expected_status, expected_text):
    from pydantic_ai.exceptions import ModelHTTPError

    async def failing_answer(*args, **kwargs):
        raise ModelHTTPError(status, "some-model", body)

    monkeypatch.setattr(api.agent, "answer", failing_answer)
    response = client.post(f"/api/repos/{ingested_repo}/ask", json={"question": "anything?"})
    assert response.status_code == expected_status and expected_text in response.json()["detail"]


def test_api_token_is_enforced_when_set(ingested_repo, client, monkeypatch):
    from repo_assist.config import get_settings

    monkeypatch.setenv("REPO_ASSIST_API_TOKEN", "s3cret")
    get_settings.cache_clear()
    assert client.get("/api/repos").status_code == 401
    assert client.get("/api/repos", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/repos", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/api/health").status_code == 200


def test_responses_block_external_images(client):
    assert "img-src 'self' data:" in client.get("/api/health").headers["content-security-policy"]


def test_freshness_compares_with_upstream(ingested_repo, client, monkeypatch):
    monkeypatch.setattr(api, "upstream_sha", lambda owner, name, ref: "f" * 40)
    data = client.get(f"/api/repos/{ingested_repo}/freshness").json()
    assert data["stale"] is True and data["indexed_at"]
