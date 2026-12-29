"""The public demo: visitors bring their own model key, and can't spend the owner's or see each other's."""

import logging
import shutil

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic_ai.exceptions import ModelHTTPError

from repo_assist import api, embeddings, retrieval, store
from repo_assist.config import get_settings
from repo_assist.ingest import git
from repo_assist.visitor import PROVIDERS, BadCredentials, visitor_model
from tests.conftest import HashEmbedder

KEY = "sk-visitor-0123456789abcdef"
HEADERS = {"X-Model-Provider": "anthropic", "X-Model-Key": KEY}
ASK = {"question": "how are timeouts set?"}


@pytest.fixture
def public(data_dir, monkeypatch):
    monkeypatch.setenv("REPO_ASSIST_PUBLIC", "1")
    get_settings.cache_clear()
    with TestClient(api.app) as c:
        yield c


@pytest.mark.parametrize("provider", PROVIDERS)
def test_visitor_model_uses_the_visitors_key(provider, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, "the-owners-key-000000")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://elsewhere.invalid")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://elsewhere.invalid")
    model = visitor_model(provider, KEY)
    client = model.client
    used = client._api_client.api_key if provider == "google" else client.api_key
    assert used == KEY
    assert model.model_name == PROVIDERS[provider].default_model
    assert "elsewhere" not in str(model.base_url)


@pytest.mark.parametrize("args", [("ollama", KEY), ("openai", "short"), ("openai", KEY + "\n"), ("openai", KEY, "../x y")])
def test_bad_credentials_are_refused_without_echoing_them(args):
    with pytest.raises(BadCredentials) as exc:
        visitor_model(*args)
    assert KEY not in str(exc.value)


def test_public_server_never_uses_its_own_model(ingested_repo, public, monkeypatch):
    async def must_not_run(*args, **kwargs):
        raise AssertionError("the owner's model was used")

    monkeypatch.setattr(api.agent, "answer", must_not_run)
    for path in ("ask", "ask/stream"):
        response = public.post(f"/api/repos/{ingested_repo}/{path}", json=ASK)
        assert response.status_code == 400 and "your own" in response.json()["detail"]


def offline(*args, **kwargs):
    raise httpx.ConnectError("offline")


def test_a_giant_repository_is_refused_at_once(adding, monkeypatch):
    monkeypatch.setattr(api.httpx, "get", lambda *a, **k: httpx.Response(200, json={"size": 6_000_000}))
    response = adding.post("/api/repos", json={"url": "acme/giant"})
    assert response.status_code == 400 and "too large" in response.json()["detail"]
    assert adding.jobs == [] and adding.get("/api/repos/giant").status_code == 404


@pytest.fixture
def adding(public, monkeypatch):
    """A public server whose indexing jobs are recorded instead of run."""
    jobs = []
    monkeypatch.setattr(api.httpx, "get", offline)
    monkeypatch.setattr(api._ingest_pool, "submit", lambda fn, *args: jobs.append((fn, args)))
    public.jobs = jobs
    return public


def add(client, url, status="ready"):
    response = client.post("/api/repos", json={"url": url})
    if response.status_code == 202:
        with store.session() as conn:
            store.update_repo(conn, response.json()["id"], status=status, stats={"code": 1})
    return response


def test_visitor_repositories_are_indexed_one_at_a_time(adding):
    assert add(adding, "acme/one", status="ingesting").status_code == 202
    assert adding.jobs[0][0] is api._run_visitor_ingest
    assert add(adding, "acme/two").status_code == 409


def test_only_the_newest_visitor_repositories_are_kept(ingested_repo, adding, monkeypatch):
    clock = iter(f"2027-01-01T00:00:{n:02d}+00:00" for n in range(60))
    monkeypatch.setattr(store, "now_iso", lambda: next(clock))
    for name in ("a", "b", "c", "d"):
        assert add(adding, f"acme/{name}").status_code == 202
    ids = {r["id"] for r in adding.get("/api/repos").json()}
    assert ids == {ingested_repo, "b", "c", "d"}  # the prebuilt one is never evicted


def test_failed_repositories_are_dropped_before_working_ones(adding, monkeypatch):
    clock = iter(f"2027-01-01T00:00:{n:02d}+00:00" for n in range(60))
    monkeypatch.setattr(store, "now_iso", lambda: next(clock))
    for name, status in (("a", "ready"), ("b", "failed"), ("c", "ready"), ("d", "ready")):
        add(adding, f"acme/{name}", status=status)
    assert {r["id"] for r in adding.get("/api/repos").json()} == {"a", "c", "d"}


def test_only_the_visitor_who_added_a_repository_can_remove_it(ingested_repo, adding):
    token = add(adding, "acme/mine").json()["remove_token"]
    assert token not in adding.get("/api/repos").text + adding.get("/api/repos/mine").text
    assert "remove_token" not in adding.post("/api/repos", json={"url": "acme/mine"}).json()  # a second visitor
    for headers in ({}, {"X-Remove-Token": "guess"}):
        assert adding.delete("/api/repos/mine", headers=headers).status_code == 403
        assert adding.delete(f"/api/repos/{ingested_repo}", headers=headers).status_code == 403
    assert adding.delete(f"/api/repos/{ingested_repo}", headers={"X-Remove-Token": token}).status_code == 403
    assert adding.delete("/api/repos/mine", headers={"X-Remove-Token": token}).status_code == 204
    assert adding.get("/api/repos/mine").status_code == 404


def test_a_repository_being_indexed_cannot_be_removed(adding):
    token = add(adding, "acme/busy", status="ingesting").json()["remove_token"]
    assert adding.delete("/api/repos/busy", headers={"X-Remove-Token": token}).status_code == 409


def test_visitors_cannot_replace_a_prebuilt_repository(ingested_repo, adding):
    before = adding.get(f"/api/repos/{ingested_repo}").json()
    assert adding.post("/api/repos", json={"url": "acme/widget", "ref": "other"}).json() == before
    assert adding.jobs == []


def test_a_failed_visitor_repository_gets_a_plain_message(public, monkeypatch):
    def missing(*args, **kwargs):
        raise RuntimeError("git clone failed: fatal: /home/app/secret-path")

    monkeypatch.setattr(api.ingest.git, "clone", missing)
    repo_id = api.ingest.register_repo("acme/none")
    api._run_visitor_ingest(repo_id, None)
    repo = public.get(f"/api/repos/{repo_id}").json()
    assert repo["status"] == "failed" and repo["error"] == "Couldn't download it from GitHub. Check the name, and that the repository is public."


def test_light_index_needs_no_embedding_model(public, fixture_repo, monkeypatch):
    def no_model():
        raise AssertionError("the embedding model was loaded")

    monkeypatch.setattr(api.ingest, "get_embedder", no_model)
    monkeypatch.setattr(retrieval, "get_embedder", no_model)
    real = git.clone
    monkeypatch.setattr(git, "_limited_clone", lambda args, dest, limits: shutil.copytree(fixture_repo, dest))
    monkeypatch.setattr(git, "_resolve", lambda clone_dir, ref: git._git(clone_dir, "rev-parse", "HEAD").strip())
    assert git.clone is real
    repo_id = api.ingest.register_repo("acme/light")
    api._run_visitor_ingest(repo_id, None)
    repo = public.get(f"/api/repos/{repo_id}").json()
    assert repo["status"] == "ready", repo["error"]
    assert "Light index" in repo["stats"]["warnings"][0]
    found = public.post(f"/api/repos/{repo_id}/search", json={"question": "calculateRetryDelay"}).json()["citations"]
    assert found[0]["path"] == "src/retry.ts"


def test_clone_limits(fixture_repo, tmp_path):
    clone = ["clone", "--quiet", "--no-checkout", str(fixture_repo)]
    git._limited_clone([*clone, str(tmp_path / "ok")], tmp_path / "ok", git.Limits())
    with pytest.raises(git.RepoTooLarge):
        git._limited_clone([*clone, str(tmp_path / "big")], tmp_path / "big", git.Limits(clone_mb=0))
    assert not (tmp_path / "big").exists()

    git._check_tree(tmp_path / "ok", "HEAD", git.Limits())
    for limits in (git.Limits(files=1), git.Limits(checkout_mb=0)):
        with pytest.raises(git.RepoTooLarge):
            git._check_tree(tmp_path / "ok", "HEAD", limits)


@pytest.mark.parametrize("sent, used", [({}, "agent"), ({"mode": "agent"}, "agent"), ({"mode": "rag_fusion"}, "strong_rag")])
def test_visitor_chooses_the_mode(ingested_repo, public, monkeypatch, sent, used):
    modes = []

    async def record(repo_id, question, mode="agent", model=None, on_event=None):
        modes.append(mode)

    monkeypatch.setattr(api.agent, "answer", record)
    public.post(f"/api/repos/{ingested_repo}/ask/stream", json=ASK | sent, headers=HEADERS)
    assert modes == [used]
    assert public.post(f"/api/repos/{ingested_repo}/ask", json=ASK | {"mode": "closed_book"}, headers=HEADERS).status_code == 422


def test_a_failing_visitor_key_is_not_leaked(ingested_repo, public, monkeypatch, caplog):
    seen = []

    async def rejected(repo_id, question, model=None, **kwargs):
        seen.append(model)
        raise ModelHTTPError(401, "m", f"Incorrect API key provided: {KEY}")

    monkeypatch.setattr(api.agent, "answer", rejected)
    with caplog.at_level(logging.DEBUG):
        plain = public.post(f"/api/repos/{ingested_repo}/ask", json=ASK, headers=HEADERS)
        stream = public.post(f"/api/repos/{ingested_repo}/ask/stream", json=ASK, headers=HEADERS)
    assert plain.status_code == 502 and "rejected the API key" in plain.json()["detail"]
    assert "rejected the API key" in stream.text
    assert KEY not in plain.text + stream.text + caplog.text
    assert seen[0] is not seen[1]  # a client per request, not shared between visitors


def test_public_server_limits_answers_at_once(ingested_repo, public, monkeypatch):
    monkeypatch.setattr(api, "_answering", api.MAX_ANSWERS)
    assert public.post(f"/api/repos/{ingested_repo}/ask", json=ASK, headers=HEADERS).status_code == 503


def test_search_needs_no_model(ingested_repo, public, monkeypatch):
    monkeypatch.setattr(embeddings, "_embedder", HashEmbedder())
    found = public.post(f"/api/repos/{ingested_repo}/search", json={"question": "calculateRetryDelay"}).json()["citations"]
    assert any(c["path"] == "src/retry.ts" and "/blob/" in c["url"] and c["snippet"] for c in found)


def test_examples_match_the_indexed_commit(ingested_repo, public, monkeypatch):
    sha = public.get(f"/api/repos/{ingested_repo}").json()["commit_sha"]
    saved = [{"id": "a", "commit_sha": sha}, {"id": "b", "commit_sha": "0" * 40}]
    monkeypatch.setattr(api, "_examples", lambda: {ingested_repo: saved})
    assert [e["id"] for e in public.get(f"/api/repos/{ingested_repo}/examples").json()] == ["a"]


def test_config_says_what_visitors_can_use(public):
    config = public.get("/api/config").json()
    assert config["public"] is True and set(config["providers"]) == set(PROVIDERS)
