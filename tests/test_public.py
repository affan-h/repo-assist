"""The public demo: visitors bring their own model key, and can't spend the owner's or see each other's."""

import logging

import pytest
from fastapi.testclient import TestClient
from pydantic_ai.exceptions import ModelHTTPError

from repo_assist import api, embeddings
from repo_assist.config import get_settings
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


def test_visitors_cannot_add_repositories(public):
    assert public.post("/api/repos", json={"url": "acme/x"}).status_code == 403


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
