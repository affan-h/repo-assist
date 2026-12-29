"""HTTP API and static web app.

    GET  /api/repos                     list repositories
    POST /api/repos                     ingest {url, ref?} in the background (202)
    GET  /api/repos/{id}                status and stats
    DELETE /api/repos/{id}              remove it (on a public server: only whoever added it, with X-Remove-Token)
    GET  /api/repos/{id}/freshness      is the index behind the branch or tag it was built from?
    POST /api/repos/{id}/ask            answer {question} as JSON
    POST /api/repos/{id}/ask/stream     same, as server-sent events (tool calls live, then the answer)
    POST /api/repos/{id}/search         the evidence for {question}, without a language model
    GET  /api/repos/{id}/examples       saved answers to sample questions
    GET  /api/config                    what this server allows, and the model providers a visitor can use

`ask` uses the server's own model, or the visitor's if the request has X-Model-Provider and
X-Model-Key (and optionally X-Model-Name). With REPO_ASSIST_PUBLIC=1 the server's own model is
never used, so strangers can't spend its owner's quota, and repositories they add get a small,
keyword-only index (`ingest(light=True)`).

Set REPO_ASSIST_API_TOKEN to require `Authorization: Bearer <token>` on every /api route
except /api/health. Do that before exposing the server beyond your own machine: anyone who
can reach it can spend your model quota.
"""

import asyncio
import json
import logging
import os
import secrets
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Literal
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pydantic_ai.exceptions import AgentRunError, ModelHTTPError, UserError

from repo_assist import agent, ingest, retrieval, store
from repo_assist.claude_cli import ClaudeCliError, ClaudeCliLimit
from repo_assist.config import get_settings
from repo_assist.ingest.git import Limits, parse_repo_url, upstream_sha
from repo_assist.retry import is_daily_quota
from repo_assist.vectors import get_index
from repo_assist.visitor import PROVIDERS, BadCredentials, visitor_model

log = logging.getLogger(__name__)

# One ingestion at a time: it is CPU-bound (embedding) and writes a large transaction.
_ingest_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")

FRONTEND_DIR = Path(os.environ.get("REPO_ASSIST_FRONTEND_DIR",
                                   Path(__file__).resolve().parents[2] / "frontend" / "dist"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.init_db()
    with store.session() as conn:  # ingests interrupted by a restart will never finish
        conn.execute("""UPDATE repos SET status='failed', stage='Failed', error='Interrupted by a server restart'
                        WHERE status IN ('queued', 'ingesting')""")
    yield
    _ingest_pool.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="repo-assist", version="1.0.0", lifespan=lifespan)


# Answers are model output over untrusted repository text. If a repo talked the model into
# emitting an image or script, this stops the browser from loading it (and leaking data in its URL).
_CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; connect-src 'self'; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")


@app.middleware("http")
async def protect(request: Request, call_next):
    path, token = request.url.path, get_settings().api_token
    if token and path.startswith("/api/") and path != "/api/health":
        given = request.headers.get("authorization", "").removeprefix("Bearer ")
        if not secrets.compare_digest(given.encode(), token.encode()):
            return JSONResponse({"detail": "Missing or wrong API token"}, 401, {"WWW-Authenticate": "Bearer"})
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    if path not in ("/docs", "/redoc"):  # their scripts come from a CDN
        response.headers["Content-Security-Policy"] = _CSP
    return response


def _visitor_failure(exc: Exception) -> tuple[int, str]:
    """The same for a visitor's own key: what to fix is on their side, not in the server's settings."""
    if isinstance(exc, ModelHTTPError):
        if exc.status_code in (401, 403) or "API key not valid" in str(exc.body):
            return 502, "Your provider rejected the API key. Check it in the model settings."
        if exc.status_code == 404:
            return 502, "Your provider doesn't offer that model to this key. Try another model name."
        if exc.status_code == 429:
            return 503, "Your provider says this key is over its rate limit or out of credit."
        return 502, f"Your model provider returned an error (HTTP {exc.status_code}). Check the model name and your credit."
    if isinstance(exc, AgentRunError):
        return 502, "Your model provider could not be reached or gave an unusable response."
    return 500, "Something went wrong while answering."


def describe_failure(exc: Exception, visitor: bool = False) -> tuple[int, str]:
    """HTTP status and a message a user can act on for a failed answer."""
    if visitor:
        return _visitor_failure(exc)
    if isinstance(exc, ModelHTTPError):
        if is_daily_quota(exc):
            return 503, "The model provider's daily quota is used up. Try again tomorrow or configure another model."
        if exc.status_code == 429:
            return 503, "The model provider is rate-limiting requests. Try again in a minute."
        if exc.status_code in (401, 403):
            return 502, "The model provider rejected the API key. Check ANTHROPIC_API_KEY."
        return 502, f"The model provider returned an error (HTTP {exc.status_code})."
    if isinstance(exc, ClaudeCliLimit):
        return 503, "Your Claude plan's usage limit is reached. Try again after it resets, or use an API key."
    if isinstance(exc, ClaudeCliError):
        return 502, "The Claude CLI couldn't answer. Check that `claude` is installed and signed in, or set ANTHROPIC_API_KEY."
    if isinstance(exc, UserError):
        return 500, "The model isn't configured. Check ANTHROPIC_API_KEY and REPO_ASSIST_AGENT_MODEL."
    if isinstance(exc, AgentRunError):
        return 502, "The model provider could not be reached or gave an unusable response."
    return 500, "Something went wrong while answering. The server log has the details."


class IngestRequest(BaseModel):
    url: str = Field(description="GitHub URL or owner/name", examples=["encode/httpx"])
    ref: str | None = Field(default=None, description="Commit, tag or branch (default: default branch)")


# Public names for how an answer is produced. The evaluation calls RAG-Fusion `strong_rag`.
MODES = {"agent": "agent", "rag_fusion": "strong_rag"}


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: Literal["agent", "rag_fusion"] = "agent"


def _repo_or_404(repo_id: str) -> dict:
    with store.session() as conn:
        repo = store.get_repo(conn, repo_id)
    if repo is None:
        raise HTTPException(404, f"Repository {repo_id!r} not found")
    return repo


def _ready_or_409(repo_id: str) -> dict:
    repo = _repo_or_404(repo_id)
    if not repo["stats"]:  # never indexed; a re-ingest keeps serving the previous index
        raise HTTPException(409, f"Repository {repo_id!r} is not indexed yet (status: {repo['status']})")
    return repo


def _run_ingest(repo_id: str, ref: str | None) -> None:
    try:
        ingest.ingest(repo_id, ref=ref)
    except Exception:  # status and error are recorded on the repo row
        log.exception("Ingestion of %s failed", repo_id)


MAX_ANSWERS = 4  # at once, on a public server
_answering = 0


def _request_model(request: Request):
    """The visitor's model, or None for the server's own."""
    provider, key = request.headers.get("x-model-provider"), request.headers.get("x-model-key")
    if key:
        try:
            return visitor_model(provider or "", key.strip(), (request.headers.get("x-model-name") or "").strip() or None)
        except BadCredentials as exc:
            raise HTTPException(400, str(exc)) from None
    if get_settings().public:
        raise HTTPException(400, "Add your own model API key to ask new questions. "
                                 "The saved answers and evidence search work without one.")
    return None


async def _answer(repo_id: str, req: AskRequest, model, **kwargs):
    global _answering
    if get_settings().public and _answering >= MAX_ANSWERS:
        raise HTTPException(503, "The demo is busy. Try again in a minute.")
    _answering += 1
    try:
        return await agent.answer(repo_id, req.question, mode=MODES[req.mode], model=model, **kwargs)
    finally:
        _answering -= 1


def _failure(exc: Exception, model) -> tuple[int, str]:
    if isinstance(exc, HTTPException):
        return exc.status_code, exc.detail
    if model is not None:  # provider errors can quote part of the key, so log only what kind it was
        log.error("Answering with a visitor's key failed: %s %s", type(exc).__name__, getattr(exc, "status_code", ""))
    else:
        log.error("Answering failed", exc_info=exc)
    return describe_failure(exc, visitor=model is not None)


@lru_cache
def _examples() -> dict[str, list[dict]]:
    path = Path(__file__).with_name("examples.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


@app.get("/api/config")
def config() -> dict:
    return {"public": get_settings().public, "providers": {k: asdict(p) for k, p in PROVIDERS.items()}}


MAX_VISITOR_REPOS = 3
_remove_tokens: dict[str, str] = {}  # repo id -> secret given only to the visitor who added it
_visitor_lock = threading.Lock()


def _add_visitor_repo(req: IngestRequest) -> dict:
    """Queue a light index of a stranger's repository: one at a time, and only the newest few are kept."""
    owner, name = parse_repo_url(req.url)
    _refuse_if_huge(owner, name)
    with _visitor_lock:
        repo_id = ingest.resolve_repo_id(owner, name)
        with store.session() as conn:
            repos = store.list_repos(conn)
            existing = next((r for r in repos if r["id"] == repo_id), None)
            if existing and (existing["owner"].lower(), existing["name"].lower()) != (owner.lower(), name.lower()):
                raise HTTPException(409, "Another repository on this server already has that name.")
            if existing and existing["status"] != "failed" and (
                    not existing["added_by_visitor"] or existing["requested_ref"] == req.ref):
                return existing  # prebuilt, or already added
            if any(r["status"] in ("queued", "ingesting") for r in repos):
                raise HTTPException(409, "The demo is indexing another repository. Try again in a minute.")
            added = sorted((r for r in repos if r["added_by_visitor"] and r["id"] != repo_id),
                           key=lambda r: (r["status"] != "failed", r["updated_at"]))  # failed ones go first
            for old in added[:max(0, len(added) - MAX_VISITOR_REPOS + 1)]:
                _forget(conn, old["id"])
            if existing:
                _forget(conn, repo_id)
        ingest.register_repo(req.url, req.ref)
        with store.session() as conn:
            store.update_repo(conn, repo_id, added_by_visitor="1")
        _remove_tokens[repo_id] = secrets.token_urlsafe(24)
    _ingest_pool.submit(_run_visitor_ingest, repo_id, req.ref)
    return _repo_or_404(repo_id) | {"remove_token": _remove_tokens[repo_id]}


def _refuse_if_huge(owner: str, name: str) -> None:
    """Ask GitHub for the size first, so a giant repository doesn't hold up the queue until its clone is stopped."""
    try:
        reply = httpx.get(f"https://api.github.com/repos/{owner}/{name}", timeout=5, follow_redirects=True)
        size_mb = reply.json()["size"] / 1000 if reply.status_code == 200 else 0
    except (httpx.HTTPError, ValueError, KeyError):
        return  # unknown or rate-limited: the clone enforces the real limit
    if size_mb > 5 * Limits().clone_mb:  # GitHub's figure can be well above what a clone downloads
        raise HTTPException(400, f"This repository is about {size_mb:,.0f} MB, too large for the demo server.")


@app.delete("/api/repos/{repo_id}", status_code=204)
def remove_repo(repo_id: str, request: Request) -> None:
    with _visitor_lock:
        repo = _repo_or_404(repo_id)
        if get_settings().public:
            expected, given = _remove_tokens.get(repo_id), request.headers.get("x-remove-token", "")
            if not expected or not secrets.compare_digest(given.encode(), expected.encode()):
                raise HTTPException(403, "Only the visitor who added a repository can remove it.")
        if repo["status"] in ("queued", "ingesting"):
            raise HTTPException(409, "This repository is still being indexed. Remove it when that finishes.")
        with store.session() as conn:
            _forget(conn, repo_id)


def _forget(conn, repo_id: str) -> None:
    store.delete_repo(conn, repo_id)
    get_index().forget(repo_id)
    _remove_tokens.pop(repo_id, None)
    clone_dir = get_settings().repos_dir / repo_id
    for path in (clone_dir, *clone_dir.parent.glob(f"{repo_id}@*")):
        shutil.rmtree(path, ignore_errors=True)


def _run_visitor_ingest(repo_id: str, ref: str | None) -> None:
    try:
        ingest.ingest(repo_id, ref=ref, light=True)
    except Exception as exc:
        log.exception("Light ingestion of %s failed", repo_id)
        if isinstance(exc, ValueError):  # too large, or no such ref: written for the visitor
            message = str(exc)
        elif "git clone failed" in str(exc):
            message = "Couldn't download it from GitHub. Check the name, and that the repository is public."
        else:
            message = "This repository could not be indexed."
        with store.session() as conn:
            store.update_repo(conn, repo_id, error=message)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/repos")
def list_repos() -> list[dict]:
    with store.session() as conn:
        return store.list_repos(conn)


@app.post("/api/repos", status_code=202)
def create_repo(req: IngestRequest) -> dict:
    try:
        parse_repo_url(req.url)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if get_settings().public:
        return _add_visitor_repo(req)
    with store.session() as conn:
        busy = conn.execute("SELECT id FROM repos WHERE status IN ('queued', 'ingesting')").fetchone()
    repo_id = ingest.register_repo(req.url, req.ref)
    _ingest_pool.submit(_run_ingest, repo_id, req.ref)
    repo = _repo_or_404(repo_id)
    if busy and busy["id"] != repo_id:
        repo["stage"] = f"Queued behind {busy['id']}"
    return repo


@app.get("/api/repos/{repo_id}")
def get_repo(repo_id: str) -> dict:
    return _repo_or_404(repo_id)


@app.get("/api/repos/{repo_id}/freshness")
def freshness(repo_id: str) -> dict:
    """Compare the indexed commit with what its branch or tag points to on GitHub now."""
    repo = _ready_or_409(repo_id)
    try:
        latest = upstream_sha(repo["owner"], repo["name"], repo["requested_ref"])
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        raise HTTPException(502, "Could not reach GitHub to check for new commits") from exc
    return {"indexed_sha": repo["commit_sha"], "latest_sha": latest, "indexed_at": repo["indexed_at"],
            "ref": repo["requested_ref"], "stale": latest is not None and latest != repo["commit_sha"]}


@app.post("/api/repos/{repo_id}/ask")
async def ask(repo_id: str, req: AskRequest, request: Request) -> dict:
    _ready_or_409(repo_id)
    model = _request_model(request)
    try:
        result = await _answer(repo_id, req, model)
    except Exception as exc:
        status, message = _failure(exc, model)
        raise HTTPException(status, message) from None
    return result.to_dict()


@app.post("/api/repos/{repo_id}/ask/stream")
async def ask_stream(repo_id: str, req: AskRequest, request: Request) -> StreamingResponse:
    _ready_or_409(repo_id)
    model = _request_model(request)
    queue: asyncio.Queue[dict] = asyncio.Queue()

    async def produce() -> None:
        try:
            await _answer(repo_id, req, model, on_event=queue.put_nowait)
        except Exception as exc:  # surface model/API failures to the client
            queue.put_nowait({"type": "error", "message": _failure(exc, model)[1]})
        finally:
            queue.put_nowait({"type": "done"})

    async def events():
        task = asyncio.create_task(produce())
        try:
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event, default=str)}\n\n"
                if event["type"] == "done":
                    break
        finally:
            task.cancel()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/repos/{repo_id}/search")
def search(repo_id: str, req: AskRequest) -> dict:
    """The passages retrieval finds for a question. No language model, so it costs nothing."""
    repo = _ready_or_409(repo_id)
    hits = (retrieval.search(repo_id, req.question, retrieval.CODE_KINDS, k=6)
            + retrieval.search_history(repo_id, req.question, k=6))
    return {"citations": [asdict(c) for c in agent.cite_hits(repo, hits)]}


@app.get("/api/repos/{repo_id}/examples")
def examples(repo_id: str) -> list[dict]:
    """Saved answers, only if they were written about the commit that is indexed here."""
    repo = _ready_or_409(repo_id)
    return [e for e in _examples().get(repo_id, []) if e["commit_sha"] == repo["commit_sha"]]


if FRONTEND_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        candidate = FRONTEND_DIR / path
        if path and candidate.is_file() and FRONTEND_DIR in candidate.resolve().parents:
            return FileResponse(candidate)
        # Always check for a new version; the files it loads have a hash in their name.
        return FileResponse(FRONTEND_DIR / "index.html", headers={"Cache-Control": "no-cache"})
