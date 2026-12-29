"""HTTP API and static web app.

    GET  /api/repos                     list repositories
    POST /api/repos                     ingest {url, ref?} in the background (202)
    GET  /api/repos/{id}                status and stats
    GET  /api/repos/{id}/freshness      is the index behind the branch or tag it was built from?
    POST /api/repos/{id}/ask            answer {question} as JSON
    POST /api/repos/{id}/ask/stream     same, as server-sent events (tool calls live, then the answer)

Set REPO_ASSIST_API_TOKEN to require `Authorization: Bearer <token>` on every /api route
except /api/health. Do that before exposing the server beyond your own machine: anyone who
can reach it can spend your model quota.
"""

import asyncio
import json
import logging
import os
import secrets
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pydantic_ai.exceptions import AgentRunError, ModelHTTPError, UserError

from repo_assist import agent, ingest, store
from repo_assist.claude_cli import ClaudeCliError, ClaudeCliLimit
from repo_assist.config import get_settings
from repo_assist.ingest.git import parse_repo_url, upstream_sha
from repo_assist.retry import is_daily_quota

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


def describe_failure(exc: Exception) -> tuple[int, str]:
    """HTTP status and a message a user can act on for a failed answer."""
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


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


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
async def ask(repo_id: str, req: AskRequest) -> dict:
    _ready_or_409(repo_id)
    try:
        result = await agent.answer(repo_id, req.question)
    except Exception as exc:
        log.exception("Answering failed")
        status, message = describe_failure(exc)
        raise HTTPException(status, message) from exc
    return result.to_dict()


@app.post("/api/repos/{repo_id}/ask/stream")
async def ask_stream(repo_id: str, req: AskRequest) -> StreamingResponse:
    _ready_or_409(repo_id)
    queue: asyncio.Queue[dict] = asyncio.Queue()

    async def produce() -> None:
        try:
            await agent.answer(repo_id, req.question, on_event=queue.put_nowait)
        except Exception as exc:  # surface model/API failures to the client
            log.exception("Answering failed")
            queue.put_nowait({"type": "error", "message": describe_failure(exc)[1]})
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


if FRONTEND_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        candidate = FRONTEND_DIR / path
        if path and candidate.is_file() and FRONTEND_DIR in candidate.resolve().parents:
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIR / "index.html")
