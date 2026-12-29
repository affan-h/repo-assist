"""Runtime settings, read from environment variables (and a local .env file)."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    agent_model: str
    judge_model: str
    audit_model: str
    embedding_model: str
    github_token: str | None
    max_threads: int
    max_commits: int
    model_cache_dir: Path
    qdrant_url: str | None
    api_token: str | None
    public: bool = False

    @property
    def db_path(self) -> Path:
        return self.data_dir / "repo_assist.db"

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"


# Who does what. The judge and its auditor differ from the model that answers, so none grades itself.
ANSWER_MODEL, JUDGE_MODEL, AUDIT_MODEL = "claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-5-5"


def _claude(name: str) -> str:
    """The Claude API if there is a key, else the signed-in Claude Code CLI on this machine."""
    return f"anthropic:{name}" if os.environ.get("ANTHROPIC_API_KEY") else f"claude-cli:{name}"


@lru_cache
def get_settings() -> Settings:
    data_dir = Path(os.environ.get("REPO_ASSIST_DATA_DIR", "data")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        data_dir=data_dir,
        agent_model=os.environ.get("REPO_ASSIST_AGENT_MODEL", _claude(ANSWER_MODEL)),
        judge_model=os.environ.get("REPO_ASSIST_JUDGE_MODEL", _claude(JUDGE_MODEL)),
        audit_model=os.environ.get("REPO_ASSIST_AUDIT_MODEL", _claude(AUDIT_MODEL)),
        embedding_model=os.environ.get("REPO_ASSIST_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        github_token=os.environ.get("GITHUB_TOKEN") or None,
        # Upper bounds on history ingestion. Threads: applied to releases, issues, PRs and discussions separately.
        max_threads=int(os.environ.get("REPO_ASSIST_MAX_THREADS", "8000")),
        max_commits=int(os.environ.get("REPO_ASSIST_MAX_COMMITS", "5000")),
        model_cache_dir=Path(os.environ.get("REPO_ASSIST_MODEL_DIR", data_dir / "models")),
        # Vector search backend: Qdrant at this URL (e.g. http://localhost:6333), else exact in-process search.
        qdrant_url=os.environ.get("REPO_ASSIST_QDRANT_URL") or None,
        api_token=os.environ.get("REPO_ASSIST_API_TOKEN") or None,
        # A server open to strangers: visitors bring their own model key, and nobody can add repositories.
        public=os.environ.get("REPO_ASSIST_PUBLIC", "").lower() in ("1", "true", "yes"),
    )
