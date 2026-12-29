"""Pack the indexed repositories into the archive the public demo is built from.

    python evals/build_demo_bundle.py out.tar.gz [--repos httpx clikt argparse roda]

Contains only public data: a database with those repositories (no embedding cache) and a fresh clone of
each at its indexed commit. Building the index on the host instead would need a GitHub token and take
many minutes on a small CPU.
"""

import argparse
import hashlib
import sqlite3
import subprocess
import tarfile
import tempfile
from pathlib import Path

from repo_assist.config import get_settings

DEFAULT = ["httpx", "clikt", "argparse", "roda"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def slim_database(target: Path, repos: list[str]) -> dict[str, tuple[str, str]]:
    source = sqlite3.connect(f"file:{get_settings().db_path}?mode=ro", uri=True)
    db = sqlite3.connect(target)
    source.backup(db)
    marks = ",".join("?" * len(repos))
    db.execute("PRAGMA foreign_keys=ON")
    db.execute(f"DELETE FROM repos WHERE id NOT IN ({marks})", repos)
    for table in ("chunks", "symbols", "calls"):
        db.execute(f"DELETE FROM {table} WHERE repo_id NOT IN ({marks})", repos)
    db.execute("DELETE FROM embedding_cache")
    db.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
    db.commit()
    db.execute("VACUUM")
    db.execute("PRAGMA journal_mode=DELETE")
    rows = {r[0]: (r[1], r[2]) for r in db.execute("SELECT id, url, commit_sha FROM repos")}
    db.close()
    assert set(rows) == set(repos), f"not indexed: {set(repos) - set(rows)}"
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--repos", nargs="+", default=DEFAULT)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "demo"
        (root / "repos").mkdir(parents=True)
        for repo_id, (url, sha) in slim_database(root / "repo_assist.db", args.repos).items():
            clone = root / "repos" / repo_id
            git("clone", "--quiet", "--no-local", "--no-checkout", str(get_settings().repos_dir / repo_id), str(clone))
            git("-C", str(clone), "checkout", "--quiet", "--detach", sha)
            git("-C", str(clone), "remote", "set-url", "origin", url)  # not this machine's path
            (clone / ".git" / "logs").exists() and subprocess.run(["rm", "-r", str(clone / ".git" / "logs")], check=True)

        def anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
            info.uid = info.gid = 1000
            info.uname = info.gname = ""
            return info

        with tarfile.open(args.out, "w:gz") as tar:
            tar.add(root, arcname="demo", filter=anonymous)
    print(f"{args.out} {args.out.stat().st_size / 1e6:.0f} MB sha256 {hashlib.sha256(args.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
