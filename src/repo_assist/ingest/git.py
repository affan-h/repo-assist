"""Git operations: one checkout per indexed commit, tracked files, commit history.

Repositories are untrusted input. Refs that look like options are rejected, symlinks are
never followed (a repo can commit one that points at /proc/self/environ), and git never
prompts for credentials.
"""

import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from repo_assist.store import Chunk

_GITHUB_URL = re.compile(r"^(?:https?://github\.com/|git@github\.com:)?([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")


def parse_repo_url(url: str) -> tuple[str, str]:
    """Accepts `owner/name`, `https://github.com/owner/name(.git)` or `git@github.com:owner/name.git`."""
    match = _GITHUB_URL.match(url.strip())
    if not match:
        raise ValueError(f"Not a GitHub repository URL or owner/name: {url!r}")
    owner, name = match.groups()
    if owner.startswith("-") or set(owner) == {"."} or set(name) == {"."}:
        raise ValueError(f"Not a valid GitHub repository: {url!r}")
    return owner, name


_ENV = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}


def _git(repo_dir: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_dir), *args], capture_output=True, text=True, errors="replace", check=False,
        env=_ENV,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


@dataclass
class Checkout:
    path: Path
    sha: str
    date: str  # ISO-8601 commit date of the checked-out commit


def checkout_dir(clone_dir: Path, sha: str) -> Path:
    """Where the working tree of one indexed commit lives, next to the clone."""
    return clone_dir.with_name(f"{clone_dir.name}@{sha[:12]}")


def _resolve(clone_dir: Path, ref: str | None) -> str:
    if ref is None:
        return _git(clone_dir, "rev-parse", "--verify", "origin/HEAD^{commit}").strip()
    if ref.startswith("-"):
        raise ValueError(f"Invalid git ref: {ref!r}")
    # Remote branches first: a clone's local branch of the same name goes stale after a fetch.
    for candidate in (f"refs/remotes/origin/{ref}", f"refs/tags/{ref}", ref):
        try:
            return _git(clone_dir, "rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}").strip()
        except RuntimeError:
            continue
    raise ValueError(f"No branch, tag or commit named {ref!r}")


class RepoTooLarge(ValueError):
    """The repository is over the limits for a light index. Safe to show to the visitor."""


@dataclass(frozen=True)
class Limits:
    """What a stranger's repository may cost a small public server."""
    clone_mb: int = 60
    files: int = 3000
    checkout_mb: int = 80
    clone_seconds: int = 120


# Less memory for git, at the cost of speed.
_LOW_MEMORY = ["-c", "pack.threads=1", "-c", "core.deltaBaseCacheLimit=16m", "-c", "core.packedGitLimit=64m",
               "-c", "core.packedGitWindowSize=16m"]


def _directory_mb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except FileNotFoundError:  # git renames temporary files while we look
                continue
    return total / 1e6


def _limited_clone(args: list[str], dest: Path, limits: Limits) -> None:
    """Clone, but stop as soon as the download passes the size or time limit."""
    process = subprocess.Popen(["git", *_LOW_MEMORY, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               env=_ENV, start_new_session=True)
    deadline = time.monotonic() + limits.clone_seconds
    try:
        while process.poll() is None:
            if _directory_mb(dest) > limits.clone_mb:
                raise RepoTooLarge(f"This repository's history is over {limits.clone_mb} MB, too large for the demo server.")
            if time.monotonic() > deadline:
                raise RepoTooLarge("Downloading this repository took too long for the demo server.")
            time.sleep(0.5)
        if process.returncode != 0:
            raise RuntimeError("git clone failed")
        if _directory_mb(dest) > limits.clone_mb:
            raise RepoTooLarge(f"This repository's history is over {limits.clone_mb} MB, too large for the demo server.")
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)  # git's helpers too, not just the parent
            process.wait()
        shutil.rmtree(dest, ignore_errors=True)
        raise


def _check_tree(clone_dir: Path, sha: str, limits: Limits) -> None:
    """Add up the files before writing them out: a tiny repository can expand to billions of files."""
    process = subprocess.Popen(["git", "-C", str(clone_dir), "ls-tree", "-r", "-l", "-z", sha],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=_ENV)
    files = size = 0
    pending = b""
    try:
        while block := process.stdout.read(65536):
            *entries, pending = (pending + block).split(b"\0")
            for entry in entries:
                blob_size = entry.split(b"\t", 1)[0].split()[-1]
                files += 1
                size += int(blob_size) if blob_size.isdigit() else 0
            if files > limits.files or size > limits.checkout_mb * 1e6:
                raise RepoTooLarge(f"This repository has more than {limits.files:,} files or {limits.checkout_mb} MB of "
                                   "them, too large for the demo server.")
    finally:
        process.kill()
        process.stdout.close()
        process.wait()


def clone(owner: str, name: str, dest: Path, ref: str | None = None, limits: Limits | None = None) -> Checkout:
    """Clone (or fetch) a GitHub repo and check out `ref` (default branch head if None).

    Every commit gets its own working tree, so indexing a new commit never changes the files
    that the current index (and any answer in progress) refers to.

    A full clone: line-level history (`git log -L`, used to trace code back to the
    commits and PRs that shaped it) needs every historical version of a file.
    """
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        args = ["clone", "--quiet", "--no-checkout", "--", f"https://github.com/{owner}/{name}.git", str(dest)]
        if limits:
            _limited_clone(args, dest, limits)
        else:
            result = subprocess.run(["git", *args], capture_output=True, text=True, check=False, env=_ENV)
            if result.returncode != 0:
                raise RuntimeError(f"git clone failed: {result.stderr.strip()}")
    else:
        _git(dest, "fetch", "--quiet", "--tags", "--force", "origin")
        _git(dest, "remote", "set-head", "origin", "--auto")

    sha = _resolve(dest, ref)
    if limits:
        _check_tree(dest, sha, limits)
    tree = checkout_dir(dest, sha)
    if not (tree / ".git").exists():
        _git(dest, "worktree", "prune")
        # core.symlinks=false writes links as small text files instead of real links.
        _git(dest, "-c", "core.symlinks=false", "worktree", "add", "--quiet", "--force", "--detach", str(tree), sha)
    date = _git(tree, "log", "-1", "--format=%cI", sha).strip()
    return Checkout(path=tree, sha=sha, date=date)


def remove_checkouts(clone_dir: Path, keep: set[str]) -> None:
    """Delete this repo's working trees except those of the commits in `keep`."""
    kept = {checkout_dir(clone_dir, sha) for sha in keep}
    for tree in clone_dir.parent.glob(f"{clone_dir.name}@*"):
        if tree not in kept:
            shutil.rmtree(tree, ignore_errors=True)
    if (clone_dir / ".git").exists():
        _git(clone_dir, "worktree", "prune")


def upstream_sha(owner: str, name: str, ref: str | None = None) -> str | None:
    """The commit a branch (default: HEAD) points to on GitHub now, or None if it isn't a branch or tag."""
    if ref and ref.startswith("-"):
        raise ValueError(f"Invalid git ref: {ref!r}")
    wanted = [f"refs/heads/{ref}", f"refs/tags/{ref}^{{}}", f"refs/tags/{ref}"] if ref else ["HEAD"]
    result = subprocess.run(["git", "ls-remote", f"https://github.com/{owner}/{name}.git", *wanted],
                            capture_output=True, text=True, check=False, env=_ENV, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(f"git ls-remote failed: {result.stderr.strip()}")
    found = {name: sha for sha, name in (line.split("\t") for line in result.stdout.splitlines())}
    return next((found[w] for w in wanted if w in found), None)


_REGULAR_FILE = ("100644", "100755")


def tracked_files(repo_dir: Path) -> list[str]:
    """Regular files in the checkout; symlinks and submodules are left out."""
    entries = _git(repo_dir, "ls-files", "--stage", "-z").split("\0")
    return [path for meta, _, path in (e.partition("\t") for e in entries) if meta.split(" ")[0] in _REGULAR_FILE]


_RECORD = "\x1e"
_FIELD = "\x1f"


def commit_chunks(repo_dir: Path, max_commits: int) -> list[Chunk]:
    """One chunk per non-merge commit reachable from HEAD: message plus files touched."""
    # --no-renames: rename detection is slow on long histories and not needed here.
    log = _git(
        repo_dir, "log", "--no-merges", "--no-renames", f"-n{max_commits}", "--name-only",
        f"--format={_RECORD}%H{_FIELD}%an{_FIELD}%aI{_FIELD}%s{_FIELD}%b{_FIELD}",
    )
    chunks = []
    for record in log.split(_RECORD)[1:]:
        sha, author, date, subject, body, files = record.split(_FIELD)
        file_list = [f for f in files.strip().splitlines() if f]
        shown_files = file_list[:25] + ([f"... and {len(file_list) - 25} more"] if len(file_list) > 25 else [])
        text = f"{subject}\n\n{body.strip()}".strip()
        text += f"\n\nAuthor: {author}\nDate: {date}\nFiles changed:\n" + "\n".join(shown_files)
        chunks.append(Chunk(
            kind="commit", ref=f"commit:{sha[:10]}", title=subject, text=text, created_at=date,
            embed_text=f"{subject}\n{body.strip()}"[:2000] or subject,
        ))
    return chunks


_LOG_FORMAT = f"{_RECORD}%H{_FIELD}%aI{_FIELD}%s{_FIELD}%b"
_ISSUE_REF = re.compile(r"(?:\(|\s|^)#(\d+)\b")


@dataclass
class Commit:
    sha: str
    date: str
    subject: str
    body: str

    @property
    def ref(self) -> str:
        return f"commit:{self.sha[:10]}"

    @property
    def message(self) -> str:
        return f"{self.subject}\n\n{self.body}".strip()

    def linked_numbers(self) -> list[int]:
        """Issue/PR numbers mentioned in the message: 'Fix retries (#991)', 'Fixes #417'."""
        return sorted({int(n) for n in _ISSUE_REF.findall(self.message)})


def _parse_log(output: str) -> list[Commit]:
    commits = []
    for record in output.split(_RECORD)[1:]:
        sha, date, subject, body = (record.split(_FIELD) + ["", "", "", ""])[:4]
        commits.append(Commit(sha.strip(), date.strip(), subject.strip(), body.strip()))
    return commits


def line_history(repo_dir: Path, path: str, start: int, end: int, limit: int = 10) -> list[Commit]:
    """Commits that changed lines start..end of `path`, newest first (git log -L)."""
    return _parse_log(_git(repo_dir, "log", f"-L{start},{end}:{path}", "-s", f"-n{limit}",
                           f"--format={_LOG_FORMAT}"))
