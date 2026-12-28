"""Repositories are untrusted: what a hostile one can try, and why it doesn't work."""

import subprocess

import pytest

from repo_assist import ingest, retrieval, store
from repo_assist.config import get_settings
from repo_assist.grounding import Answer, uncited_blocks
from repo_assist.ingest import git
from repo_assist.tools import format_code_hit, hit_evidence
from tests.conftest import HashEmbedder


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def upstream(tmp_path, data_dir, monkeypatch):
    """A local stand-in for GitHub: git resolves https://github.com/acme/widget.git to this folder."""
    root = tmp_path / "github" / "acme" / "widget.git"
    (root / ".github").mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    secret = tmp_path / "secret.env"
    secret.write_text("API_KEY=do-not-leak\n")
    (root / "app.py").write_text("def first():\n    return 1\n")
    (root / ".github" / "ci.yml").write_text("on: push\n")
    (root / "notes.py").symlink_to(secret)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "first")
    monkeypatch.setitem(git._ENV, "GIT_CONFIG_COUNT", "1")
    monkeypatch.setitem(git._ENV, "GIT_CONFIG_KEY_0", f"url.file://{tmp_path}/github/.insteadOf")
    monkeypatch.setitem(git._ENV, "GIT_CONFIG_VALUE_0", "https://github.com/")
    return root


def _ingest(ref=None):
    repo_id = ingest.register_repo("acme/widget", ref)
    ingest.ingest(repo_id, ref=ref, embedder=HashEmbedder())
    return repo_id


def test_symlinks_are_not_followed(upstream):
    repo_id = _ingest()
    assert retrieval.tracked_files(repo_id) == [".github/ci.yml", "app.py"]
    with pytest.raises(KeyError):
        retrieval.read_lines(repo_id, "notes.py", 1, 5)
    assert retrieval.grep(repo_id, "do-not-leak") == ([], 0)
    with store.session() as conn:
        assert not conn.execute("SELECT 1 FROM chunks WHERE text LIKE '%do-not-leak%'").fetchone()


def test_symlink_in_an_old_checkout_is_refused(tmp_path):
    (tmp_path / "secret").write_text("x")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "link.py").symlink_to(tmp_path / "secret")
    with pytest.raises(KeyError):
        retrieval._read_bytes(root, "link.py")
    with pytest.raises(KeyError):
        retrieval._read_bytes(root, "../secret")


def test_dotfiles_are_readable(upstream):
    assert retrieval.read_lines(_ingest(), "./.github/ci.yml", 1, 5)[0] == ["on: push"]


def test_failed_reingest_keeps_the_old_files_and_commit(upstream):
    repo_id = _ingest()
    before = _git(upstream, "rev-parse", "HEAD")
    (upstream / "app.py").write_text("# a new first line\ndef first():\n    return 1\n")
    _git(upstream, "commit", "-qam", "second")

    class Failing(HashEmbedder):
        name = "failing"

        def embed_documents(self, texts):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        ingest.ingest(repo_id, embedder=Failing())
    with store.session() as conn:
        assert store.get_repo(conn, repo_id)["commit_sha"] == before
    assert retrieval.read_lines(repo_id, "app.py", 1, 1)[0] == ["def first():"]  # still matches the index

    ingest.ingest(repo_id, embedder=HashEmbedder())
    assert retrieval.read_lines(repo_id, "app.py", 1, 1)[0] == ["# a new first line"]
    trees = list(get_settings().repos_dir.glob("widget@*"))
    assert len(trees) == 2  # the current commit, and the previous one for answers still in progress


def test_branches_tags_and_bad_refs(upstream):
    first = _git(upstream, "rev-parse", "HEAD")
    _git(upstream, "tag", "v1")
    _git(upstream, "checkout", "-qb", "dev")
    (upstream / "app.py").write_text("def second():\n    return 2\n")
    _git(upstream, "commit", "-qam", "dev work")
    dev = _git(upstream, "rev-parse", "HEAD")
    _git(upstream, "checkout", "-q", "main")
    dest = get_settings().repos_dir / "widget"
    assert git.clone("acme", "widget", dest).sha == first
    assert git.clone("acme", "widget", dest, "dev").sha == dev
    assert git.clone("acme", "widget", dest, "v1").sha == first
    assert git.clone("acme", "widget", dest, dev[:10]).sha == dev
    assert git.upstream_sha("acme", "widget", "dev") == dev and git.upstream_sha("acme", "widget") == first
    for bad in ("--upload-pack=touch /tmp/x", "no-such-branch"):
        with pytest.raises(ValueError):
            git.clone("acme", "widget", dest, bad)


@pytest.mark.parametrize("url", ["a/..", "../a", "a/.", "-x/y", "https://evil.com/a/b", "file:///etc"])
def test_hostile_repo_names_are_rejected(url):
    with pytest.raises(ValueError):
        git.parse_repo_url(url)


def test_lines_the_model_was_not_shown_are_not_evidence():
    text = "\n".join(f"line {i}" for i in range(1, 61))
    hit = retrieval.Hit(1, "a.py:1-60", "code", "a.py", 1, 60, "f", None, text, None)
    shown = hit_evidence(hit)
    assert shown.ref == "a.py:1-30" and "line 31" not in shown.text
    assert "[a.py:1-30]" in format_code_hit(hit) and "read_file('a.py', 31, 60)" in format_code_hit(hit)


def test_every_paragraph_and_bullet_needs_a_marker():
    answer = Answer(citations=["a.py:1-3"], abstained=False, answer=(
        "The client retries failed requests with backoff [1].\n\n"
        "It handles these cases in order of priority:\n"
        "- A connection error is retried up to three times [1]\n"
        "- A timeout is never retried because that is unsafe\n\n"
        "```python\nretry(max_attempts=3, backoff=2.0, jitter=True)\n```"))
    assert uncited_blocks(answer) == ["- A timeout is never retried because that is unsafe"]
