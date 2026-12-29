"""The Claude Code CLI as a pydantic-ai model: tool loop, session resume, failures."""

import asyncio
import json

import pytest

from repo_assist import agent, claude_cli, embeddings
from repo_assist.api import describe_failure
from repo_assist.config import Settings, get_settings
from tests.conftest import HashEmbedder


def _reply(session="s1", **structured):
    return {"structured_output": structured, "session_id": session,
            "usage": {"input_tokens": 5, "cache_read_input_tokens": 90, "cache_creation_input_tokens": 5, "output_tokens": 7}}


def test_agent_loop_runs_our_tools_and_resumes_the_session(ingested_repo, monkeypatch):
    monkeypatch.setattr(embeddings, "_embedder", HashEmbedder())
    calls = []

    async def fake_run(command, prompt):
        calls.append((command, prompt))
        if len(calls) == 1:
            return _reply(tool_calls=[{"name": "read_file", "arguments": {"path": "pkg/client.py"}}])
        return _reply(final={"answer": "The default timeout is 5 seconds [1].", "abstained": False,
                             "citations": ["pkg/client.py:4-4"], "rationale_quotes": []})

    monkeypatch.setattr(claude_cli, "_run", fake_run)
    result = asyncio.run(agent.answer(ingested_repo, "What is the default timeout?", model="claude-cli:some-model"))
    assert result.error is None and [c.ref for c in result.citations] == ["pkg/client.py:4-4"]
    assert result.usage["input_tokens"] == 200 and result.usage["requests"] == 2
    first, second = calls
    assert "--resume" not in first[0] and "What is the default timeout?" in first[1]
    assert second[0][second[0].index("--resume") + 1] == "s1"
    assert "DEFAULT_TIMEOUT" in second[1] and "What is the default timeout?" not in second[1]  # only what is new
    for command, _ in calls:  # indexed text must never reach a CLI that has tools or settings
        assert command[command.index("--tools") + 1] == "" and command[command.index("--setting-sources") + 1] == ""
        assert "--strict-mcp-config" in command


def test_api_keys_are_never_passed_to_the_cli(monkeypatch, tmp_path):
    script = tmp_path / "claude"
    script.write_text("#!/bin/sh\ncat > /dev/null\nprintf '{\"result\": \"key=%s\"}' \"$ANTHROPIC_API_KEY\"\n")
    script.chmod(0o755)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    assert asyncio.run(claude_cli._run([str(script)], "hi"))["result"] == "key="


def test_failures_say_what_to_do():
    with pytest.raises(claude_cli.ClaudeCliLimit):
        claude_cli.parse_reply(json.dumps({"is_error": True, "result": "You've hit your session limit"}))
    with pytest.raises(claude_cli.ClaudeCliError):
        claude_cli.parse_reply("", "Not logged in")
    assert describe_failure(claude_cli.ClaudeCliLimit("x"))[0] == 503
    assert "signed in" in describe_failure(claude_cli.ClaudeCliError("x"))[1]


def test_an_api_key_switches_the_defaults_from_the_cli_to_the_api(monkeypatch, tmp_path):
    monkeypatch.setenv("REPO_ASSIST_DATA_DIR", str(tmp_path))
    for name in ("AGENT", "JUDGE", "AUDIT"):
        monkeypatch.delenv(f"REPO_ASSIST_{name}_MODEL", raising=False)

    def settings(key) -> Settings:
        monkeypatch.setenv("ANTHROPIC_API_KEY", key)
        get_settings.cache_clear()
        return get_settings()

    try:
        assert settings("").agent_model.startswith("claude-cli:")
        s = settings("k")
        assert s.agent_model.startswith("anthropic:") and len({s.agent_model, s.judge_model, s.audit_model}) == 3
    finally:
        get_settings.cache_clear()
