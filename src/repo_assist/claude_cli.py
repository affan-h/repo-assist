"""Run Claude through a local, signed-in Claude Code CLI instead of the API.

    REPO_ASSIST_AGENT_MODEL=claude-cli:claude-sonnet-5-6

For your own use on your own machine: it uses your Claude login, so no API key is needed. To serve
other people, use the API ('anthropic:<model>' with ANTHROPIC_API_KEY).

The CLI is used as a plain model. Its own tools, settings, MCP servers and project files are all
off, so text in an indexed repository can't make it do anything. Our tools are described in the
prompt; each reply is JSON holding either tool calls or the final answer, and pydantic-ai runs the
tools and validates everything as it does for any other model.

A conversation resumes one CLI session and sends only what is new, so earlier steps are served
from the prompt cache.
"""

import asyncio
import json
import os
import re
import tempfile
from pathlib import Path

from pydantic_ai.messages import (ModelMessage, ModelRequest, ModelResponse, RetryPromptPart, TextPart, ToolCallPart,
                                  ToolReturnPart, UserPromptPart)
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

PREFIX = "claude-cli:"
TIMEOUT_S = 240
_PROTOCOL = """

# How to reply
Every reply is one JSON object (sent through StructuredOutput). The repository tools listed below are real and
available: you call them by listing them in `tool_calls`, several at once if they don't depend on each other. They run
after your reply, and the results come in the next message. Start by calling tools. Once you have the evidence, leave
out `tool_calls` and put your answer in `final`.

# Tools
"""


class ClaudeCliError(RuntimeError):
    """The CLI failed, e.g. it isn't installed or signed in, or the plan's usage limit was reached."""


class ClaudeCliLimit(ClaudeCliError):
    """The plan's usage limit is reached; retrying before it resets won't help."""


def _failure(text: str) -> ClaudeCliError:
    text = text.strip()[:300]
    return ClaudeCliLimit(text) if re.search(r"\blimit\b", text, re.IGNORECASE) else ClaudeCliError(text)


class ClaudeCliModel(Model):
    def __init__(self, name: str):
        super().__init__()
        self._name = name
        self._session: str | None = None
        self._sent = 0  # messages the session already holds
        self._system: str | None = None

    @property
    def model_name(self) -> str:
        return PREFIX + self._name

    @property
    def system(self) -> str:
        return "claude-cli"

    async def request(self, messages: list[ModelMessage], model_settings: ModelSettings | None,
                      model_request_parameters: ModelRequestParameters) -> ModelResponse:
        tools, output = model_request_parameters.function_tools, model_request_parameters.output_tools
        instructions = next((m.instructions for m in reversed(messages) if isinstance(m, ModelRequest) and m.instructions),
                            "Follow the user's instructions exactly.")
        resuming = self._session is not None and self._sent < len(messages) and self._system is not None \
            and instructions.startswith(self._system)
        if resuming:
            new = [m for m in messages[self._sent:] if isinstance(m, ModelRequest)]
            prompt = "\n\n".join(filter(None, [_render(new), instructions[len(self._system):].strip()]))
        else:
            self._session, self._system = None, instructions
            prompt = _render(messages)
        system = self._system
        if tools:
            system += _PROTOCOL + "\n\n".join(
                f"## {t.name}\n{t.description}\nArguments: {json.dumps(t.parameters_json_schema)}" for t in tools)

        command = ["claude", "-p", "--model", self._name, "--system-prompt", system, "--tools", "",
                   "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", "--output-format", "json"]
        if effort := os.environ.get("REPO_ASSIST_CLAUDE_EFFORT"):
            command += ["--effort", effort]
        schema = _reply_schema(tools, output)
        if schema:
            command += ["--json-schema", json.dumps(schema)]
        command += ["--resume", self._session] if resuming else []
        command += [] if tools else ["--no-session-persistence"]  # only the tool loop has a next step
        reply = await _run(command, prompt)
        if tools:
            self._session, self._sent = reply.get("session_id"), len(messages) + 1  # +1: the reply itself
        return ModelResponse(parts=_parts(reply, tools, output), model_name=self.model_name, usage=_usage(reply))


def _reply_schema(tools, output) -> dict | None:
    if not output:
        return None
    final = json.loads(json.dumps(output[0].parameters_json_schema))
    if not tools:
        return final
    defs = final.pop("$defs", {})
    calls = {"type": "array", "items": {
        "type": "object", "required": ["name", "arguments"],
        "properties": {"name": {"enum": [t.name for t in tools]}, "arguments": {"type": "object"}}}}
    return {"type": "object", "properties": {"tool_calls": calls, "final": final}, **({"$defs": defs} if defs else {})}


def _parts(reply: dict, tools, output) -> list:
    if not output:
        return [TextPart(reply["result"])]
    data = reply["structured_output"]
    if not tools:
        return [ToolCallPart(output[0].name, data)]
    if calls := data.get("tool_calls"):
        return [ToolCallPart(c["name"], c["arguments"]) for c in calls]
    if data.get("final"):
        return [ToolCallPart(output[0].name, data["final"])]
    return [TextPart("")]  # neither: pydantic-ai asks again


def _render(messages: list[ModelMessage]) -> str:
    """The conversation as text. Tool output is wrapped so it can't pass for an instruction."""
    out = []
    for message in messages:
        for part in message.parts:
            if isinstance(part, UserPromptPart):
                out.append(part.content if isinstance(part.content, str) else json.dumps(part.content, default=str))
            elif isinstance(part, ToolReturnPart):
                out.append(f'<tool_result tool="{part.tool_name}">\n{part.model_response_str()}\n</tool_result>')
            elif isinstance(part, RetryPromptPart):
                out.append(part.model_response())
            elif isinstance(part, ToolCallPart):
                out.append(f"[You called {part.tool_name} with {part.args_as_json_str()}]")
            elif isinstance(part, TextPart) and part.content:
                out.append(f"[You wrote] {part.content}")
    return "\n\n".join(out)


def _usage(reply: dict) -> RequestUsage:
    usage = reply.get("usage") or {}
    read, written = usage.get("cache_read_input_tokens", 0), usage.get("cache_creation_input_tokens", 0)
    return RequestUsage(input_tokens=usage.get("input_tokens", 0) + read + written, cache_read_tokens=read,
                        cache_write_tokens=written, output_tokens=usage.get("output_tokens", 0))


async def _run(command: list[str], prompt: str) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}  # login only
    workdir = Path(tempfile.gettempdir()) / "repo-assist-claude"  # an empty folder: nothing for the CLI to pick up
    workdir.mkdir(exist_ok=True)
    try:
        process = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=workdir, env=env)
    except FileNotFoundError:
        raise ClaudeCliError("the `claude` command isn't installed") from None
    try:
        out, err = await asyncio.wait_for(process.communicate(prompt.encode()), TIMEOUT_S)
    except (TimeoutError, asyncio.CancelledError) as exc:
        process.kill()
        await process.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise ClaudeCliError(f"no reply within {TIMEOUT_S}s") from None
    return parse_reply(out.decode(), err.decode(), "--json-schema" in command)


def parse_reply(out: str, err: str = "", structured: bool = False) -> dict:
    try:
        reply = json.loads(out)
    except json.JSONDecodeError:
        raise _failure(err or out or "empty reply") from None
    if log := os.environ.get("REPO_ASSIST_CLAUDE_USAGE_LOG"):  # what the calls would cost at API prices
        with open(log, "a") as f:
            f.write(json.dumps({"cost": reply.get("total_cost_usd"), "usage": reply.get("usage"),
                                "models": list(reply.get("modelUsage") or {})}) + "\n")
    if reply.get("is_error") or (structured and reply.get("structured_output") is None):
        raise _failure(str(reply.get("result") or reply.get("subtype")))
    return reply


def resolve(model: "str | Model") -> "str | Model":
    """A pydantic-ai model for `model`, which may be 'claude-cli:<name>'."""
    return ClaudeCliModel(model.removeprefix(PREFIX)) if isinstance(model, str) and model.startswith(PREFIX) else model
