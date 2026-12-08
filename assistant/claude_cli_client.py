"""Assistant client that calls Claude through the `claude -p` CLI (subscription, no API key): it serves E4 (D25), where
the assistant is Fable 5.2 at medium effort. Same interface as `ClaudeClient`/`OllamaClient`: create(system, messages, tools,
max_tokens) -> ModelResponse.

The CLI does not expose the client's tool calls: they are emulated with a JSON schema. At each step the model receives the system
prompt, the list of tools (name, description, schema) and the conversation as text, and answers with an object
{"text": ..., "tool_calls": [{"name", "input"}]}; if `tool_calls` is not empty, `Agent` runs them and sends the results back.
The CLI starts without the user's settings, MCP and skills (`--setting-sources "" --strict-mcp-config --disable-slash-commands`) and without
tools of its own: a step costs about 600 tokens of context instead of over 130,000.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import uuid
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Any, Dict, List

from .client import ModelResponse

SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "tool_calls": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "input": {"type": "object"}}, "required": ["name", "input"]}},
    },
    "required": ["text", "tool_calls"],
}

PROTOCOL = (
    "You are the model behind a tool-using assistant. You cannot call tools directly: to use one, answer with a JSON object "
    '{"text": <string>, "tool_calls": [{"name": <tool name>, "input": <object matching the tool schema>}]}. '
    "When tool_calls is not empty the system runs those tools and sends you their results as the next turn; you then continue. "
    "When you are done, answer with tool_calls = [] and put your final answer for the user in text. "
    "Use only the tools listed below and only the arguments their schemas define."
)


LIMIT_RE = re.compile(r"hit your .{0,40}?limit", re.I)
RESET_RE = re.compile(r"resets?\s+(?:(?P<day>mon|tue|wed|thu|fri|sat|sun)[a-z]*\s+)?(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>am|pm)(?:\s*\((?P<tz>[^)]+)\))?", re.I)


def limit_wait_seconds(msg: str, now: datetime | None = None, margin_s: int = 180) -> float | None:
    """If `msg` is the `claude -p` error "You've hit your N-hour limit . resets 12:50am (Europe/Rome)", the seconds to wait
    (until the reset plus a margin; 1800 s if the time cannot be read or the time zone is not available); otherwise None."""
    if not msg or not LIMIT_RE.search(msg):
        return None
    m = RESET_RE.search(msg)
    if not m:
        return 1800.0
    try:
        tz = ZoneInfo(m.group("tz")) if m.group("tz") else None
        t = (now or datetime.now(tz)).astimezone(tz) if tz else (now or datetime.now())
        h = int(m.group("h")) % 12 + (12 if m.group("ap").lower() == "pm" else 0)
        reset = t.replace(hour=h, minute=int(m.group("m") or 0), second=0, microsecond=0)
        if m.group("day"):
            days = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
            reset += timedelta(days=(days.index(m.group("day").lower()[:3]) - t.weekday()) % 7)
        if reset <= t:
            reset += timedelta(days=7 if m.group("day") else 1)
        return max(60.0, (reset - t).total_seconds() + margin_s)
    except Exception:  # noqa: BLE001  unknown time zone (tzdata missing) or unexpected text
        return 1800.0


OLD_RESULT_CHARS = 800  # tool results of previous turns: only the beginning is kept (the current turn stays whole)


def _render(messages: List[Dict[str, Any]]) -> str:
    out: List[str] = []
    # start of the current turn = last user message that is not a block of tool results
    cur = 0
    for i, m in enumerate(messages):
        c = m["content"]
        if m["role"] == "user" and (isinstance(c, str) or any(b.get("type") == "text" for b in c)):
            cur = i
    for idx, m in enumerate(messages):
        who = "USER" if m["role"] == "user" else "ASSISTANT"
        c = m["content"]
        if isinstance(c, str):
            out.append(f"[{who}]\n{c}")
            continue
        for b in c:
            t = b.get("type")
            if t == "text":
                out.append(f"[{who}]\n{b['text']}")
            elif t == "tool_use":
                out.append(f"[ASSISTANT tool call {b['id']}]\n{json.dumps({'name': b['name'], 'input': b['input']}, ensure_ascii=False)}")
            elif t == "tool_result":
                body = b.get("content")
                if not isinstance(body, str):
                    body = json.dumps(body, ensure_ascii=False)
                if idx < cur and len(body) > OLD_RESULT_CHARS:
                    body = body[:OLD_RESULT_CHARS] + f"... [older tool result shortened: {len(body)} characters in total]"
                out.append(f"[TOOL RESULT for {b.get('tool_use_id')}]\n{body}")
    return "\n\n".join(out)


class ClaudeCLIClient:
    def __init__(self, model: str = "claude-fable-5-2", effort: str = "medium", timeout: float = 300.0):
        self.model, self.effort, self.timeout = model, effort, timeout
        self.limits = {"max_seconds": 300.0, "max_total_tokens": 160_000}  # each step takes a few seconds (the 120 s limit is not enough); token cap raised like Ollama's (120,000), because every step re-reads the history
        self.cwd = tempfile.gettempdir()  # no project the project notes
        self.calls = 0
        self.total_cost_usd = 0.0  # at list price, informative (the subscription does not bill per call)

    def create(self, system: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], max_tokens: int) -> ModelResponse:
        tool_text = "\n".join(f"- {t['name']}: {t.get('description', '')}\n  input_schema: {json.dumps(t.get('input_schema', {}), ensure_ascii=False)}"
                              for t in tools)
        sys_prompt = f"{system}\n\n{PROTOCOL}\n\nTOOLS:\n{tool_text}"
        cmd = ["claude", "-p", "--model", self.model, "--effort", self.effort, "--tools", "", "--no-session-persistence",
               "--output-format", "json", "--system-prompt", sys_prompt, "--setting-sources", "", "--strict-mcp-config",
               "--disable-slash-commands", "--json-schema", json.dumps(SCHEMA)]
        r = subprocess.run(cmd, input=_render(messages), capture_output=True, text=True, encoding="utf-8", timeout=self.timeout,
                           cwd=self.cwd, env={**os.environ})
        self.calls += 1
        try:
            d = json.loads(r.stdout)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"claude -p: response is not JSON (code {r.returncode}): {(r.stdout or r.stderr)[:300]}") from e
        if d.get("is_error"):
            raise RuntimeError(f"claude -p: {d.get('result') or d.get('subtype')}"[:400])
        self.total_cost_usd += float(d.get("total_cost_usd") or 0.0)
        so = d.get("structured_output")
        if so is None:
            try:
                so = json.loads(d.get("result") or "")
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"claude -p: no structured output: {str(d.get('result'))[:300]}") from e
        blocks: List[Dict[str, Any]] = []
        if so.get("text"):
            blocks.append({"type": "text", "text": so["text"]})
        calls = so.get("tool_calls") or []
        for c in calls:
            blocks.append({"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:16], "name": c["name"], "input": dict(c.get("input") or {})})
        u = d.get("usage") or {}
        tin = (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
        return ModelResponse(blocks, "tool_use" if calls else "end_turn", tin, u.get("output_tokens") or 0)
