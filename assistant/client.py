"""Model client: Claude via the `anthropic` SDK or a simulated client for the tests.

Common interface: create(system, messages, tools, max_tokens) -> ModelResponse.
No silent fallback: if the key is missing or the SDK is not there, `get_status()` says 'offline' and why.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from . import config


@dataclass
class ModelResponse:
    content: List[Dict[str, Any]]          # blocks {"type":"text",...} | {"type":"tool_use","id","name","input"}
    stop_reason: str = "end_turn"
    input_tokens: int = 0
    output_tokens: int = 0


class ClaudeClient:
    def __init__(self, api_key: str, model: str):
        import anthropic  # local import: if the SDK is missing it shows in get_status
        self._anthropic = anthropic
        self._c = anthropic.Anthropic(api_key=api_key, timeout=90.0, max_retries=2)
        self.model = model

    def create(self, system: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], max_tokens: int) -> ModelResponse:
        r = self._c.messages.create(
            model=self.model, max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages, tools=tools)
        blocks = []
        for b in r.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
        return ModelResponse(blocks, r.stop_reason or "end_turn", getattr(r.usage, "input_tokens", 0) or 0,
                             getattr(r.usage, "output_tokens", 0) or 0)


class MockClient:
    """Simulated client ONLY for the tests: returns preconfigured answers (lists of blocks or callables)."""

    def __init__(self, script: Sequence[Union[ModelResponse, List[Dict[str, Any]], Callable]], model: str = "mock"):
        self.script = list(script)
        self.calls: List[Dict[str, Any]] = []
        self.model = model

    def create(self, system, messages, tools, max_tokens) -> ModelResponse:
        import copy
        self.calls.append({"system": system, "messages": copy.deepcopy(messages), "tools": tools})
        if not self.script:
            raise RuntimeError("MockClient: script exhausted")
        nxt = self.script.pop(0)
        if callable(nxt):
            nxt = nxt(messages)
        if isinstance(nxt, ModelResponse):
            return nxt
        has_tool = any(b.get("type") == "tool_use" for b in nxt)
        return ModelResponse(nxt, "tool_use" if has_tool else "end_turn", 100, 50)


def _backend_pref() -> str:
    """ASSISTANT_BACKEND = ollama-cloud | ollama | claude | claude-cli | auto.
    claude-cli: `claude -p` CLI with the subscription (E4, D25), model in ASSISTANT_MODEL (default claude-fable-5-2), effort in ASSISTANT_EFFORT (default medium).
    auto: Ollama cloud (keys in ChaviOllama.json), then local Ollama, then Claude, then offline."""
    import os
    v = os.environ.get("ASSISTANT_BACKEND", "auto").strip().lower()
    return v if v in ("ollama-cloud", "ollama", "claude", "claude-cli", "auto") else "auto"


def _cloud_status() -> Dict[str, Any]:
    from .ollama_client import get_cloud_status
    o = get_cloud_status()
    return {"backend": "ollama-cloud", "model": o["model"], "key_source": f"ChaviOllama.json ({o.get('n_keys', 0)} keys)",
            "mode": "online" if o["ok"] else "offline", "reason": o["reason"]}


def _claude_status() -> Dict[str, Any]:
    key, src = config.get_api_key()
    st = {"backend": "claude", "model": config.get_model(), "key_source": src}
    if not key:
        return {**st, "mode": "offline", "reason": f"Claude key not found ({src}): no model available"}
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return {**st, "mode": "offline", "reason": "'anthropic' SDK not installed"}
    return {**st, "mode": "online", "reason": ""}


def _ollama_status() -> Dict[str, Any]:
    from .ollama_client import get_ollama_status
    o = get_ollama_status()
    return {"backend": "ollama", "model": o["model"], "key_source": "none (local model)",
            "mode": "online" if o["ok"] else "offline", "reason": o["reason"]}


def _claude_cli_status() -> Dict[str, Any]:
    import os
    import shutil
    st = {"backend": "claude-cli", "model": os.environ.get("ASSISTANT_MODEL", "claude-fable-5-2"),
          "key_source": "none (Claude Code subscription, claude -p)", "effort": os.environ.get("ASSISTANT_EFFORT", "medium")}
    if not shutil.which("claude"):
        return {**st, "mode": "offline", "reason": "`claude` CLI not found on PATH"}
    return {**st, "mode": "online", "reason": ""}


def assistant_enabled() -> bool:
    """Binary switch of the assistant. ASSISTANT_ENABLED=0 (also false/off/no/none) or ASSISTANT_BACKEND=none turn it off:
    no chat in the pages, no call to a model; the rest of the tool (recommender, catalog, tests, runs) works the same."""
    import os
    if os.environ.get("ASSISTANT_BACKEND", "").strip().lower() == "none":
        return False
    return os.environ.get("ASSISTANT_ENABLED", "1").strip().lower() not in ("0", "false", "off", "no", "none")


def get_status() -> Dict[str, Any]:
    """Status for the UI: never the key, only its origin. `mode`: online (reachable) | offline (on but unreachable or without a model) |
    disabled (switched off with ASSISTANT_ENABLED=0). `enabled` is the value of the switch."""
    if not assistant_enabled():
        return {"backend": "none", "model": "", "key_source": "none", "mode": "disabled", "enabled": False,
                "reason": "the assistant is switched off (ASSISTANT_ENABLED=0)"}
    return {**_get_status(), "enabled": True}


def _get_status() -> Dict[str, Any]:
    pref = _backend_pref()
    if pref == "claude":
        return _claude_status()
    if pref == "claude-cli":
        return _claude_cli_status()
    if pref == "ollama-cloud":
        return _cloud_status()
    if pref == "ollama":
        return _ollama_status()
    cl, o, c = _cloud_status(), _ollama_status(), _claude_status()   # auto
    for st in (cl, o, c):
        if st["mode"] == "online":
            return st
    return {**c, "reason": f"Ollama cloud: {cl['reason']}; local Ollama: {o['reason']}; Claude: {c['reason']}"}


def make_client():
    st = get_status()
    if st["mode"] != "online":
        return None
    if st["backend"] in ("ollama", "ollama-cloud"):
        from .ollama_client import OllamaClient
        return OllamaClient(st["model"], cloud=(st["backend"] == "ollama-cloud"))
    if st["backend"] == "claude-cli":
        from .claude_cli_client import ClaudeCLIClient
        return ClaudeCLIClient(st["model"], st.get("effort", "medium"))
    key, _ = config.get_api_key()
    return ClaudeClient(key, config.get_model())
