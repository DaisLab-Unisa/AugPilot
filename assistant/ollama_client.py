"""Client for a local model served by Ollama (http://127.0.0.1:11434), same interface as ClaudeClient.

Used in the test phase (D12) in place of Claude via API. It converts messages and tools from the Anthropic format
(text / tool_use / tool_result blocks, input_schema) to the Ollama one (/api/chat with tools).
No key, no data leaves the PC. No silent fallback: if the server or the model is missing,
get_ollama_status() says so and the client is not created.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional

from .client import ModelResponse

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"


def ollama_url() -> str:
    return os.environ.get("OLLAMA_HOST_URL", "").strip() or DEFAULT_URL


def ollama_model() -> str:
    return os.environ.get("ASSISTANT_OLLAMA_MODEL", "").strip() or DEFAULT_MODEL


def _get(path: str, timeout: float = 3.0) -> Dict[str, Any]:
    with urllib.request.urlopen(ollama_url() + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def get_ollama_status() -> Dict[str, Any]:
    """{'ok': bool, 'model': str, 'reason': str}. Checks that the server answers and that the model is downloaded."""
    model = ollama_model()
    try:
        tags = _get("/api/tags")
    except (urllib.error.URLError, OSError, ValueError) as e:
        return {"ok": False, "model": model, "reason": f"Ollama server unreachable ({type(e).__name__})"}
    models = tags.get("models", [])
    names = {m.get("name", "") for m in models} | {m.get("model", "") for m in models}
    if model not in names and f"{model}:latest" not in names:
        return {"ok": False, "model": model, "reason": f"model '{model}' not downloaded (ollama pull {model})"}
    return {"ok": True, "model": model, "reason": ""}


def to_ollama_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                             "parameters": t["input_schema"]}} for t in tools]


def to_ollama_messages(system: str, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = [{"role": "system", "content": system}]
    names: Dict[str, str] = {}
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
            continue
        if m["role"] == "assistant":
            text = "".join(b.get("text", "") for b in c if b.get("type") == "text")
            calls = []
            for b in c:
                if b.get("type") == "tool_use":
                    names[b["id"]] = b["name"]
                    calls.append({"function": {"name": b["name"], "arguments": b.get("input", {})}})
            msg: Dict[str, Any] = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:  # user: text and/or tool results
            for b in c:
                if b.get("type") == "tool_result":
                    out.append({"role": "tool", "tool_name": names.get(b["tool_use_id"], ""),
                                "content": str(b.get("content", ""))})
                elif b.get("type") == "text":
                    out.append({"role": "user", "content": b.get("text", "")})
    return out


_LEAK_RE = re.compile(r"[【\[]?\s*(?:assistant\s+)?to=(?:functions\.)?([A-Za-z_][\w]*)\s*(?:<\|constrain\|>\s*\w+)?\s*<\|message\|>\s*", re.S)
_CUT_RE = re.compile(r"[【\[]\s*assistant.*$", re.S)
_HARMONY_TAIL_RE = re.compile(r"<\|(?:channel|start|end|call|return|constrain|message)\|>.*", re.S)


def extract_leaked_calls(text: str, known: Optional[set] = None):
    """gpt-oss sometimes writes the tool call in the text (harmony format: `to=functions.X<|message|>{json}`)
    instead of using the tool_calls field: the turn ended without running anything. Here we recognize it, remove it from the
    text and return it as a real call. Returns (clean_text, [(name, arguments)])."""
    calls = []
    out = text
    dec = json.JSONDecoder()
    while True:
        m = _LEAK_RE.search(out)
        if not m:
            break
        name = m.group(1)
        args, end = {}, m.end()
        try:
            obj, n = dec.raw_decode(out[m.end():])
            if isinstance(obj, dict):
                args, end = obj, m.end() + n
        except ValueError:
            pass
        if known is None or name in known:
            calls.append((name, args))
        out = (out[:m.start()] + out[end:]).strip()
    out = _HARMONY_TAIL_RE.sub("", out).strip()
    return out, calls


CLOUD_URL = "https://ollama.com"
CLOUD_DEFAULT_MODEL = "gpt-oss:120b"   # verified on 2026-11-09: it calls the tools; kimi-k2.6 requires paid credits
KEYS_FILE = os.environ.get("OLLAMA_KEYS_FILE", os.path.join(os.path.expanduser("~"), "Desktop", "prog", "ChaviOllama.json"))
_DEAD_KEYS: set = set()   # indices of keys that answered 401/402/403/429 in this session


def cloud_model() -> str:
    return os.environ.get("ASSISTANT_OLLAMA_CLOUD_MODEL", "").strip() or CLOUD_DEFAULT_MODEL


def _load_cloud_keys() -> List[Dict[str, Any]]:
    """Keys in order of use: the free ones first, the PRO one last. It neither prints them nor returns them to the UI."""
    try:
        with open(KEYS_FILE, encoding="utf-8") as f:
            keys = json.load(f).get("CLOUD_API_KEYS", [])
    except (OSError, ValueError, AttributeError):
        return []
    items = [{"i": i, "key": k.get("key", ""), "type": k.get("type", "")} for i, k in enumerate(keys) if k.get("key")]
    return sorted(items, key=lambda x: x["type"] == "PRO")


def get_cloud_status() -> Dict[str, Any]:
    """It uses no quota: it only says whether the key file is there and how many keys have not been discarded in this session.
    The real validity (quota, 401/429) is found out at the first request and unusable keys are skipped."""
    keys = _load_cloud_keys()
    live = [k for k in keys if k["i"] not in _DEAD_KEYS]
    if not keys:
        return {"ok": False, "model": cloud_model(), "reason": "Ollama cloud key file missing or empty", "n_keys": 0}
    if not live:
        return {"ok": False, "model": cloud_model(), "reason": "all cloud keys are unusable in this session", "n_keys": 0}
    return {"ok": True, "model": cloud_model(), "reason": "", "n_keys": len(live)}


class OllamaClient:
    # A local model is slower than the API: wider limits for the agentic loop.
    limits = {"max_seconds": 600.0, "max_steps": 12, "max_total_tokens": 120_000}

    def __init__(self, model: Optional[str] = None, url: Optional[str] = None, num_ctx: int = 12288,
                 think: Optional[bool] = None, timeout: float = 600.0, cloud: bool = False):
        self.cloud = cloud
        self.model = model or (cloud_model() if cloud else ollama_model())
        self.url = url or (CLOUD_URL if cloud else ollama_url())
        self.num_ctx = int(os.environ.get("ASSISTANT_OLLAMA_NUM_CTX", num_ctx))
        env_think = os.environ.get("ASSISTANT_OLLAMA_THINK", "").strip().lower()
        # `think` is sent only if explicitly requested: some models (gpt-oss) do not accept think=false
        self.think = think if think is not None else (True if env_think in ("1", "true", "si", "yes") else None)
        self.timeout = timeout

    @property
    def context_tokens(self) -> Optional[int]:
        """Context window in tokens: beyond this Ollama silently cuts the prompt (and the model answers with nothing)."""
        return None if self.cloud else self.num_ctx

    def _post(self, body: Dict[str, Any]) -> Dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if not self.cloud:
            return self._send(body, headers)
        last = ""
        for k in _load_cloud_keys():
            if k["i"] in _DEAD_KEYS:
                continue
            try:
                return self._send(body, {**headers, "Authorization": f"Bearer {k['key']}"})
            except urllib.error.HTTPError as e:
                text = e.read().decode("utf-8", "replace")[:200]
                if e.code in (401, 402, 403, 429):   # invalid key / no quota: move to the next one
                    _DEAD_KEYS.add(k["i"])
                    last = f"HTTP {e.code}"
                    continue
                raise RuntimeError(f"Ollama cloud HTTP {e.code}: {text}") from None
        raise RuntimeError(f"no usable Ollama cloud key (last outcome: {last or 'no key'})")

    retries = 2            # retries on HTTP 500 (tool call the server cannot interpret)

    def _send(self, body: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        data = json.dumps(body).encode("utf-8")
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.url + "/api/chat", data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                if e.code in (500, 502, 503) and attempt < self.retries:
                    e.read()
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if self.cloud:
                    raise
                raise RuntimeError(f"Ollama HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from None

    def create(self, system: str, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]],
               max_tokens: int) -> ModelResponse:
        body = {"model": self.model, "stream": False,
                "messages": to_ollama_messages(system, messages), "tools": to_ollama_tools(tools),
                "options": {"num_predict": max(256, int(max_tokens)), "temperature": 0.3}}
        if self.think is not None:
            body["think"] = self.think
        if not self.cloud:
            body["options"]["num_ctx"] = self.num_ctx
            body["keep_alive"] = "30m"
        try:
            resp = self._post(body)
        except RuntimeError as e:
            if "error parsing tool call" not in str(e):
                raise
            # the model wrote a call with malformed JSON: retry with more variety, then without tools
            # (the results already obtained are in the messages: the model answers in words instead of not answering)
            resp = None
            for temp, with_tools in ((0.8, True), (0.8, False)):
                b2 = {**body, "options": {**body["options"], "temperature": temp}}
                if not with_tools:
                    b2.pop("tools", None)
                try:
                    resp = self._post(b2)
                    break
                except RuntimeError as e2:
                    if "error parsing tool call" not in str(e2):
                        raise
            if resp is None:
                raise
        msg = resp.get("message", {})
        blocks: List[Dict[str, Any]] = []
        text = (msg.get("content") or "").strip()
        leaked: List[Any] = []
        cut = False
        if text:
            text, leaked = extract_leaked_calls(text, {t["name"] for t in tools})
            m = _CUT_RE.search(text)
            if m:                    # start of a call without the rest: the piece is removed and the model is asked to continue
                text, cut = text[:m.start()].rstrip(), not leaked and not msg.get("tool_calls")
        if text:
            blocks.append({"type": "text", "text": text})
        if leaked and not msg.get("tool_calls"):
            for name, args in leaked:
                blocks.append({"type": "tool_use", "id": "ol_" + uuid.uuid4().hex[:10], "name": name, "input": dict(args)})
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            blocks.append({"type": "tool_use", "id": "ol_" + uuid.uuid4().hex[:10], "name": fn.get("name", ""),
                           "input": dict(args)})
        has_tool = any(b["type"] == "tool_use" for b in blocks)
        return ModelResponse(blocks, "tool_use" if has_tool else ("cut_call" if cut else "end_turn"),
                             int(resp.get("prompt_eval_count", 0) or 0), int(resp.get("eval_count", 0) or 0))
