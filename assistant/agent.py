"""Agentic loop (tool_use / tool_result) with limits on steps, time and tokens, and a check of the cited numbers."""
from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from . import config
from .prompts import SYSTEM_PROMPT
from .tools import TOOL_SCHEMAS, ToolContext, dispatch

NUM_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)")


@dataclass
class Session:
    id: str = field(default_factory=lambda: secrets.token_hex(8))
    messages: List[Dict[str, Any]] = field(default_factory=list)
    ctx: ToolContext = field(default_factory=ToolContext)
    notes: List[str] = field(default_factory=list)       # system events to prepend to the next user message
    numbers: List[float] = field(default_factory=list)   # numbers present in the tool results and in the user messages
    created: float = field(default_factory=time.time)
    lang: str = "en"                                      # interface language announced to the model (see web_ui/assistant_bp.py)


def _extract_numbers(text: str) -> List[float]:
    out = []
    for m in NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", ".")))
        except ValueError:
            pass
    return out


def _is_difference(v: float, d: int, known: List[float]) -> bool:
    ks = known[-300:]
    tol = 10 ** -d
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            if abs(abs(a - b) - v) < tol:
                return True
    return False


def ungrounded_numbers(text: str, known: List[float]) -> List[str]:
    """Numbers in the text that do not appear (up to rounding) in the session data."""
    bad = []
    for m in NUM_RE.findall(text):
        s = m.replace(",", ".")
        v = float(s)
        d = len(s.split(".")[1]) if "." in s else 0
        if d == 0 and (v < 10 or 1900 <= v <= 2100):
            continue
        if any(round(k, d) == v or abs(k - v) < 10 ** -d for k in known):
            continue
        if _is_difference(v, d, known):   # "by how much": the difference of two tool numbers is allowed
            continue
        bad.append(m)
    return sorted(set(bad))


def _clip(obj: Any, limit: int) -> str:
    s = json.dumps(obj, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + f'... [TRUNCATED: {len(s)} characters in total]'


def _msg_chars(m: Dict[str, Any]) -> int:
    c = m.get("content")
    return len(c) if isinstance(c, str) else len(json.dumps(c, ensure_ascii=False, default=str))


def _shrink_results(m: Dict[str, Any], keep: int) -> None:
    """Shorten in place the tool results of a message (the beginning and the cut marker remain)."""
    if isinstance(m.get("content"), list):
        for b in m["content"]:
            if isinstance(b, dict) and b.get("type") == "tool_result" and isinstance(b.get("content"), str) and len(b["content"]) > keep:
                b["content"] = b["content"][:keep] + f"... [earlier result shortened: {len(b['content'])} characters]"


def fit_context(messages: List[Dict[str, Any]], budget_chars: int, current_from: int) -> int:
    """Keep the history within `budget_chars` (the current turn, from `current_from`, stays whole as long as possible):
    first shorten the tool results of past turns, then drop the oldest turns, finally shorten those of the current turn
    except the last message. Return how many characters it removed. Without this Ollama cuts the beginning of the prompt
    (instructions included) and the model answers with nothing."""
    total = sum(_msg_chars(m) for m in messages)
    if total <= budget_chars:
        return 0
    before = total
    for m in messages[:current_from]:
        _shrink_results(m, 300)
    total = sum(_msg_chars(m) for m in messages)
    while total > budget_chars:
        starts = [i for i, m in enumerate(messages[:current_from]) if m.get("role") == "user" and isinstance(m.get("content"), str)]
        if not starts:
            break
        end = starts[1] if len(starts) > 1 else current_from
        if end <= 0:
            break
        total -= sum(_msg_chars(m) for m in messages[:end])
        del messages[:end]
        current_from -= end
    if total > budget_chars:
        for m in messages[current_from:-1]:
            _shrink_results(m, 1500)
        total = sum(_msg_chars(m) for m in messages)
    return before - total


FINAL_NOTE = ("[system] Write your final answer to the user now, in plain text, without calling any tool. "
              "Use only the tool results above; give the numbers with their source, say clearly what could not be "
              "obtained or is not measured, and do not invent anything. If a task is still running, say so.")


REVISE_NOTE = ("[system] Your draft answer contains numbers that appear in no tool result and in no user message: {bad}. "
               "Rewrite the whole answer: keep every claim supported by the tool results, replace or delete those numbers "
               "(say 'not measured' where the data is missing) and do not add new ones. Output only the final answer.")


EMPTY_NOTE = ("[system] Your previous reply was empty. Answer the user now with a short, direct answer based on the tool results; "
              "if you need data, call a tool.")
CUT_NOTE = "[system] Your previous message was cut off before it was complete. Continue from where you stopped and finish the answer."
ASK_NOTE = ("[system] Do not ask the user for something you can decide yourself. Choose sensible defaults (state them in one line), "
            "use the tools now and give a tool-based answer. Ask at most one question, and only AFTER answering.")
SUBSTANTIVE = {"recommend_algorithms", "explain_recommendation", "compare_results", "explain_metrics", "evaluate",
               "run_augmentation", "get_task_status"}


def only_question(text: str) -> bool:
    """Answer that ends with a question and contains no numbers: the assistant asks instead of acting."""
    lines = [x for x in text.strip().splitlines() if x.strip()]
    tail = " ".join(lines[-3:])
    asks = "?" in tail or re.search(r"let me know|please (tell|specify|confirm)|fammi sapere|dimmi", tail, re.I)
    return bool(lines) and bool(asks) and not re.search(r"\d[.,]\d", text) and "|" not in text


class Agent:
    def __init__(self, client, limits: Optional[Dict[str, Any]] = None, system: str = SYSTEM_PROMPT):
        self.client = client
        self.limits = {**config.LIMITS, **getattr(client, "limits", {}), **(limits or {})}
        self.system = system

    def _fit(self, session: "Session", turn_msg: Dict[str, Any]) -> int:
        """Fit the history to the model's context window (only for clients that declare it: local Ollama).
        `turn_msg` is the message the current turn started with: it is left as it is."""
        ctx = getattr(self.client, "context_tokens", None)
        if not ctx:
            return 0
        fixed = (len(self.system) + len(json.dumps(TOOL_SCHEMAS))) // 3 + self.limits["max_output_tokens"] + 1500
        budget = max(4000, ctx - fixed) * 3          # about 3 characters per token (JSON and numbers weigh more than text)
        cur = next((i for i, m in enumerate(session.messages) if m is turn_msg), 0)
        return fit_context(session.messages, budget, cur)

    def _revise(self, session: "Session", text: str):
        """A single rewrite if the final answer cites numbers with no source. Return (text, tokens spent, revised)."""
        bad = ungrounded_numbers(text, session.numbers)
        if not bad:
            return text, 0, False
        msgs = session.messages + [{"role": "user", "content": REVISE_NOTE.format(bad=", ".join(bad[:12]))}]
        try:
            r = self.client.create(self.system, msgs, [], self.limits["max_output_tokens"])
        except Exception:  # noqa: BLE001  the revision is an improvement: if it fails the draft stays (with the warning)
            return text, 0, False
        new = "".join(b["text"] for b in r.content if b["type"] == "text").strip()
        spent = r.input_tokens + r.output_tokens
        return (new, spent, True) if new else (text, spent, False)

    def run_turn(self, session: Session, user_text: str) -> Iterator[Dict[str, Any]]:
        """Event generator: text | tool_call | tool_result | pending | warning | limit | error | done."""
        L = self.limits
        start_len = len(session.messages)
        notes, session.notes = session.notes, []
        text = "\n".join([f"[system] {n}" for n in notes] + [user_text]) if notes else user_text
        turn_msg = {"role": "user", "content": text}
        session.messages.append(turn_msg)
        session.numbers += _extract_numbers(text)
        t0, tokens, steps = time.time(), 0, 0
        last_text = ""
        used_tools = False
        stopped_by_limit = False
        final_forced = False
        revised = False
        cut_done = ask_done = had_pending = empty_done = False
        used_set: set = set()
        try:
            while True:
                if steps >= L["max_steps"]:
                    yield {"type": "limit", "text": f"limit of {L['max_steps']} steps reached"}
                    stopped_by_limit = True
                    break
                if time.time() - t0 > L["max_seconds"]:
                    yield {"type": "limit", "text": f"time limit ({L['max_seconds']}s) reached"}
                    stopped_by_limit = True
                    break
                if tokens > L["max_total_tokens"]:
                    yield {"type": "limit", "text": f"token limit ({L['max_total_tokens']}) reached"}
                    stopped_by_limit = True
                    break
                steps += 1
                self._fit(session, turn_msg)
                r = self.client.create(self.system, session.messages, TOOL_SCHEMAS, L["max_output_tokens"])
                tokens += r.input_tokens + r.output_tokens
                session.messages.append({"role": "assistant", "content": r.content})
                uses = [b for b in r.content if b["type"] == "tool_use"]
                texts = [b["text"] for b in r.content if b["type"] == "text" and b["text"].strip()]
                if uses:
                    for t in texts:
                        last_text = t
                        yield {"type": "text", "text": t}
                else:
                    if not texts and not used_tools and not empty_done:
                        empty_done = True          # empty model reply: it is removed from the history and retried once
                        session.messages.pop()
                        session.messages.append({"role": "user", "content": EMPTY_NOTE})
                        continue
                    if r.stop_reason == "cut_call" and not cut_done:
                        cut_done = True            # call truncated midway: resumed once
                        session.messages.append({"role": "user", "content": CUT_NOTE})
                        continue
                    if (texts and not ask_done and not had_pending and not (used_set & SUBSTANTIVE)
                            and only_question("\n".join(texts))):
                        ask_done = True            # asks instead of acting: a single nudge to answer
                        session.messages.append({"role": "user", "content": ASK_NOTE})
                        continue
                    if texts:     # final answer: the numbers are checked first, then it is shown
                        raw = "\n".join(texts)
                        new, spent, did = self._revise(session, raw)
                        tokens += spent
                        if did:
                            session.messages[-1] = {"role": "assistant", "content": [{"type": "text", "text": new}]}
                            revised = True
                        last_text = new
                        yield {"type": "text", "text": new}
                    break
                used_tools = True
                results = []
                for u in uses:
                    used_set.add(u["name"])
                    yield {"type": "tool_call", "id": u["id"], "name": u["name"], "input": u["input"]}
                    res = dispatch(session.ctx, u["name"], u["input"])
                    s = _clip(res, L["max_tool_result_chars"])
                    session.numbers += _extract_numbers(s)
                    yield {"type": "tool_result", "id": u["id"], "name": u["name"], "ok": not (isinstance(res, dict) and res.get("error")),
                           "result": res if len(s) < 6000 else {"truncated": s[:6000]}}
                    if isinstance(res, dict) and res.get("status") == "needs_confirmation":
                        had_pending = True
                        yield {"type": "pending", "pending_id": res["pending_id"], "reason": res["reason"],
                               "plan": res["plan"]}
                    results.append({"type": "tool_result", "tool_use_id": u["id"], "content": s,
                                    **({"is_error": True} if "error" in res else {})})
                session.messages.append({"role": "user", "content": results})
            if used_tools and (stopped_by_limit or not last_text):
                # never a turn without an answer: last round without tools, with the results already collected
                last = session.messages[-1]
                if last["role"] == "user" and isinstance(last["content"], list):
                    last["content"].append({"type": "text", "text": FINAL_NOTE})
                else:
                    session.messages.append({"role": "user", "content": FINAL_NOTE})
                try:
                    self._fit(session, turn_msg)
                    r = self.client.create(self.system, session.messages, [], L["max_output_tokens"])
                    tokens += r.input_tokens + r.output_tokens
                    final_forced = True
                    session.messages.append({"role": "assistant", "content": [b for b in r.content if b["type"] == "text"]})
                    ft = "\n".join(b["text"] for b in r.content if b["type"] == "text" and b["text"].strip())
                    if ft:
                        new, spent, did = self._revise(session, ft)
                        tokens += spent
                        if did:
                            session.messages[-1] = {"role": "assistant", "content": [{"type": "text", "text": new}]}
                            revised = True
                        last_text = new
                        yield {"type": "text", "text": new}
                except Exception as e:  # noqa: BLE001  the final answer is a recovery: an error here does not erase the turn
                    yield {"type": "warning", "text": f"final answer not produced ({type(e).__name__}: {str(e)[:120]})"}
                    if session.messages and session.messages[-1]["role"] == "user":
                        session.messages.append({"role": "assistant", "content": [{"type": "text", "text": "(no answer)"}]})
            if last_text:
                bad = ungrounded_numbers(last_text, session.numbers)
                if bad:
                    yield {"type": "warning", "text": "Numbers in the answer with no match in the tool results "
                           f"or in the user's messages (please verify): {', '.join(bad)}"}
            yield {"type": "done", "steps": steps, "tokens": tokens, "final_forced": final_forced, "revised": revised}
        except Exception as e:  # noqa: BLE001  no silent fallback: explicit error, history restored
            del session.messages[start_len:]
            session.notes = notes + session.notes
            yield {"type": "error", "text": f"{type(e).__name__}: {str(e)[:400]}"}
