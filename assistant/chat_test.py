"""Terminal test of the agentic loop with the chosen backend: python -m assistant.chat_test "question" [model]."""
import json
import os
import sys
import time

from . import client as cl
from .agent import Agent, Session


def main():
    q = sys.argv[1] if len(sys.argv) > 1 else "How many executable algorithms are there for graphs?"
    if len(sys.argv) > 2:
        os.environ["ASSISTANT_OLLAMA_MODEL"] = sys.argv[2]
    st = cl.get_status()
    print("status:",json.dumps(st, ensure_ascii=False))
    c = cl.make_client()
    if c is None:
        print("offline: nothing to test"); return 2
    from .tools import ToolContext
    s = Session()
    t0 = time.time()
    for ev in Agent(c).run_turn(s, q):
        k = ev["type"]
        if k == "tool_call":
            print(f"  [tool]{ev['name']} {json.dumps(ev['input'], ensure_ascii=False)[:160]}")
        elif k == "tool_result":
            print(f"  [result] {'ok' if ev['ok'] else 'ERROR'} {json.dumps(ev['result'], ensure_ascii=False)[:140]}")
        elif k == "text":
            print("\nANSWER:\n" + ev["text"])
        elif k in ("warning", "limit", "error", "pending"):
            print(f"  [{k}] {ev.get('text') or ev}")
        elif k == "done":
            print(f"\n(steps {ev['steps']}, tokens {ev['tokens']}, {time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
