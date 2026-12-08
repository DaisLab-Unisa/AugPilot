"""E4: reading of the plan-limit error of `claude -p` (the harness waits for the reset instead of failing)."""
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistant.claude_cli_client import _render, limit_wait_seconds  # noqa: E402

MSG = "You've hit your 5-hour limit · resets 12:50am (Europe/Rome)"


def test_limit_wait_until_reset_plus_margin():
    assert limit_wait_seconds(MSG, datetime(2026, 11, 26, 0, 10, tzinfo=ZoneInfo("Europe/Rome"))) == 40 * 60 + 180
    assert limit_wait_seconds(MSG, datetime(2026, 11, 25, 23, 0, tzinfo=ZoneInfo("Europe/Rome"))) == 110 * 60 + 180


def test_other_errors_are_not_limits():
    assert limit_wait_seconds("claude -p: response is not JSON") is None
    assert limit_wait_seconds("") is None


def test_old_tool_results_are_shortened_current_turn_is_whole():
    big = lambda i, c: {"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": c * 5000}]}
    use = lambda i: {"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": "a", "input": {}}]}
    r = _render([{"role": "user", "content": "q1"}, use("t1"), big("t1", "x"), {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                 {"role": "user", "content": "q2"}, use("t2"), big("t2", "y")])
    assert r.count("x") == 800 and r.count("y") == 5000
