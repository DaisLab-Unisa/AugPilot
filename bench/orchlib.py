# Small library for the experiment scripts (ASCII only, no dependencies).
# Usage:
#   from orchlib import done_ids, save_result, progress
#   done = done_ids("results.jsonl")           # ids already computed (resume after an interruption)
#   for i in items:
#       if i["id"] in done: continue
#       save_result("results.jsonl", {"id": i["id"], ...})   # save at once, line by line
#       progress(len(done) + n, total)
import json
import os
import time

JOB_DIR = os.environ.get("ORCH_JOB_DIR", ".")


def progress(done, total, note=""):
    # On Windows the runner may read the file at the same moment: retry and, if it still fails, skip
    # (progress is informational only and must never kill the experiment).
    p = os.path.join(JOB_DIR, "progress.json")
    for _ in range(10):
        try:
            with open(p + ".tmp", "w") as f:
                json.dump({"done": done, "total": total, "note": note}, f)
            os.replace(p + ".tmp", p)
            return
        except OSError:
            time.sleep(0.2)


def done_ids(path, key="id"):
    ids = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    ids.add(json.loads(line)[key])
                except Exception:
                    pass  # line truncated by a shutdown: it is redone
    return ids


def save_result(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())
