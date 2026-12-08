# Agentic data augmentation assistant

Package `assistant/` + blueprint `web_ui/assistant_bp.py` + page `web_ui/templates/assistant.html`.
Claude (`anthropic` SDK) guides the user with a `tool_use`/`tool_result` loop; the advice comes from the deterministic
recommender and from the measured CSVs, never from the model's memory.

## API key
Reading order: the `ANTHROPIC_API_KEY` variable, then the file named by `CLAUDE_KEY_FILE` (default `~/Desktop/prog/ChiaveClaude.json`)
(`{"api_key": "..."}`). No other keys are searched. The key is never printed or returned (the status shows only
the origin: env/file). Model: `ASSISTANT_MODEL` variable, default `claude-sonnet-5-5`.
Without a key (or without the SDK) the assistant is in **offline mode**: it says so in the UI and in `/api/assistant/status`, and does not
simulate answers; the "Direct tools" panel (recommender, datasets, comparison) and direct tool calls remain available.

## Start
- Isolated test (port 5057): `python tests/test_assistant_server.py` (add `--mock` for a simulated client, without API),
  then http://127.0.0.1:5057/assistant.
- In the main app: `app.register_blueprint(web_ui.assistant_bp.bp)` (it reuses the `task_manager` of `web_ui/app.py` if present).
- Tests: `python -m pytest tests/test_assistant.py -q` (no API calls).

## Tools
`list_algorithms`, `describe_algorithm`, `list_datasets`, `analyze_dataset`, `recommend_algorithms`, `run_augmentation`,
`get_task_status`, `evaluate`, `compare_results`, `explain_metrics`, `explain_recommendation`, `register_dataset`, `register_algorithm`,
`prepare_algorithm_env`, `evaluate_user_algorithm`.
- `run_augmentation` is asynchronous (task_manager, returns `task_id`). With more than 1 algorithm, more than 1 dataset or more than 5
  epochs it does NOT start: it returns `needs_confirmation` and the UI shows "Confirm and launch". Only `/api/assistant/confirm`
  (a human action) executes; the model cannot confirm by itself. It rejects `described` algorithms and names outside the catalog.
- `explain_metrics` re-reads the values from the CSVs and, if `claimed_values` are passed, reports the discrepancies.
- After-the-fact check: numbers in the final answer that do not appear in the tool results or in the user's messages
  raise a warning in the UI (a heuristic check, not a proof).
- File reading: only dataset names or paths under `datasets*/`, `augmented*/`, `runtime_results*/`, `evaluation_metrics/`.
- Loop limits: 10 steps, 120 s, 80,000 tokens (`assistant/config.py: LIMITS`). API errors: explicit `error` events.

## Recommender (`recommender.py`)
Rules R1-R7 in the docstring and in the `rules` field of every answer. In short: it ranks only what has measurements; tabular uses
the mean rank over fidelity (JS, KS, WD, pMSE, MMD) and diversity (Precision, Recall, Coverage); ts/graph use success rate and
median time; `described` algorithms are never ranked; hard filters for fairness/privacy/constraints/time budget.

## Security of user algorithms

Algorithms added by the user (a folder or a .zip with `augment.py`) run the user's own code: every step asks for confirmation.

- **Intake.** Reading the archive executes nothing. Archives over 200 MB uncompressed, with more than 2,000
  files, symbolic links, absolute paths or paths with `..`, or `.pth` files are rejected. The card stores the SHA-256 of the archive and lists the
  calls to look at (`os.system`, `subprocess`, `socket`, `requests`, `eval`, `exec`): a warning, not a guarantee.
- **Environment.** If the algorithm has a `requirements.txt`, `prepare_algorithm_env` creates `kb_user/envs/<key>` and installs only
  binary wheels (`pip install --only-binary=:all:`, no `setup.py` executed).
- **Execution.** With Docker, in a container without network (`--network none`, memory and CPU limits, read-only file system,
  algorithm and data mounted read-only). Without Docker the execution is **not isolated**: it is a normal process on the
  computer. It receives only the environment variables Python needs (no API key), works in a temporary folder
  and stops beyond 4 GB of memory, the CPU time limit, 900 s of wall-clock time or 512 MB of output. Run only code
  you trust.

## Known limits
- Measured tabular data: few datasets (iris0, abalone9-18, cleveland-0_vs_4, migraine_0), times measured on another machine,
  no GPU data (all 0): the GPU need of tabular algorithms is "unknown". ts/graph: no results CSV until something is run.
- The fairness/privacy/constraint tags are derived from descriptions and titles (heuristic); `imbalance_ratio`/`n_cols` do not drive rules.
- The `*_min` tabular datasets contain only the minority class: the imbalance cannot be derived from the file.
- ts/graph: evaluation requires `modalities/<mod>/metrics.py`; for ts/graph `evaluate` handles one algorithm at a time.
- Sessions are kept in memory (max 50, lost on restart). Only one task at a time (`TaskManager` limit).
- Never tried with the real API (no key was available during development).
