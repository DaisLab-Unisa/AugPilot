# Chat mode: the assistant without an API key (D11)

Until there is an API key (and credit), the assistant is Claude Code (the session or an agent it creates),
which uses the SAME tools and the SAME rules as the web assistant.

- Rules: `assistant/prompts.py` (`SYSTEM_PROMPT`), in particular the anti-invention rules: every number comes from a
  tool or from the user, with the source; "I don't know" when the figure is missing; never present as executable what is
  `wired` or `described`.
- Tools: `python -m assistant.cli tools` (list), `python -m assistant.cli call <tool> '<json>'` (read-only),
  `python -m assistant.cli run <modality> --algorithms ... --datasets ... --epochs N --device cuda --yes`
  (execution; `--yes` only after the user's confirmation in chat if more than 1 algorithm, 1 dataset or 5 epochs are used).
- Flow: goal → dataset (`list_datasets`, `analyze_dataset`) → advice (`recommend_algorithms`) → plan and confirmation
  → `run` → `compare_results` / `explain_metrics` → honesty about limits (small samples, few epochs).
- With the key: the web assistant (`/assistant`) does the same with the model via API; the tools do not change.
