"""
Dataset Augmentation with Advanced CoT Strategies + Ollama Cloud
================================================================
Implemented strategies:
  - Explicit Schema Constraints
  - Distribution Guidance
  - Hierarchical CoT (Multi-level)          [3]
  - CoT with Verification (Self-Consistency) [4]
  - CoT with ReAct Pattern                 [5]
  - CoT Ensemble (Multi-Perspective)       [6]
  - CoT with Decision Tree                 [7]
  - CoT with Confidence Computation        [8]

- Sequential execution (no threads)
- Auto-restart on hang via SIGALRM
- Checkpoint for automatic resume
- Only the minority class is augmented
"""

import os
import re
import sys
import json
import time
import signal
import logging
import hashlib
from io import StringIO
from enum import Enum
from typing import Optional
from datetime import datetime

import pandas as pd
import numpy as np
from tqdm import tqdm
from ollama import Client

# ─────────────────────────────────────────────
#  GLOBAL CONFIGURATION & API KEY POOL
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
#  GLOBAL CONFIGURATION & API KEY POOL
# ─────────────────────────────────────────────
# The keys are not in the code: they are read from an external JSON file
# (path in OLLAMA_KEYS_FILE, otherwise the default below). Format: {"CLOUD_API_KEYS": [{"key","name","type"}, ...]}
OLLAMA_KEYS_FILE = os.environ.get("OLLAMA_KEYS_FILE", os.path.join(os.path.expanduser("~"), "Desktop", "prog", "ChaviOllama.json"))


def _load_api_keys(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {"API_KEYS": data["CLOUD_API_KEYS"]}


API_KEYS = _load_api_keys(OLLAMA_KEYS_FILE)

MODELS = [
    "nemotron-3-nano:30b-cloud",
    "nemotron-3-super:cloud",
    "nemotron-3-ultra:cloud",
]
PRIMARY_MODEL  = MODELS[0]

LABEL_COLUMN   = "class"
N_FEW_SHOT     = 5
N_GEN_AT_TIME  = 10

# Paths relative to the project root (not to the launch directory)
_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR    = os.path.join(_ROOT, "datasets") + os.sep           # input dataset folder
OUTPUT_DIR     = os.path.join(_ROOT, "LLM_raw") + os.sep               # raw LLM answers per strategy
AUGMENTED_DIR  = os.path.join(_ROOT, "augmented_datasets") + os.sep    # final augmented datasets
CHECKPOINT_DIR = os.path.join(_ROOT, "checkpoints_llm") + os.sep
LOG_FILE       = os.path.join(_ROOT, "augmentation.log")

# Retry
MAX_RETRIES    = 3
RETRY_DELAY    = 5      # seconds between retries
# Timeout of a single LLM call (SIGALRM, Linux/macOS)
REQUEST_TIMEOUT = 120

# ─────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────
os.makedirs(os.path.dirname(LOG_FILE) if os.path.dirname(LOG_FILE) else ".", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  STRATEGY
# ─────────────────────────────────────────────
class AugStrategy(str, Enum):
    SCHEMA_CONSTRAINTS   = "schema_constraints"
    DISTRIBUTION_GUIDE   = "distribution_guidance"
    COT_HIERARCHICAL     = "cot_hierarchical"
    COT_SELF_CONSISTENCY = "cot_self_consistency"
    COT_REACT            = "cot_react"
    COT_ENSEMBLE         = "cot_ensemble"
    COT_DECISION_TREE    = "cot_decision_tree"
    COT_CONFIDENCE       = "cot_confidence"

# ─────────────────────────────────────────────
#  KEY MANAGER WITH AUTOMATIC ROTATION
# ─────────────────────────────────────────────
class KeyManager:
    """
    Manages a pool of API keys for Ollama Cloud.
    Supports a dictionary with key 'API_KEYS' or a list of items (dicts or strings).
    When a key runs out of quota (429, monthly limit, unauthorized, etc.),
    it automatically switches to the next key.
    """
    def __init__(self, api_keys, host: str = "https://ollama.com"):
        if isinstance(api_keys, dict) and "API_KEYS" in api_keys:
            raw_list = api_keys["API_KEYS"]
        elif isinstance(api_keys, list):
            raw_list = api_keys
        else:
            raw_list = []

        self.api_keys = []
        for item in raw_list:
            if isinstance(item, dict):
                k = item.get("key", "").strip()
                if k:
                    self.api_keys.append({
                        "key": k,
                        "name": item.get("name", "unknown"),
                        "type": item.get("type", "free"),
                    })
            elif isinstance(item, str) and item.strip():
                self.api_keys.append({
                    "key": item.strip(),
                    "name": "unnamed",
                    "type": "free",
                })

        self.current_idx = 0
        self.host = host
        self.client: Optional[Client] = None
        self._init_client()

    def _init_client(self):
        if self.current_idx < len(self.api_keys):
            item = self.api_keys[self.current_idx]
            self.client = Client(
                host=self.host,
                headers={"Authorization": f"Bearer {item['key']}"},
            )
        else:
            self.client = None

    @property
    def current_item(self) -> Optional[dict]:
        if self.current_idx < len(self.api_keys):
            return self.api_keys[self.current_idx]
        return None

    @property
    def current_key(self) -> Optional[str]:
        item = self.current_item
        return item["key"] if item else None

    @property
    def current_name(self) -> str:
        item = self.current_item
        return item["name"] if item else "None"

    @property
    def current_type(self) -> str:
        item = self.current_item
        return item["type"] if item else "None"

    def rotate_key(self, reason: str = "") -> bool:
        """
        Switches to the next key in the pool.
        Returns True if a new key is available, False if all of them are exhausted.
        """
        old_idx = self.current_idx
        old_item = self.current_item
        old_desc = f"'{old_item['name']}' ({old_item['type']}, {old_item['key'][:8]}...)" if old_item else "None"

        self.current_idx += 1
        if self.current_idx < len(self.api_keys):
            new_item = self.api_keys[self.current_idx]
            new_desc = f"'{new_item['name']}' ({new_item['type']}, {new_item['key'][:8]}...)"
            log.warning(
                f"[KEY_MANAGER] Key #{old_idx} {old_desc} exhausted/invalid: {reason}. "
                f"Automatic switch to key #{self.current_idx} {new_desc}."
            )
            self._init_client()
            return True
        else:
            log.critical(
                f"[KEY_MANAGER] All {len(self.api_keys)} API keys in the pool are exhausted! "
                f"Last error: {reason}"
            )
            self.client = None
            return False

    def is_quota_or_auth_error(self, exc: Exception) -> bool:
        """Determines whether the exception indicates exhausted quota, rate limit or invalid authorisation."""
        status_code = getattr(exc, "status_code", None)
        if status_code in (401, 402, 403, 429):
            return True
        msg = str(exc).lower()
        quota_keywords = [
            "limit", "quota", "usage", "credit", "unauthorized",
            "forbidden", "exceeded", "payment", "status code: 429",
            "status code: 401", "status code: 403"
        ]
        return any(k in msg for k in quota_keywords)


key_manager = KeyManager(API_KEYS)


def check_model_availability(model: str) -> bool:
    """
    Runs a pre-check to see whether the model is available on Ollama Cloud.
    Handles the automatic rotation of the API keys when the quota is exhausted.
    """
    log.info(f"  [PRE-CHECK] Checking availability of model '{model}'...")
    while key_manager.client is not None:
        try:
            resp = key_manager.client.chat(
                model=model,
                messages=[{"role": "user", "content": "ping"}],
                options={"temperature": 0.1},
            )
            if resp and resp.message and resp.message.content:
                log.info(f"  [PRE-CHECK] Model '{model}' AVAILABLE.")
                return True
            log.warning(f"  [PRE-CHECK] Empty response from model '{model}'.")
            return False
        except Exception as e:
            if key_manager.is_quota_or_auth_error(e):
                desc_key = f"#{key_manager.current_idx} ('{key_manager.current_name}', {key_manager.current_type})"
                log.warning(f"  [PRE-CHECK] Quota/auth error on key {desc_key}: {e}")
                if key_manager.rotate_key(reason=str(e)):
                    continue
                else:
                    log.critical("  [PRE-CHECK] No API key left.")
                    return False
            else:
                log.error(f"  [PRE-CHECK] Model '{model}' NOT available or error: {e}")
                return False
    return False


def ollama_generate(prompt: str, model: str = PRIMARY_MODEL, temperature: float = 0.7) -> str:
    """
    Calls Ollama Cloud sequentially.
    - If the current API key has run out of quota / credits, it switches to the next one automatically and retries.
    - Retries MAX_RETRIES times with backoff for transient errors.
    - SIGALRM for the timeout of a single call (Linux/macOS).
    """
    attempt = 1
    while attempt <= MAX_RETRIES:
        if key_manager.client is None:
            log.critical("  [LLM] No API key available.")
            return ""

        desc_key = f"#{key_manager.current_idx} ('{key_manager.current_name}', {key_manager.current_type})"
        log.info(f"  [LLM] model={model} (key {desc_key}) attempt={attempt}/{MAX_RETRIES}")

        try:
            # ── timeout via SIGALRM ──────────────────
            if hasattr(signal, "SIGALRM"):
                def _handler(signum, frame):
                    raise TimeoutError(f"Timeout of {REQUEST_TIMEOUT}s exceeded")
                signal.signal(signal.SIGALRM, _handler)
                signal.alarm(REQUEST_TIMEOUT)

            response = key_manager.client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
                options={"temperature": temperature},
            )

            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)

            content = response.message.content
            if content and content.strip():
                return content.strip()

            log.warning(f"  [LLM] empty response from {model}")

        except TimeoutError as e:
            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)
            log.error(f"  [LLM] {e}")
        except Exception as e:
            if hasattr(signal, "SIGALRM"):
                signal.alarm(0)

            # Check whether it is a quota/authorisation error, to rotate the key
            if key_manager.is_quota_or_auth_error(e):
                desc_key = f"#{key_manager.current_idx} ('{key_manager.current_name}', {key_manager.current_type})"
                log.warning(f"  [LLM] Limit/quota error detected on key {desc_key}: {e}")
                if key_manager.rotate_key(reason=str(e)):
                    log.info("  [LLM] Retrying immediately with the new key...")
                    continue
                else:
                    log.critical("  [LLM] All API keys are exhausted!")
                    return ""
            else:
                log.error(f"  [LLM] error ({model}): {e}")

        # backoff before the next attempt for transient errors
        if attempt < MAX_RETRIES:
            wait = RETRY_DELAY * attempt
            log.info(f"  [LLM] waiting {wait}s…")
            time.sleep(wait)
        attempt += 1

    log.critical("  [LLM] all attempts failed")
    return ""

# ─────────────────────────────────────────────
#  DATASET ANALYSIS  (pandas)
# ─────────────────────────────────────────────
class DatasetProfile:
    """Full statistical profile, computed only once per dataset."""

    def __init__(self, df: pd.DataFrame):
        self.n_rows = len(df)
        self.n_cols = len(df.columns)
        self.columns = df.columns.tolist()

        self.label_distribution = df[LABEL_COLUMN].value_counts().to_dict()

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categ_cols   = [c for c in df.select_dtypes(exclude=[np.number]).columns
                        if c != LABEL_COLUMN]

        # numeric statistics
        self.numeric_stats: dict = {}
        for c in numeric_cols:
            s = df[c].dropna()
            self.numeric_stats[c] = dict(
                min=float(s.min()), max=float(s.max()),
                mean=round(float(s.mean()), 4), std=round(float(s.std()), 4),
                q25=float(s.quantile(0.25)), q50=float(s.quantile(0.50)),
                q75=float(s.quantile(0.75)),
            )

        # categorical statistics
        self.categorical_stats: dict = {}
        for c in categ_cols:
            vc = df[c].value_counts()
            self.categorical_stats[c] = dict(
                n_unique=int(df[c].nunique()),
                top_values=vc.head(10).to_dict(),
            )

        # texts ready for the prompts
        sc_lines = []
        for c in numeric_cols:
            st = self.numeric_stats[c]
            sc_lines.append(
                f"  - '{c}' (numeric): range [{st['min']}, {st['max']}], "
                f"mean={st['mean']}, std={st['std']}"
            )
        for c in categ_cols:
            top = list(self.categorical_stats[c]["top_values"].keys())[:5]
            sc_lines.append(f"  - '{c}' (categorical): allowed values → {top}")
        self.schema_constraints = "SCHEMA CONSTRAINTS:\n" + "\n".join(sc_lines)

        dg_lines = []
        for c in numeric_cols:
            st = self.numeric_stats[c]
            if len(numeric_cols) < 15: 
                dg_lines.append(f"  - '{c}': Q25={st['q25']}, median={st['q50']}, Q75={st['q75']}")
        self.distribution_summary = "DISTRIBUTION GUIDANCE:\n" + "\n".join(dg_lines)

    def log_analysis(self, minority_class: str):
        log.info("─" * 60)
        log.info(f"DATASET ANALYSIS  ({self.n_rows} rows × {self.n_cols} columns)")
        log.info(f"Class distribution : {self.label_distribution}")
        log.info(f"Minority class     : '{minority_class}'")
        for c, st in self.numeric_stats.items():
            log.info(f"  {c}: min={st['min']} max={st['max']} "
                     f"mean={st['mean']} std={st['std']}")
        for c, st in self.categorical_stats.items():
            log.info(f"  {c}: {st['n_unique']} unique, "
                     f"top={list(st['top_values'].keys())[:3]}")
        log.info("─" * 60)

# ─────────────────────────────────────────────
#  CHECKPOINT
# ─────────────────────────────────────────────
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def _sanitize_model_name(model: str) -> str:
    return re.sub(r"[:/]", "_", model)


def get_strategy_output_path(model: str, dataset_name: str, strategy: AugStrategy) -> str:
    model_dir = os.path.join(AUGMENTED_DIR, _sanitize_model_name(model))
    os.makedirs(model_dir, exist_ok=True)
    return os.path.join(model_dir, f"{dataset_name}_{strategy.value}.csv")


def _ckpt_path(dataset_name: str, model: str, strategy: str, batch_idx: int) -> str:
    key = hashlib.md5(f"{dataset_name}_{model}_{strategy}_{batch_idx}".encode()).hexdigest()[:10]
    return os.path.join(CHECKPOINT_DIR, f"{key}.json")


def save_checkpoint(dataset_name: str, model: str, strategy: str, batch_idx: int, raw: str):
    with open(_ckpt_path(dataset_name, model, strategy, batch_idx), "w", encoding="utf-8") as f:
        json.dump({"dataset": dataset_name, "model": model, "strategy": strategy,
                   "batch": batch_idx, "ts": datetime.now().isoformat(),
                   "response": raw}, f)


def load_checkpoint(dataset_name: str, model: str, strategy: str, batch_idx: int) -> Optional[str]:
    p = _ckpt_path(dataset_name, model, strategy, batch_idx)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)["response"]
    return None

# ─────────────────────────────────────────────
#  CSV PARSER
# ─────────────────────────────────────────────
def parse_csv_from_response(response: str, expected_cols: list) -> pd.DataFrame:
    """Extracts a CSV DataFrame from the LLM response, tolerant of the format."""
    clean = re.sub(r"```[a-z]*\n?", "", response).strip()
    lines = clean.splitlines()

    # find the header row
    start = 0
    for i, ln in enumerate(lines):
        if any(c in ln for c in expected_cols):
            start = i
            break

    csv_text = "\n".join(lines[start:])
    for sep in [",", ";", "\t", "|"]:
        try:
            df = pd.read_csv(StringIO(csv_text), sep=sep)
            #print(df.head())

            res = len(set(df.columns) & set(expected_cols)) >= max(1, len(expected_cols) // 2)
            #print("\n (set(df.columns)", set(df.columns),  res, "\n")
            #if len(set(df.columns) & set(expected_cols)) >= max(1, len(expected_cols) // 2):
            return df
        except Exception as e:
            print(f"Error reading the CSV: {e}")
            continue
    return pd.DataFrame()

# ─────────────────────────────────────────────
#  PROMPT BUILDER
# ─────────────────────────────────────────────
def _header(profile: DatasetProfile, examples_csv: str, n: int, minority_class: str) -> str:
    return (
        f"You are an expert in data augmentation for tabular datasets.\n"
        f"You must generate exactly {n} new synthetic rows\n"
        f"belonging ONLY to the minority class: '{minority_class}'.\n\n"
        f"{profile.schema_constraints}\n\n"
        f"{profile.distribution_summary}\n\n"
        f"Real examples of the minority class (few-shot):\n{examples_csv}\n"
    )


def _footer(cols: list) -> str:
    return (
        f"\nAnswer ONLY with a valid CSV (comma separator).\n"
        f"Exact header on the first row: {','.join(cols)}\n"
        f"No additional text, no markdown block, no empty rows.\n"
    )


# ── 1. Schema Constraints ────────────────────
def prompt_schema_constraints(p, ex, n, mc, **_):
    return _header(p, ex, n, mc) + f"""
STRICTLY respect the schema constraints:
- No numeric value outside the indicated ranges.
- Only allowed values for the categorical columns.
- No NULL or missing field.
- Generate exactly {n} rows.
""" + _footer(p.columns)


# ── 2. Distribution Guidance ─────────────────
def prompt_distribution_guidance(p, ex, n, mc, **_):
    return _header(p, ex, n, mc) + f"""
Follow the distribution guidance to produce realistic data:
- The numeric values must reflect the observed distribution (Q25–Q75).
- Introduce realistic variability: do not copy the examples identically.
- Keep the correlations between columns present in the examples.
Generate {n} varied but statistically coherent rows.
""" + _footer(p.columns)


# ── 3. Hierarchical CoT ──────────────────────
def prompt_cot_hierarchical(p, ex, n, mc, **_):
    return _header(p, ex, n, mc) + f"""
Follow these reasoning levels BEFORE writing the CSV:

LEVEL 1 — STRUCTURE
  Which columns are numeric? Which are categorical?
  Are there evident correlations between the columns in the examples?

LEVEL 2 — DISTRIBUTION
  For each numeric column, what is the plausible interval?
  For the categorical ones, what are the dominant values?

LEVEL 3 — INTERNAL COHERENCE
  Do the columns influence each other? (e.g. age↔income, hours↔output)
  The new rows must respect these relationships.

LEVEL 4 — GENERATION
  Now generate the {n} examples applying all the constraints identified above.
""" + _footer(p.columns)


# ── 4. CoT Self-Consistency ──────────────────
def prompt_cot_self_consistency(p, ex, n, mc, **_):
    return _header(p, ex, n, mc) + f"""
Use this self-verification process before producing the final CSV:

STEP 1 — First draft
  Generate {n} synthetic rows respecting schema and distribution.

STEP 2 — Statistical check
  Are the means and variances of the generated rows consistent with the examples?
  If not, correct the anomalous values.

STEP 3 — Semantic check
  Does each row make sense? Are there impossible or contradictory combinations?
  If so, correct them.

STEP 4 — Final output
  Write the final CSV only after applying the corrections.
""" + _footer(p.columns)


# ── 5. CoT ReAct ─────────────────────────────
def prompt_cot_react(p, ex, n, mc, **_):
    return _header(p, ex, n, mc) + f"""
Apply the ReAct pattern (Reasoning + Acting):

[Thought 1] What are the key statistical characteristics of the class '{mc}'?
[Action 1]  Compute mean and range for each numeric column from the examples.
[Obs 1]     Note down the values.

[Thought 2] Are there important categorical constraints?
[Action 2]  List the allowed values for each categorical column.
[Obs 2]     Note down the constraints.

[Thought 3] How are the columns correlated with each other?
[Action 3]  Identify the 2–3 strongest correlations from the examples.
[Obs 3]     Note down the correlations.

[Thought 4] I generate {n} rows respecting everything above.
[Action 4]  Write the final CSV.
""" + _footer(p.columns)


# ── 6. CoT Ensemble ──────────────────────────
_PERSPECTIVES = [
    ("STATISTICAL",  "Priority: statistical fidelity — mean, std and distribution must match."),
    ("SEMANTIC",     "Priority: semantic plausibility — each row must be realistic in the domain."),
    ("DIVERSITY",    "Priority: diversity — cover edges, rare cases, extreme but plausible values."),
]

def prompt_cot_ensemble(p, ex, n, mc, perspective: int = 0, **_):
    name, focus = _PERSPECTIVES[perspective % len(_PERSPECTIVES)]
    return _header(p, ex, n, mc) + f"""
Active perspective: {name}
{focus}

Reason from this perspective:
1. What must you guarantee as a priority with this perspective?
2. Which columns require more attention?
3. Generate {n} rows optimised according to this perspective.
""" + _footer(p.columns)


# ── 7. CoT Decision Tree ─────────────────────
def prompt_cot_decision_tree(p, ex, n, mc, **_):
    pivot = list(p.numeric_stats.keys())[0] if p.numeric_stats else "main_feature"
    return _header(p, ex, n, mc) + f"""
Mentally build a decision tree and use it to generate:

ROOT → class = '{mc}'

NODE [{pivot}]
  Branch A: {pivot} < median
    → which other features tend to be low? which categorical values dominate?
  Branch B: {pivot} >= median
    → which other features tend to be high? which categorical values dominate?

LEAVES → generate examples following the paths.
         Distribute evenly between Branch A and Branch B to maximise variety.

Generate {n} rows in total (balanced between the branches).
""" + _footer(p.columns)


# ── 8. CoT Confidence ────────────────────────
def prompt_cot_confidence(p, ex, n, mc, **_):
    return _header(p, ex, n, mc) + f"""
For each row, internally apply this confidence filter:

  Score = 0.4 × (numeric range respected)
        + 0.3 × (categorical coherence)
        + 0.3 × (semantic plausibility)

  If score < 0.7 → discard and regenerate the row.
  Include in the final CSV ONLY rows with score >= 0.7.

Generate at least {n} valid rows (the number of discarded rows does not count).
The score column must NOT appear in the CSV — it is only an internal filter.
""" + _footer(p.columns)


# ── Dispatcher ───────────────────────────────
_PROMPT_FN = {
    AugStrategy.SCHEMA_CONSTRAINTS:   prompt_schema_constraints,
    AugStrategy.DISTRIBUTION_GUIDE:   prompt_distribution_guidance,
    AugStrategy.COT_HIERARCHICAL:     prompt_cot_hierarchical,
    AugStrategy.COT_SELF_CONSISTENCY: prompt_cot_self_consistency,
    AugStrategy.COT_REACT:            prompt_cot_react,
    AugStrategy.COT_ENSEMBLE:         prompt_cot_ensemble,
    AugStrategy.COT_DECISION_TREE:    prompt_cot_decision_tree,
    AugStrategy.COT_CONFIDENCE:       prompt_cot_confidence,
}


def build_prompt(strategy: AugStrategy, profile: DatasetProfile,
                 examples_csv: str, n: int,
                 minority_class: str, perspective: int = 0) -> str:
    return _PROMPT_FN[strategy](
        p=profile, ex=examples_csv, n=n,
        mc=minority_class, perspective=perspective,
    )

# ─────────────────────────────────────────────
#  BATCH GENERATION (sequential)
# ─────────────────────────────────────────────
def generate_batch(
    dataset_name: str,
    few_shot: pd.DataFrame,
    profile: DatasetProfile,
    minority_class: str,
    batch_idx: int,
    strategy: AugStrategy,
    model: str = PRIMARY_MODEL,
    n: int = N_GEN_AT_TIME,
    perspective: int = 0,
) -> pd.DataFrame:
    """Generates a batch of n rows with the given strategy, sequentially."""

    # ── use the cache if it exists ───────────
    cached = load_checkpoint(dataset_name, model, strategy.value, batch_idx)
    if cached:
        log.info(f"    [cache] batch {batch_idx} already present")
        raw = cached
    else:
        examples_csv = few_shot.to_csv(index=False)
        prompt = build_prompt(strategy, profile, examples_csv, n,
                              minority_class, perspective)

        log.info(f"    [LLM] model={model}  strategy={strategy.value}  batch={batch_idx}  n={n}")
        raw = ollama_generate(prompt, model=model)

        if not raw:
            log.warning(f"    [LLM] empty response — batch {batch_idx} skipped")
            return pd.DataFrame()

        # save the raw response
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        fname = f"{dataset_name}_{_sanitize_model_name(model)}_{strategy.value}_{batch_idx}_{batch_idx + n}.txt"
        with open(os.path.join(OUTPUT_DIR, fname), "w", encoding="utf-8") as f:
            f.write(raw)
        save_checkpoint(dataset_name, model, strategy.value, batch_idx, raw)

    #print("raw\n\n", raw)
    #print("profile.columns\n\n", profile.columns)
    df_new = parse_csv_from_response(raw, profile.columns)
    if df_new.empty:
        log.warning(f"    [parse] CSV could not be extracted from batch {batch_idx}")
    else:
        # force the correct class on all the generated rows
        df_new[LABEL_COLUMN] = minority_class
        log.info(f"    [parse] {len(df_new)} rows extracted")
    return df_new

# ─────────────────────────────────────────────
#  AUGMENT DATASET
# ─────────────────────────────────────────────
def augment_dataset(file_path: str, strategies: list, model: str) -> None:
    """
    Reads the CSV and augments ONLY the minority class until it matches
    the majority class. For each strategy it saves a separate file in
    AUGMENTED_DIR/{model}/{dataset}_{strategy}.csv, updated at every batch.
    """
    dataset_name = os.path.splitext(os.path.basename(file_path))[0]
    log.info(f"\n{'=' * 60}")
    log.info(f"Dataset: {dataset_name}  |  Model: {model}")

    df = pd.read_csv(file_path)

    if LABEL_COLUMN not in df.columns:
        log.error(f"  Column '{LABEL_COLUMN}' not found — skip.")
        return

    profile = DatasetProfile(df)
    counts  = df[LABEL_COLUMN].value_counts()

    majority_class = counts.idxmax()
    minority_class = counts.idxmin()
    diff = int(counts[majority_class] - counts[minority_class])

    profile.log_analysis(minority_class)
    log.info(f"  To generate (diff): {diff} rows for '{minority_class}'")

    if diff <= 0:
        log.info("  Dataset already balanced — skip.")
        return

    few_shot = df[df[LABEL_COLUMN] == minority_class].sample(
        min(N_FEW_SHOT, int(counts[minority_class])), random_state=42
    )

    # ── loop over the strategies (sequential) ──
    for strategy in strategies:
        out_path = get_strategy_output_path(model, dataset_name, strategy)
        log.info(f"\n  ── Strategy: {strategy.value}  |  Model: {model} ──")

        # resume: count the rows already generated for this strategy
        if os.path.exists(out_path):
            existing_aug = pd.read_csv(out_path)
            already_generated = max(0, len(existing_aug) - len(df))
            generated_rows = existing_aug.iloc[len(df):].reset_index(drop=True)
            if already_generated >= diff:
                log.info(f"    Strategy already completed ({already_generated} rows) — skip")
                continue
            #continue #Added by stefano
            log.info(f"    Resume: {already_generated} rows already present")
        else:
            already_generated = 0
            generated_rows = pd.DataFrame()

        perspective = 0
        generated_count = already_generated

        for batch_start in range(already_generated, diff + N_GEN_AT_TIME, N_GEN_AT_TIME):
            if generated_count >= diff:
                break

            batch_df = generate_batch(
                dataset_name, few_shot, profile, minority_class,
                batch_start, strategy, model,
                n=N_GEN_AT_TIME, perspective=perspective,
            )

            if not batch_df.empty:
                generated_rows = pd.concat([generated_rows, batch_df], ignore_index=True)
                generated_count += len(batch_df)

                # save incrementally after every batch with data
                rows_to_save = generated_rows.head(diff)
                aug_df = pd.concat([df, rows_to_save], ignore_index=True)
                aug_df.to_csv(out_path, index=False)
                new_counts = aug_df[LABEL_COLUMN].value_counts().to_dict()
                log.info(f"    [save] {out_path} — {len(aug_df)} rows  |  dist: {new_counts}")

            if strategy == AugStrategy.COT_ENSEMBLE:
                perspective = (perspective + 1) % len(_PERSPECTIVES)

        log.info(f"  Strategy {strategy.value}: {generated_count} rows generated in total.")

# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    for d in [OUTPUT_DIR, AUGMENTED_DIR, CHECKPOINT_DIR, DATASET_DIR]:
        os.makedirs(d, exist_ok=True)

    # ── Pre-check of the availability of the Ollama Cloud models ──
    log.info("\n" + "=" * 60)
    log.info("PRE-CHECK OF OLLAMA CLOUD MODEL AVAILABILITY")
    log.info("=" * 60)
    available_models = []
    for model in MODELS:
        if check_model_availability(model):
            available_models.append(model)
        else:
            log.warning(f"  [SKIP] Model '{model}' is not available and will be skipped.")

    if not available_models:
        log.critical("None of the specified models is available or all the API keys are exhausted.")
        return

    log.info(f"\nModels available for the run ({len(available_models)}/{len(MODELS)}): {available_models}")

    # ── Datasets to augment ──
    # Set DATASET_FILTER = "dataset_name" to restrict the search to a specific file, or None for all the datasets.
    DATASET_FILTER = None

    csv_files = sorted([
        f for f in os.listdir(DATASET_DIR)
        if f.endswith(".csv") and (DATASET_FILTER is None or DATASET_FILTER in f)
    ])

    if not csv_files:
        log.warning(f"No CSV found in '{DATASET_DIR}'.")
        return

    log.info(f"Dataset files found ({len(csv_files)}): {csv_files}")

    selected_strategies = [
        AugStrategy.SCHEMA_CONSTRAINTS,
        AugStrategy.DISTRIBUTION_GUIDE,
        AugStrategy.COT_HIERARCHICAL,
        AugStrategy.COT_SELF_CONSISTENCY,
        AugStrategy.COT_REACT,
        AugStrategy.COT_ENSEMBLE,
        AugStrategy.COT_DECISION_TREE,
        AugStrategy.COT_CONFIDENCE,
    ]

    for model in available_models:
        if key_manager.client is None:
            log.critical("[MAIN] All the API keys are exhausted. Pipeline interrupted.")
            break

        log.info(f"\n{'#' * 60}")
        log.info(f"ACTIVE MODEL: {model}")
        for fname in tqdm(csv_files, desc=f"Dataset ({model})"):
            if key_manager.client is None:
                log.critical("[MAIN] All the API keys are exhausted. Pipeline interrupted.")
                break

            file_path = os.path.join(DATASET_DIR, fname)

            # ── retry with auto-restart on error ──
            for attempt in range(1, MAX_RETRIES + 1):
                log.info(f"\n[MAIN] {fname} | {model} — attempt {attempt}/{MAX_RETRIES}")
                try:
                    augment_dataset(file_path, selected_strategies, model)
                    break  # success → next file
                except Exception as e:
                    log.error(f"[MAIN] error while processing {fname} ({model}): {e}")
                    if attempt < MAX_RETRIES:
                        wait = RETRY_DELAY * attempt
                        log.info(f"[MAIN] restarting in {wait}s…")
                        time.sleep(wait)
                    else:
                        log.critical(f"[MAIN] {fname} ({model}) failed after {MAX_RETRIES} attempts")

    log.info("\n✅ Pipeline completed.")


if __name__ == "__main__":
    main()