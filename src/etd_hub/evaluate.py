"""Evaluation grid: models x prompt conditions x temperatures on held-out questions.

For every (model, condition, temperature, question) the stage generates an
answer (or reuses the disk cache), then scores it with:

- ROUGE-1/2/L F1 against the expert answers (up to 5 per question),
- LLM-as-judge (JUDGE_MODEL, 1-10 rubric: ethical/legal grounding, specificity,
  communication style, overall),
- the deterministic lexicon metrics (see lexicon_metrics).

Generations and scores are cached in `data/llm_eval_cache.json` keyed by
(model, condition, temperature, PROMPT_VERSION, question) — bump PROMPT_VERSION
in config when prompts change and JUDGE_VERSION when the rubric changes. Re-runs
never re-bill anything cached.

Run:
    uv run etd-hub evaluate                                  # baseline grid (base models)
    uv run etd-hub evaluate --csv results_ft3.csv --add-known-ft-models
    uv run etd-hub evaluate --plan-then-post                 # two-turn protocol
"""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from openai import NotFoundError, OpenAI, RateLimitError
from rouge_score import rouge_scorer

from .azure_client import check_deployments, connect_client, deployment_id
from .config import CONDITIONS, CONDITION_DESCRIPTIONS, DATA_DIR, ENV_PATH, JUDGE_MODEL, JUDGE_VERSION, MODELS, MODEL_DESCRIPTIONS, PLAN_THEN_POST, PROMPT_VERSION, TEMPERATURES, FT_ONLY_CONDITIONS
from .data import load_splits
from .lexicon_metrics import lexicon_scores
from .prompts import JUDGE_RUBRIC, build_messages

ROUGE_METRICS = ["rouge1", "rouge2", "rougeL"]


def build_eval_tasks(eval_df: pd.DataFrame) -> list[dict]:
    """One generation task per question; references are its expert answers
    (up to 5, in export order). Platform test posts ('TEST: ...' questions)
    are skipped — they are placeholder noise, not eval material."""
    from .data import is_platform_test_title  # late import keeps the module import graph flat

    tasks, skipped = [], 0
    for qid, g in eval_df.groupby("question_id"):
        row = g.iloc[0]
        if is_platform_test_title(row["question_title"]):
            skipped += 1
            continue
        refs = g["answer_description"].dropna().head(5).tolist()
        tasks.append({
            "question_id": qid,
            "theme_name": row["theme_name"],
            "theme_description": row["theme_description"],
            "question_title": row["question_title"],
            "question_body": row["question_body"],
            "references": refs,
        })
    if skipped:
        print(f"skipped {skipped} platform-test question(s) (placeholder threads, not evaluated)")
    return tasks


@dataclass
class EvalContext:
    """Everything the eval loop needs: client, tasks, train pool, disk cache."""

    client: OpenAI
    tasks: list[dict]
    train_df: pd.DataFrame          # exemplar pool for the with_qa_context conditions
    cache_path: Path
    judge_model: str = JUDGE_MODEL
    task_by_id: dict = field(init=False)
    cache: dict = field(init=False)
    rouge: object = field(init=False)

    def __post_init__(self):
        self.task_by_id = {t["question_id"]: t for t in self.tasks}
        self.cache = json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        self.rouge = rouge_scorer.RougeScorer(ROUGE_METRICS, use_stemmer=True)

    def save_cache(self) -> None:
        """Persist the generation/score cache to disk."""
        self.cache_path.write_text(json.dumps(self.cache, indent=2, ensure_ascii=False))


def parse_judge_json(text: str) -> dict | None:
    """Extract the judge's JSON verdict, tolerating code fences or prose around it."""
    text = re.sub(r"```(json)?", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        try:
            return json.loads(m.group()) if m else None
        except json.JSONDecodeError:
            return None


def rouge_vs_references(ctx: EvalContext, answer: str, references: list[str]) -> dict[str, float]:
    """ROUGE-1/2/L F1 of `answer` against one or more expert references."""
    scores = ctx.rouge.score_multi(references, answer) if len(references) > 1 else ctx.rouge.score(references[0], answer)
    return {m: round(s.fmeasure, 4) for m, s in scores.items()}


def judge(ctx: EvalContext, task: dict, answer: str) -> dict:
    """Score `answer` against the task's expert references with the LLM-as-judge.

    The judge always runs at its default temperature (reasoning model) and
    returns the five rubric dimensions as ints, or {} if its JSON verdict
    could not be parsed.
    """
    refs = "\n\n---\n\n".join(r[:2000] for r in task["references"])
    user = (
        f"# Question: {task['question_title']}\n\n{task['question_body']}\n\n"
        f"# Expert reference answers\n{refs}\n\n"
        f"# Candidate answer to evaluate\n{answer}"
    )
    resp = _chat_with_retry(
        ctx.client,
        model=deployment_id(ctx.judge_model),  # reasoning judge: default temperature only
        messages=[{"role": "system", "content": JUDGE_RUBRIC}, {"role": "user", "content": user}],
    )
    return parse_judge_json(resp.choices[0].message.content or "") or {}


def _cache_key(model: str, condition: str, temperature: float, task: dict) -> str:
    """Stable cache key for one generation job (model x condition x temperature x
    question x prompt wording). Bumping PROMPT_VERSION invalidates old entries."""
    return hashlib.sha256(
        f"{model}|{condition}|t={temperature}|pv={PROMPT_VERSION}|{task['question_id']}|{task['question_body']}".encode()
    ).hexdigest()


def _chat_with_retry(client: OpenAI, max_attempts: int = 8, **kwargs):
    """chat.completions.create with exponential backoff on rate limits.

    Freshly created deployments (e.g. new fine-tunes) often carry a low default
    tokens-per-minute quota; instead of crashing the grid we wait out the 429s,
    honouring the server's retry-after header when present.
    """
    delay = 2.0
    for attempt in range(max_attempts):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError as e:
            if attempt == max_attempts - 1:
                raise
            retry_after = getattr(getattr(e, "response", None), "headers", {}).get("retry-after")
            time.sleep(float(retry_after) if retry_after else delay)
            delay = min(delay * 2, 60.0)


def _run_one(ctx: EvalContext, job: tuple) -> dict:
    """Generate (or reuse cache), then score with ROUGE + LLM judge."""
    model, condition, temperature, task = job
    key = _cache_key(model, condition, temperature, task)
    if key not in ctx.cache or "answer" not in ctx.cache[key]:
        plan = None
        try:
            messages = build_messages(task, condition, ctx.train_df)
            if condition == PLAN_THEN_POST:
                # mirror v3's training protocol: model drafts its construction
                # plan first, then writes the forum post in a second turn
                plan = _chat_with_retry(
                    ctx.client, model=deployment_id(model), temperature=temperature, messages=messages,
                ).choices[0].message.content
                messages = messages + [
                    {"role": "assistant", "content": plan},
                    {"role": "user", "content": "Write your forum post."},
                ]
            resp = _chat_with_retry(
                ctx.client,
                model=deployment_id(model),
                temperature=temperature,
                messages=messages,
            )
        except NotFoundError:
            return {"model": model, "condition": condition, "question_id": task["question_id"], "error": "deployment_not_found"}
        ctx.cache[key] = {
            "model": model, "condition": condition, "temperature": temperature,
            "question_id": task["question_id"], "prompt_version": PROMPT_VERSION,
            "answer": resp.choices[0].message.content,
            **({"plan": plan} if condition == PLAN_THEN_POST else {}),
        }
    entry = ctx.cache[key]
    if "lexicon" not in entry:
        entry["lexicon"] = lexicon_scores(entry["answer"])  # percentages cached with the entry
    if "rouge" not in entry:
        ref_task = ctx.task_by_id[task["question_id"]]
        entry["rouge"] = rouge_vs_references(ctx, entry["answer"], ref_task["references"])
    # re-judge when the rubric changed (JUDGE_VERSION), otherwise reuse the cached scores
    if entry.get("judge_version") != JUDGE_VERSION:
        ref_task = ctx.task_by_id[task["question_id"]]
        entry["scores"] = judge(ctx, ref_task, entry["answer"])  # judge always at its default temperature
        entry["judge_version"] = JUDGE_VERSION
    return entry


def run_grid(ctx: EvalContext, models: list[str], conditions: list[str] = None, temperatures: list[float] = None,
             max_workers: int = 6) -> pd.DataFrame:
    """Evaluate models x conditions x temperatures x tasks concurrently; returns
    mean metrics per (model, condition, temperature). Results are cached;
    un-deployed models are skipped with a warning instead of crashing the run."""
    conditions = conditions or CONDITIONS
    temperatures = temperatures or TEMPERATURES
    jobs = [(m, c, t, task) for m in models for c in conditions for t in temperatures for task in ctx.tasks]
    entries = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_run_one, ctx, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            m, c, t, task = futures[fut]
            entry = fut.result()
            entries.append(entry)
            if "error" in entry:
                print(f"SKIPPED {m} / {c} / t={t} / q{task['question_id']}: {entry['error']} — deploy this model on the Azure resource first", flush=True)
            else:
                print(f"done {m} / {c} / t={t} / q{task['question_id']} | judge overall: {entry.get('scores', {}).get('overall', '?')}", flush=True)
            if i % 25 == 0:  # crash-safe: rate-limit outages must not lose finished work
                ctx.save_cache()
    ctx.save_cache()
    failed = {e["model"] for e in entries if "error" in e}
    if failed:
        print(f"\nno deployment for: {sorted(failed)} — create deployments in Azure AI Foundry to include them")
    rows = [
        {"model": e["model"], "condition": e["condition"], "temperature": e["temperature"],
         **(e.get("rouge") or {}), **(e.get("lexicon") or {}), **(e.get("scores") or {})}
        for e in entries if "error" not in e
    ]
    if not rows:
        raise RuntimeError("no successful generations — check model deployments")
    return pd.DataFrame(rows).groupby(["model", "condition", "temperature"]).mean(numeric_only=True).round(3)


def save_results_csv(results: pd.DataFrame, csv_name: str, data_dir: Path = DATA_DIR) -> Path:
    """Persist a results table (with model/condition description columns) to `data_dir/<csv_name>`."""
    out_path = Path(data_dir) / csv_name
    out = results.reset_index()
    out.insert(1, "model_description", out["model"].map(MODEL_DESCRIPTIONS).fillna("Fine-tuned model (see data/ft*_jobs.json)."))
    out.insert(3, "condition_description", out["condition"].map(CONDITION_DESCRIPTIONS).fillna(""))
    out.to_csv(out_path, index=False)
    return out_path


def main(argv: list[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Run the evaluation grid (ROUGE + LLM judge + lexicon metrics) on the held-out questions.")
    ap.add_argument("--models", nargs="+", default=MODELS, help=f"Models to evaluate (default: {MODELS})")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS, help="Prompt conditions (default: all)")
    ap.add_argument("--ft-conditions", action="store_true", help=f"Also run the fine-tune-only conditions {FT_ONLY_CONDITIONS}")
    ap.add_argument("--plan-then-post", action="store_true", help=f"Run the '{PLAN_THEN_POST}' two-turn protocol instead of the standard conditions")
    ap.add_argument("--temperatures", nargs="+", type=float, default=TEMPERATURES)
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--add-known-ft-models", action="store_true", help="Add every fine-tuned model with a succeeded job (data/ft*_jobs.json) to --models")
    ap.add_argument("--csv", default="results_base.csv", help="Result table file name under data/ (default: results_base.csv)")
    ap.add_argument("--max-workers", type=int, default=6)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--env-file", type=Path, default=ENV_PATH)
    args = ap.parse_args(argv)

    from .finetune import known_ft_models  # late import: avoids a client dependency cycle

    splits = load_splits(args.data_dir)
    eval_df = pd.concat([splits["valid"], splits["test"]])
    tasks = build_eval_tasks(eval_df)
    print(f"{len(tasks)} eval questions (valid + test)")

    models = list(args.models)
    if args.add_known_ft_models:
        client, _ = connect_client(args.env_file)
        ft_ids = known_ft_models(client, args.data_dir)
        print(f"known fine-tuned models: {ft_ids or 'none'}")
        models += [m for m in ft_ids if m not in models]

    conditions = [PLAN_THEN_POST] if args.plan_then_post else list(args.conditions)
    if args.ft_conditions and not args.plan_then_post:
        conditions += FT_ONLY_CONDITIONS

    client, _ = connect_client(args.env_file)
    check_deployments(client, models + [args.judge_model])
    ctx = EvalContext(client=client, tasks=tasks, train_df=splits["train"], cache_path=args.data_dir / "llm_eval_cache.json", judge_model=args.judge_model)
    results = run_grid(ctx, models, conditions, args.temperatures, args.max_workers)
    print(f"\nwrote {save_results_csv(results, args.csv, args.data_dir)}")
    print(results)


if __name__ == "__main__":
    main()
