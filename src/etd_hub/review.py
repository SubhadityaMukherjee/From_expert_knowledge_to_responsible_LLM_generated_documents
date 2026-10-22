"""Qualitative review: why scores are low/high.

Prints, per held-out question: the question, its top expert references, and the
generated answers with judge sub-scores, so the score a run receives can be
traced to what the text actually does. Covers every model present in the eval
cache under the CURRENT prompt/judge version (stale entries are skipped).
Missing (model, condition, temperature) combinations are simply skipped.

Run:
    uv run etd-hub review                        # every question, default conditions
    uv run etd-hub review --question-id 35 --conditions plan_then_post
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import CONDITIONS, DATA_DIR, JUDGE_VERSION, PLAN_THEN_POST, PROMPT_VERSION, TEMPERATURES
from .data import load_splits
from .evaluate import build_eval_tasks
from .prompts import clip


def show_question_review(cache: dict, task_by_id: dict, qid, conditions=CONDITIONS, temperatures=(0.0,), chars=2400) -> None:
    """Print one eval question with expert references and generated answers + sub-scores."""
    task = task_by_id[qid]
    print("=" * 100)
    print(f"Q{qid:g} [{task['theme_name']}] — {task['question_title']}")
    print(clip(task["question_body"], 400))
    print("\n-- expert references (top by votes):")
    for ref in task["references"][:2]:
        print("  *", clip(ref.replace("\n", " "), 300))
    # only models with generations under the CURRENT prompt/judge version
    # (old entries carry stale prompts and stale judge scores)
    current_models = {e.get("model") for e in cache.values()
                      if e.get("prompt_version") == PROMPT_VERSION or e.get("judge_version") == JUDGE_VERSION}
    models = sorted(m for m in current_models if m)
    for model in models:
        for cond in conditions:
            for t in temperatures:
                entry = next((e for e in cache.values()
                              if e.get("model") == model and e.get("condition") == cond
                              and e.get("temperature") == t and e.get("question_id") == qid), None)
                if entry is None:
                    continue
                s = entry.get("scores", {})
                print(f"\n-- {model} / {cond} / t={t}")
                print(f"   overall {s.get('overall', '?')} | eth {s.get('ethical_grounding', '?')} | "
                      f"legal {s.get('legal_grounding', '?')} | spec {s.get('specificity', '?')} | "
                      f"style {s.get('communication_style', '?')} | rougeL {entry.get('rouge', {}).get('rougeL', '?')}")
                print(clip(entry["answer"], chars))


def main(argv: list[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Qualitative side-by-side review of cached generations vs expert references.")
    ap.add_argument("--question-id", type=float, nargs="*", help="Eval questions to review (default: all)")
    ap.add_argument("--conditions", nargs="+",
                    default=CONDITIONS + [PLAN_THEN_POST],
                    help="Conditions to show (default: all standard + plan_then_post)")
    ap.add_argument("--temperatures", nargs="+", type=float, default=(0.0,))
    ap.add_argument("--chars", type=int, default=2400, help="Characters of each answer to print")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)

    cache_path = args.data_dir / "llm_eval_cache.json"
    if not cache_path.exists():
        raise FileNotFoundError(f"{cache_path} not found — run `uv run etd-hub evaluate` first")
    cache = json.loads(cache_path.read_text())

    splits = load_splits(args.data_dir)
    eval_df = pd.concat([splits["valid"], splits["test"]])
    tasks = build_eval_tasks(eval_df)
    task_by_id = {t["question_id"]: t for t in tasks}

    qids = args.question_id if args.question_id else sorted(task_by_id)
    for qid in qids:
        show_question_review(cache, task_by_id, qid, args.conditions, tuple(args.temperatures), args.chars)


if __name__ == "__main__":
    main()
