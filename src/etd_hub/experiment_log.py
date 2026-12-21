"""Experiment log: what was run, in order, and the key findings.

The EXPERIMENTS/FINDINGS trackers below are the single source of truth;
EXPERIMENTS.md at the repo root is a rendering of them. Re-run after changing
the trackers:

    uv run etd-hub experiment-log
"""

import argparse
from pathlib import Path

from .config import JUDGE_MODEL, REPO_ROOT

EXPERIMENTS = [
    ("Dataset & splits", "Excel export -> QA pairs; answer-level train/valid/test split stratified by question (every question in train; re-split from the earlier question-grouped 430/41/40 design)", "done"),
    ("Lexicon reference levels", "empathy/creativity/tone sensitivity on expert answers per split", "done"),
    ("Baseline grid v1", "Kimi-K2.6 x {zero_shot, with_expert_context}, temp 0, judge 1-5", "superseded (Kimi dropped, judge rescaled)"),
    ("Fine-tuning attempt 1", "gpt-4o-mini-2024-07-18, 1 epoch, Azure Foundry", "cancelled while queued ($0)"),
    ("Fine-tuning attempt 2", "same job resubmitted", "succeeded: 751k trained tokens (~$2.25); evaluated at temp 0"),
    ("Study narrowed to FT-capable model", "MODELS=[gpt-4o-mini]; judge 1-10; lexicons cleaned (unique words, >=3 letters)", "done"),
    ("Temperature sweep", "gpt-4o-mini x {zero_shot, with_expert_context} x {0, 0.5, 1.0}", "done (ft v1 temp rows superseded by fine-tune v2)"),
    ("Judge switched to gpt-5.6-sol", "all cached generations re-scored by gpt-5.6-sol", "done"),
    ("Fine-tune v2", "gpt-4o-mini-2024-07-18, 1 epoch, all train answers; re-run to get a deployable model after the old ft deployment was deleted", "done: evaluated both conditions at temps 0/0.5/1"),
    ("Task-context v2 (forum-post framing)", "ETD-HUB context in every generation prompt; judge told answers are forum posts (criteria unchanged); PROMPT_VERSION/JUDGE_VERSION bumped so everything re-ran", "done"),
    ("In-context QA pairs", "with_qa_context / with_expert_and_qa_context: top-k retrieved train QA pairs in the prompt instead of fine-tuning (base model)", "done"),
    ("Style-guide conditions", "with_style_guide(_and_expert): explicit engage->link->ground->position construction guide in the prompt", "done"),
    ("Qualitative review", "side-by-side of generated answers vs expert references with judge sub-scores (etd-hub review)", "done"),
    ("Fine-tune v3 (construction-first)", "filtered/capped answers (50 train, 5 valid) + style-guide system prompt + generated rationale turn per record; multi-turn chat SFT, job ftjob-06e54e37c5f44882aaefee7395e96dec, suffix edthub3", "done: 120,878 trained tokens; deployed as ...-edt and evaluated on all conditions"),
    ("Plan-then-post protocol", "two-turn eval mirroring v3 training: question -> model's construction plan -> 'Write your forum post.' -> score the post; run on base, ft v2, ft v3", "done: best base condition (7.83 overall / 6.75 legal); v3 5.08 (bimodal), v2 4.17"),
    ("Answer-level re-split re-run", "all stages re-run under prompt v3 on the answer-level split: base grid + plan-then-post, re-fine-tuned v2 (ftjob-1b9abce0..., 397 train answers) and v3 (ftjob-5438e2fc..., 54 filtered answers + rationales); added etd-hub stats (Wilcoxon+Holm, bootstrap CIs) and etd-hub tables (docs/tables)", "done: 20 eval questions (after platform-test exclusion), 231 comparisons, 23 significant after Holm"),
    ("Platform-test exclusion + judge calibration", "the 'TEST:...' placeholder question dropped from every scoring stage (eval tasks, stats, tables, calibration; eval set 21 -> 20 questions, results regenerated from cache); judge calibrated on a 60-item stratified blinded sample against one domain expert (E1) and an independent LLM rater, Kimi-K2.6 (E2), plus a judge-model rerun as a self-consistency check", "done: J-E1 kappa_w 0.77-0.91 / rho 0.74-0.91 per dimension; expert-judge agreement (0.84) exceeds expert-rater (0.60) and judge-rater (0.71) agreement"),
]

FINDINGS = [
    "Task-context v2 (forum-post framing in generation prompts + judge, criteria unchanged) leaves the base model at 7.3-7.8 overall: the judge still rewards substance over brevity, so the framing change is safe.",
    "In-context QA pairs are the best condition for BOTH models: base with_qa_context 7.75 overall / 6.67 legal (vs 7.33/6.08 zero-shot), and the fine-tuned v2 model jumps from ~3.3 to 5.5 under with_expert_and_qa_context - retrieved exemplars rescue the style-collapsed model on individual questions (Q35: 3 -> 8 overall, specificity 9).",
    "The explicit construction guide (engage->link->ground->position) lifts legal grounding of the base model to 6.9-7.0 (vs 5.4-6.1), confirming the scaffold fine-tune v3 trains on is the right target.",
    "ft v2 under judge v2 remains verdict-only (legal 1.25-2.3 across conditions) and ROUGE anti-correlates with quality (rougeL 0.36 with overall 3 on Q35); it also fabricates citations when slot-filling a sources-share template (Q22).",
    "Judge artifact: on threads whose expert references are acknowledgements (Q22), overall tracks the references' engagement level (a bare thank-you scores 8) while sub-scores stay informative - read sub-scores there; communication_style is saturated (8-9) for all models and does not discriminate.",
    "v1 findings (superseded numbers, kept for history): fine-tuning raised expert-wording overlap (ROUGE-L 0.085 -> 0.229) but judges scored quality lower (7.5 -> 4.5/10) with depth lost (legal 5.25 -> 1.5); expert context helped the base but hurt the fine-tuned model due to train/eval prompt mismatch; ROUGE and judge scores are temperature-insensitive (0-1).",
    "Fine-tune v3 fixes the verdict-only collapse: zero_shot 6.33 overall / 4.75 legal (v2: 3.83/1.75; base: 7.33/6.08) and ROUGE stops anti-correlating (0.10, base-like) - depth is preserved while the community answer process is learned.",
    "v3 internalised the scaffold so literally that a single-turn prompt containing the construction guide makes it emit the plan instead of the post (with_style_guide 3.5 overall): single-turn evals of v3 must use zero_shot, not the guide prompt.",
    "plan_then_post (two-turn protocol) is the best condition in the entire study for the BASE model (7.83 overall / 6.75 legal - the plan works as chain-of-thought), does nothing for v2 (4.17/1.75), and is bimodal for v3 (5.08): with 50 records/1 epoch the turn-1-plan/turn-2-post register switch is unreliable - on failed questions the 'post' paraphrases the plan. More epochs (2-3) or more scaffolded records are the identified fix; serving v3 single-turn zero_shot already lands within 1 point of the base model.",
    "Caveats: 20 eval questions (5 with <=2 references), 1 epoch, rationale turns generated by the base model itself (self-distillation bias risk).",
    "Answer-level re-split (20 eval questions after platform-test exclusion, references = up to 5 held-out answers per question): absolute scores sit ~0.5 below the old 4-question set, which contained easy threads (Q14/Q22 average 8.0) - relative effects survive: expert/QA context beats zero-shot (7.08-7.17 vs 6.81 overall), the style guide still lifts legal grounding (6.03 vs 5.06).",
    "Wilcoxon vs zero_shot (Holm-corrected, t=0, n=20): no condition significantly improves overall for the base model; plan_then_post's legal/specificity/overall gains (+0.90/+0.90/+0.55, raw p <= 0.019) just miss correction (legal p_holm = 0.052). Significant: with_qa_context comm-style +0.45, tone-sensitivity -2.2 to -2.5 under plan_then_post and the style guide, and small ROUGE-1 decreases under the expert-context conditions.",
    "Re-trained v2 re-collapses on the new split (zero_shot 2.64 overall, best with_qa_context 3.43, plan-then-post 2.24): the style-mimicry collapse is split-independent.",
    "Re-trained v3: legacy_trained_format is its best condition (6.65 overall / 5.03 legal), zero_shot 6.05; the scaffold conditions degrade it SIGNIFICANTLY vs its own zero_shot (with_style_guide* and plan_then_post: overall -2.8 to -3.5, every rubric dimension) - the plan/post register confusion is confirmed at n=21 (v3 plan-then-post 3.51).",
    "Judge calibration (one domain expert + independent LLM rater Kimi-K2.6, 60 blinded stratified items, platform tests excluded): kappa_w 0.77-0.91 and rho 0.74-0.91 across dimensions (overall 0.84 / 0.83, MAE ~1.0) - the judge tracks expert judgement; communication_style is the weakest dimension (0.77 / 0.74), matching its known saturation. The expert agrees with the judge (0.84) far better than with the second LLM (0.60), so the alignment is not mere LLM-to-LLM consensus; a judge rerun reproduces its own scores almost exactly (kappa_w >= 0.96), confirming stability.",
]


def write_experiment_log(path: Path = REPO_ROOT / "EXPERIMENTS.md") -> Path:
    """Regenerate EXPERIMENTS.md from the EXPERIMENTS/FINDINGS trackers."""
    lines = [
        "# Experiments run (in order)", "",
        "Eval set: every question (valid+test answers as references; 4 questions in runs before the answer-level re-split). Metrics: ROUGE-1/2/L vs expert answers,",
        f"LLM-as-judge ({JUDGE_MODEL}, 1-10), lexicon metrics in % of word tokens",
        "(empathy / creativity / tone sensitivity). Regenerated by `uv run etd-hub experiment-log`",
        "from the trackers in `src/etd_hub/experiment_log.py` (single source of truth).",
        "Results: `data/results_base.csv`, `data/results_ft.csv`, `data/results_ft3.csv`,",
        "`data/results_plan_then_post.csv`, `data/llm_eval_cache.json` (all gitignored).", "",
        "| # | Experiment | Setup | Status |", "|---|---|---|---|",
    ]
    lines += [f"| {i} | {name} | {setup} | {status} |" for i, (name, setup, status) in enumerate(EXPERIMENTS, 1)]
    lines += ["", "Key findings:", ""] + [f"- {f}" for f in FINDINGS] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")
    return path


def main(argv: list[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Regenerate EXPERIMENTS.md from the study trackers.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "EXPERIMENTS.md")
    args = ap.parse_args(argv)
    write_experiment_log(args.out)


if __name__ == "__main__":
    main()
