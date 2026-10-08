# Experiments run (in order)

Eval set: 4 held-out questions (valid + test splits). Metrics: ROUGE-1/2/L vs expert
answers, LLM-as-judge (1–10, temp 0), lexicon metrics in % of word tokens
(empathy / creativity / tone sensitivity). Results live in
`data/results_base.csv`, `data/results_ft.csv`, `data/llm_eval_cache.json`.

| # | Experiment | Setup | Status / outcome |
|---|---|---|---|
| 1 | Dataset & splits | Excel export merged into QA pairs; grouped train/valid/test split (430 / 41 / 40 answers) | done |
| 2 | Lexicon reference levels | empathy / creativity / tone sensitivity on expert answers of each split (`data/lexicon_dataset_metrics.json`) | done |
| 3 | Baseline grid v1 | Kimi-K2.6 x {zero_shot, with_expert_context}, temp 0, judge 1–5 scale | done; later re-scored |
| 4 | Fine-tuning attempt 1 | gpt-4o-mini-2024-07-18, 1 epoch, Azure Foundry | cancelled while queued (no training, $0) |
| 5 | Fine-tuning attempt 2 | same job resubmitted | succeeded — 751k trained tokens (~$2.25); evaluated zero-shot temp 0 (deployment id truncated `-edthub` → `-edt`, handled via alias map) |
| 6 | Study narrowed to FT-capable models | `MODELS=["gpt-4o-mini"]` (Kimi/gpt-5 removed); judge rescaled to 1–10; lexicon vocabularies cleaned (unique words, ≥3 letters: 9,005 / 149 / 14,152); gpt-4o-mini baseline both conditions | done |
| 7 | Temperature sweep | gpt-4o-mini x {zero_shot, with_expert_context} x {0, 0.5, 1.0}; fine-tuned model at temp 0 | baseline done; ft at 0.5/1.0 pending (ft deployment deleted — re-deploy to finish) |

Key findings so far:

- Fine-tuning raises expert-wording overlap (ROUGE-L 0.085 → 0.149 zero-shot) but the
  judge scores quality lower (5.25 → 3.5 / 10): it mimics expert style, loses depth.
- Temperature has little effect on ROUGE; judge scores are stable (5.25–6.5);
  temp 0.5 zero-shot scored best on the judge (6.5).
