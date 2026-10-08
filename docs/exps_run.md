# Experiments run (in order)

Eval set: 4 held-out questions (valid+test). Metrics: ROUGE-1/2/L vs expert answers,
LLM-as-judge (gpt-5.6-sol, 1-10), lexicon metrics in % of word tokens
(empathy / creativity / tone sensitivity). Generated from the notebook's experiment
tracker (single source of truth). Results: `data/results_base.csv`, `data/results_ft.csv`,
`data/llm_eval_cache.json`.

| # | Experiment | Setup | Status |
|---|---|---|---|
| 1 | Dataset & splits | Excel export -> QA pairs; grouped train/valid/test split (430/41/40 answers) | done |
| 2 | Lexicon reference levels | empathy/creativity/tone sensitivity on expert answers per split | done |
| 3 | Baseline grid v1 | Kimi-K2.6 x {zero_shot, with_expert_context}, temp 0, judge 1-5 | superseded (Kimi dropped, judge rescaled) |
| 4 | Fine-tuning attempt 1 | gpt-4o-mini-2024-07-18, 1 epoch, Azure Foundry | cancelled while queued ($0) |
| 5 | Fine-tuning attempt 2 | same job resubmitted | succeeded: 751k trained tokens (~$2.25); evaluated at temp 0 |
| 6 | Study narrowed to FT-capable model | MODELS=[gpt-4o-mini]; judge 1-10; lexicons cleaned (unique words, >=3 letters) | done |
| 7 | Temperature sweep | gpt-4o-mini x {zero_shot, with_expert_context} x {0, 0.5, 1.0} | done (ft v1 temp rows superseded by fine-tune v2) |
| 8 | Judge switched to gpt-5.6-sol | all cached generations re-scored by gpt-5.6-sol | done |
| 9 | Fine-tune v2 | gpt-4o-mini-2024-07-18, 1 epoch, all 411 train answers (votes ignored); re-run to get a deployable model after the old ft deployment was deleted | done: evaluated both conditions at temps 0/0.5/1 |

Key findings:

- Fine-tuning raises expert-wording overlap (ROUGE-L 0.085 -> 0.229 zero-shot temp 0) but judges score quality lower (7.5 -> 4.5/10): the expert/community style is mimicked, depth is lost (legal grounding 5.25 -> 1.5).
- Likely cause: the 411 training answers are mostly short, informal forum posts, so the model imitates ETD-HUB commenter style rather than producing structured, legally-grounded advisory reports.
- Expert context helps the base model but hurts the fine-tuned model (overall 2.75-4.0 with ctx vs 4.5-5.25 zero-shot): the eval prompt wording differs from the training prompt format, pushing the model off its trained distribution.
- ROUGE is essentially temperature-insensitive; judge scores stay within a narrow band across temps 0-1.
- Caveats: only 4 eval questions (noisy, cf. the ft t=0.5 empathy outlier), 1 epoch, and the judge may favour long structured answers.
