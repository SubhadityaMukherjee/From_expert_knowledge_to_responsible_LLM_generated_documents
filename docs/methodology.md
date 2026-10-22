# Methodology — the `merge_etd_hub` notebook

This document describes the complete methodology implemented in
[`notebooks/merge_etd_hub.ipynb`](../notebooks/merge_etd_hub.ipynb): how the ETD Hub export becomes
QA training data, how models are generated and scored, and how the fine-tuning arms of the study are
built and evaluated. The experiment history and headline numbers live in
[`exps_run.md`](exps_run.md); the question-by-question reading of the scores lives in
[`qualitative_analysis.md`](qualitative_analysis.md). Run the notebook with
`uv run --with jupyter jupyter lab notebooks/merge_etd_hub.ipynb`.

## Study design at a glance

The study asks whether LLM answers to expert ethics questions improve when they are given access to
EDT-HUB expert material — as prompt context, as in-context exemplars, or through supervised
fine-tuning — compared against a base model answering the same held-out questions cold.

```
Excel export (Themes ← Questions ← Answers ← Votes)
        │  merge + aggregate votes → QA pairs
        ▼
train / valid / test split, grouped by question ──→ lexicon reference levels per split
        │                                                  │
        ▼                                                  ▼
evaluation grid:  models × prompt conditions × temperatures × held-out questions
        │  scored with ROUGE-1/2/L, LLM-as-judge (5 rubric criteria), lexicon metrics
        ▼
fine-tuning v2 (direct SFT) ── and ── fine-tuning v3 (construction-first SFT)
        │                                        │
        ▼                                        ▼
same grid re-run on fine-tuned models (+ training-format conditions, + plan-then-post protocol)
```

Everything is configured once in the study-configuration cell and reused everywhere, so baseline and
fine-tuned results stay comparable:

| Setting                        | Value                                                                                        |
| ------------------------------ | -------------------------------------------------------------------------------------------- |
| Base / evaluated model         | `gpt-4o-mini` (only FT-capable OpenAI bases kept; Kimi/gpt-5 dropped for a clean comparison) |
| LLM-as-judge                   | `gpt-5.6-sol` (reasoning model — always run at its default temperature)                      |
| Fine-tune base                 | `gpt-4o-mini-2024-07-18` (from `AZURE_FT_MODEL` in `.env`), 1 epoch                          |
| Generation temperatures        | 0.0 / 0.5 / 1.0                                                                              |
| Prompt version / judge version | `v2` / `v2` (bumping either invalidates the corresponding cache layer)                       |
| In-context exemplars           | `QA_CONTEXT_K = 3` pairs, answers of ≥ `QA_CONTEXT_MIN_WORDS = 15` words                     |

## 1) Data preparation

### 1.1 Merging the export

The source is a four-sheet Excel export of the EDT-HUB platform
(`data/etd_hub_export_20261006_101923.xlsx`): **Themes** (14 rows), **Questions** (26),
**Answers** (511) and **Votes** (62). The sheets are left-joined on their ids into one dataframe:

```
Themes (theme_id) ← Questions (theme_id, question_id) ← Answers (question_id, answer_id) ← Votes (answer_id, vote_id)
```

Column names are normalised to snake_case and prefixed per sheet (`theme_`, `question_`, `answer_`,
`vote_`) so same-named fields (`Created At`, `Expert ID`, `Views`) do not collide; join-key columns
stay unprefixed. Before merging, the uniqueness of each sheet's id column is asserted. The left join
keeps every theme/question/answer even without votes → **537 rows × 28 columns**; sanity checks
confirm every vote row of the Votes sheet appears exactly once and no vote is duplicated.

### 1.2 QA pairs

The vote-duplicated merge is collapsed into one row per answer (**511 answers across 24 questions**;
2 questions have no answers): vote columns are dropped and re-attached as aggregates per `answer_id` —
`vote_score` (sum of vote values) and `vote_count` — filled with 0 for unvoted answers. `vote_score`
serves as the community-quality signal used everywhere downstream (reference ranking, exemplar and
fine-tune selection).

### 1.3 Split

QA pairs are split **grouped by `question_id`** (fractions 0.1 valid / 0.1 test, seed 42) so all
answers to one question land in one split — no question leakage between training and evaluation. A
partition assertion checks the three splits exactly reproduce the QA dataframe. Splits are written as
JSONL:

| split | answers | questions | file                      |
| ----- | ------- | --------- | ------------------------- |
| train | 430     | 20        | `data/etd_qa_train.jsonl` |
| valid | 41      | 2         | `data/etd_qa_valid.jsonl` |
| test  | 40      | 2         | `data/etd_qa_test.jsonl`  |

## 2) Azure connection

A single `OpenAI` client (from the gitignored `.env`: `AZURE_OPENAI_ENDPOINT`,
`AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`) is shared by every LLM call: the eval grid, the
judge, the rationale generation and the fine-tuning API. A one-shot chat smoke test verifies the
endpoint serves the default deployment (`Kimi-K2.6`). Before each grid run, `check_deployments`
probes every configured model for a working chat deployment; missing ones are skipped with a warning
rather than crashing the run. Long fine-tuned model ids are mapped to their Azure deployment names
through `DEPLOYMENT_ALIASES` (Azure truncates the `-edthub` suffix to `-edt`).

## 3) Lexicon metrics: empathy, creativity, tone sensitivity

A local match-making scorer (`lexicons/lexicon_metrics.py`, no lexicon packages) parses three raw
vocabulary files from `data/lexicons/` and scores a text as the **percentage of its word tokens found
in each vocabulary**:

| metric             | vocabulary (source)                          | parsing rule                                                       | vocab size |
| ------------------ | -------------------------------------------- | ------------------------------------------------------------------ | ---------- |
| `empathy`          | Empathy Lexicon, Whiteley (Kaggle)           | column 1 of the `word,rating` CSV; punctuation-only tokens dropped | 9,005      |
| `creativity`       | Creative Writing Vocabulary (scribd)         | the word immediately after each `N)` marker; definitions ignored   | 149        |
| `tone_sensitivity` | NRC Emotion Lexicon v0.92, Mohammad & Turney | column 1 of the tab-separated word-level file                      | 14,152     |

Preprocessing: words are lowercased, diacritics folded (`naïve → naive`), entries shorter than 3
letters dropped. Scoring: tokens of the text (regex `[a-z']+`, length > 1) are matched
frequency-weighted — a vocabulary word occurring k times counts k times — with simple plural
variants folded in ("concerns" also matches "concern"). These are **deterministic word counts**; no
LLM is involved (the LLM judge only produces the rubric columns of the results tables).

Applied to the expert answers of each split, they give the reference level that generations are
compared against (cached in `data/lexicon_dataset_metrics.json`, keyed by a SHA-256 of the split's
texts):

| split | n_answers | empathy | creativity | tone_sensitivity |
| ----- | --------- | ------- | ---------- | ---------------- |
| train | 430       | 69.65   | 0.07       | 39.29            |
| valid | 41        | 77.50   | 0.00       | 22.48            |
| test  | 40        | 68.90   | 0.08       | 31.16            |

## 4) Evaluation framework

### 4.1 Eval tasks and references

The evaluation set is the **4 held-out questions** of the valid + test splits. Each task carries the
question (title + body), its theme, and up to **5 expert reference answers ranked by `vote_score`**
(top community-endorsed answers first).

### 4.2 Prompt conditions

Every condition shares the same task context — `ETD_HUB_CONTEXT`, which tells the model it is a
member of EDT-HUB and that answers are substantive but conversational forum posts, not formal
reports — and differs in what extra material is attached. The user message always carries the full
question body.

| condition                     | what is added on top of the forum-post context                                                                                              |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `zero_shot`                   | nothing                                                                                                                                     |
| `with_expert_context`         | the expert-curated case study (theme description)                                                                                           |
| `with_qa_context`             | 3 retrieved train Q/A pairs as examples of how the community answers (in-context, no fine-tuning)                                           |
| `with_expert_and_qa_context`  | case study + example Q/A pairs                                                                                                              |
| `with_style_guide`            | the explicit answer-construction guide (engage → link → ground → position)                                                                  |
| `with_style_guide_and_expert` | construction guide + case study                                                                                                             |
| `legacy_trained_format`       | (fine-tuned models only) the exact system prompt the v2 fine-tune saw in training — a prompt-match control                                  |
| `plan_then_post`              | two-turn protocol mirroring v3 training: question → model drafts its construction plan → "Write your forum post." → only the post is scored |

The construction guide (`ANSWER_CONSTRUCTION_GUIDE`) spells out how experienced members build an
answer: **engage** (address what the question actually asks, including premises) → **link** (connect
to the case study and adjacent laws/frameworks, e.g. EU AI Act, GDPR) → **ground** (concrete,
case-specific specifics over generic lists) → **position** (take a reasoned stance), keeping the
first-person, collegial voice of a forum post.

### 4.3 Retrieval of in-context exemplars

For `with_qa_context*` conditions, exemplars are retrieved from the train split: same-theme pairs get
a 2× weight plus the Jaccard similarity of question content tokens (lower-cased, stopwords removed);
ties break by vote score, then answer length. Platform test posts (title matching `\btest\b`) and
answers shorter than 15 words are never picked; at most one answer per question is returned (top 3
overall). Exemplars are rendered with instructions to study how the answers are constructed, not to
copy their wording.

### 4.4 Metrics

Each generated answer is scored with three complementary families:

- **ROUGE-1/2/L** (F1, `rouge-score`, stemmer on) against the task's expert references —
  multi-reference scoring when several references exist.
- **LLM-as-judge** (`gpt-5.6-sol`, default temperature, JSON-only output, parsed tolerantly): five
  dimensions scored 1–10 against the expert references — `ethical_grounding`, `legal_grounding`,
  `specificity`, `communication_style`, `overall`. The judge rubric frames both candidate and
  references as forum posts: length, headings and report-style formatting are not rewarded per se,
  conversational tone is not penalised. References are clipped to 2,000 chars each.
- **Lexicon metrics** (empathy / creativity / tone sensitivity, in %) as defined in section 3.

### 4.5 Grid execution and aggregation

`run_grid` enumerates models × conditions × temperatures × tasks and executes them concurrently
(`ThreadPoolExecutor`, 6 workers). Per-job pipeline: generate (or reuse cache) → lexicon scores →
ROUGE vs references → judge (re-run only when the rubric version changed). Results are aggregated as
**mean metrics per (model, condition, temperature)** and saved as CSV with model/condition
description columns: `data/results_base.csv`, `data/results_ft.csv`, `data/results_ft3.csv`,
`data/results_plan_then_post.csv`.

### 4.6 Caching and versioning

All generations and scores are cached in `data/llm_eval_cache.json` (336 entries at the time of
writing), keyed by a SHA-256 of
`model | condition | temperature | PROMPT_VERSION | question_id | question_body` — re-runs never
re-bill unchanged work. Versioning is two-layered: bumping `PROMPT_VERSION` invalidates cached
_generations_ (prompt wording changed), while bumping `JUDGE_VERSION` keeps generations but forces a
re-_score_ (rubric changed). Lexicon and ROUGE scores are cached with each entry; the dataset-level
lexicon table has its own cache keyed by the split's text hash.

## 5) Fine-tuning

### 5.1 v2 — direct SFT on answers (style-mimicry baseline)

The train and valid splits are converted to OpenAI chat-format records
(`data/ft_train.jsonl` / `data/ft_valid.jsonl`): system = the case study (theme name +
description), user = question title + body, assistant = the expert answer. With
`MIN_VOTE_SCORE = 0`, all answers are kept — **411 train / 37 valid records** (a
vote-filtered variant at `MIN_VOTE_SCORE = 1` is a toggle). Jobs are submitted through the Azure
AI Foundry fine-tuning API (`gpt-4o-mini-2024-07-18`, 1 epoch, suffix `edthub`): files are uploaded
and awaited asynchronously, job ids are persisted to `data/ft_jobs.json` so nothing is ever
re-submitted or re-uploaded on re-runs, and jobs are polled to completion (with retries on transient
connection errors; up to 240 min). The finished model is deployed under its `-edt` alias and run
through the same grid, plus `legacy_trained_format` so the exact training-time prompt format stays
measurable. Results append to the baseline table and are saved to `data/results_ft.csv`.

### 5.2 v3 — learn answer construction, not style

v2 collapsed into one-line forum pastiche (trained on mostly short answers with a bare
question → answer mapping), so v3 changes what the model is asked to _do_ with each example:

1. **Filtered + capped data** (`select_ft3_answers`): drop platform test posts and answers under
   15 words; keep at most 3 answers per question ranked by vote score then length; deduplicate by
   exact text → **50 train / 5 valid answers**.
2. **Style-guide system prompt in training**: the training system prompt is the same
   `ETD_HUB_CONTEXT + ANSWER_CONSTRUCTION_GUIDE + case study` used by the `with_style_guide*` eval
   conditions, so train and eval prompts align.
3. **Rationale turn before the answer**: each record gets an extra (user → assistant) turn pair —
   a short construction plan generated by the base model at temperature 0 (what the question really
   asks, which case-study issues it connects to, which adjacent laws/frameworks to bring in, what
   position to take; 5–8 lines, explicitly not a draft of the post), then
   "Write your forum post." → the expert answer. Rationales are generated once, cached by
   `answer_id` in `data/ft3_rationales.json`, and written into **five-message chat records**
   (`data/ft3_train.jsonl` / `ft3_valid.jsonl`).

The job (suffix `edthub3`, 1 epoch, ids in `data/ft3_jobs.json`, separate store so the v2 history
survives) is submitted through the same machinery, deployed as `…-edt`, and evaluated on all
conditions → `data/results_ft3.csv`.

### 5.3 Plan-then-post protocol

Because v3 internalised the scaffold so literally that a single-turn guide prompt makes it emit the
plan instead of the post, `plan_then_post` evaluates every model (base, v2, v3) the way v3 was
trained: question → the model's own construction plan → "Write your forum post." → only the post is
scored. Results go to `data/results_plan_then_post.csv`.

## 6) Qualitative review

`show_question_review` prints, per held-out question: the question, its top expert references, and
every generated answer with its judge sub-scores and ROUGE-L, restricted to entries generated under
the current prompt/judge version. The written analysis of these side-by-sides is
[`qualitative_analysis.md`](qualitative_analysis.md).

## 7) Experiment tracking

The notebook keeps `EXPERIMENTS` (15 experiments with setup and status) and `FINDINGS` lists as the
single source of truth and regenerates [`exps_run.md`](exps_run.md) from them. Headline findings:
in-context QA pairs are the best condition for both base and fine-tuned v2 models; the explicit
construction guide lifts legal grounding (6.9–7.0 vs 5.4–6.1 zero-shot); v2 stays verdict-only
(legal 1.25–2.3) with ROUGE anti-correlating with quality; v3 fixes the collapse (zero_shot 6.33
overall / 4.75 legal) while ROUGE returns to base-like levels; `plan_then_post` is the best condition
in the study for the base model (7.83 overall / 6.75 legal).

## Limitations

- Only **4 held-out questions** — all score comparisons are noisy.
- Fine-tunes ran a single epoch; v3 was trained on only 50 scaffolded records.
- v3's rationale turns were generated by the base model itself (self-distillation bias risk).
- The `communication_style` judge criterion is saturated (8–9) for all models and does not
  discriminate; on threads whose references are acknowledgements, the judge's `overall` tracks the
  references' engagement level and sub-scores should be read instead.

## Artifacts produced by the notebook

| file                                                                             | content                                                          |
| -------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `data/etd_qa_{train,valid,test}.jsonl`                                           | QA splits (grouped by question)                                  |
| `data/lexicon_dataset_metrics.json`                                              | per-split expert-answer lexicon reference levels                 |
| `data/llm_eval_cache.json`                                                       | all generations + ROUGE/judge/lexicon scores (versioned cache)   |
| `data/results_base.csv`                                                          | baseline grid (base model × conditions × temperatures)           |
| `data/results_ft.csv`                                                            | fine-tune v2 grid (+ `legacy_trained_format`)                    |
| `data/results_ft3.csv`                                                           | fine-tune v3 grid (+ `legacy_trained_format`)                    |
| `data/results_plan_then_post.csv`                                                | two-turn protocol on base, v2, v3                                |
| `data/ft_{train,valid}.jsonl`, `data/ft_jobs.json`                               | v2 SFT datasets and job ids                                      |
| `data/ft3_{train,valid}.jsonl`, `data/ft3_jobs.json`, `data/ft3_rationales.json` | v3 SFT datasets, job ids, cached rationale turns                 |
| `docs/exps_run.md`                                                               | rendered experiment log + findings (regenerated by the notebook) |
