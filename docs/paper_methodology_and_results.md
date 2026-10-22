# Methodology and Results (paper draft)

> Draft of the Methodology and Results sections in conference-paper register (NeurIPS/ICML house
> style, Markdown). Section numbers assume a preceding Introduction (§1) and Related Work (§2);
> tables are numbered sequentially. All numbers are computed from the artifacts in `data/`
> (`results_base.csv`, `results_ft.csv`, `results_ft3.csv`, `results_plan_then_post.csv`),
> aggregated as means over the three generation temperatures unless stated otherwise.

---

## 3 Methodology

### 3.1 Study overview and research questions

We study whether large language model (LLM) answers to expert ethics questions
improve when the model is given access to expert-curated community material —
as prompt context, as retrieved in-context exemplars, or through supervised
fine-tuning (SFT) — relative to the same base model answering identical
held-out questions without any such access. The expert material originates from
EDT-HUB, a moderated platform on which domain experts discuss the ethics of
technology deployment: each of 14 themes (case studies) hosts question threads,
and members post answers that the community endorses through votes. The
platform therefore provides, for each question, both a set of expert-written
reference answers and a community-quality signal (the aggregate vote score)
with which to rank them.

Our evaluation is a factorial grid over three model arms (the base model and
two fine-tuned variants), seven prompt conditions, three generation
temperatures, and four held-out questions, extended with a two-turn
_plan-then-post_ protocol evaluated on all three arms. The design
operationalises three research questions:

- **RQ1 (knowledge access).** Does attaching expert-curated material — a case
  study, retrieved community question–answer (QA) exemplars, or both — improve
  the quality of generated answers over a zero-shot forum-post baseline?
- **RQ2 (knowledge internalisation).** Can supervised fine-tuning on the
  community's own answers substitute for prompt-time access, and what failure
  modes arise when it is trained naively?
- **RQ3 (target of imitation).** When fine-tuning, is it better to train the
  model to imitate the _surface form_ of expert answers (direct SFT) or their
  _construction process_ (an explicit scaffold: engage → link → ground →
  position), the latter realised both as a training-time rationale turn and as an
  inference-time two-turn protocol?

### 3.2 Data

**Source.** The dataset is a four-sheet export of the EDT-HUB platform (October 2026) comprising **14 themes**, **26 questions**, **511 answers**, and **62
votes**. Sheets are joined left on their identifiers (theme → question → answer
→ vote), with per-sheet column prefixes to avoid name collisions. Collapsing
the vote-duplicated join yields one row per answer (511 answers across the 24
questions that have at least one answer; 2 questions are unanswered and drop
out). For each answer we aggregate its votes into a `vote_score` (sum of vote
values; 0 for unvoted answers) and `vote_count`. The vote score is the
community-quality signal used throughout: to rank reference answers at
evaluation time and to select both in-context exemplars and fine-tuning
records.

**Split.** We split QA pairs into train/validation/test **grouped by question**
(fractions 0.1/0.1, seed 42), so that every answer to a given question lands in
exactly one split. Grouping prevents the most damaging leakage in this domain:
a model being evaluated on a question whose thread it saw, possibly verbatim,
during fine-tuning. A partition assertion verifies that the three splits
exactly reproduce the QA dataframe. The resulting splits are:

| split | answers | questions |
| ----- | ------- | --------- |
| train | 430     | 20        |
| valid | 41      | 2         |
| test  | 40      | 2         |

**Evaluation set.** The evaluation set is the union of the validation and test
splits: **4 held-out questions** (81 expert answers). The four questions span
algorithmic fairness of a proprietary recidivism-prediction system (COMPAS),
source-sharing in content-moderation governance, and two threads on biometric
data captured by an in-vehicle driver-monitoring application (IRIS) — the
latter covering non-driver consent and the legal sufficiency of standard
documentation. Each evaluation task carries the question (title and body), its
theme, and up to **5 expert reference answers ranked by vote score** (the
community-endorsed answers first), which serve as references for both overlap
metrics and the LLM judge.

We emphasise the unit of analysis: the eval set contains 4 _questions_, not 81
— each generation task is one question, and every score is a per-question
measurement against that question's expert references. This is the study's
principal statistical limitation (§3.8).

### 3.3 Models

All generation uses **`gpt-4o-mini`**; both fine-tunes use its pinned snapshot
`gpt-4o-mini-2024-07-18`. We restrict the study to a single fine-tunable base
so that base, prompting, and fine-tuning arms remain exactly comparable (an
earlier pilot included a second generator and was superseded for this reason).
Scoring uses a separate reasoning model, **`gpt-5.6-sol`**, as LLM-as-judge
(§3.6). All models are served through a single Azure OpenAI endpoint;
fine-tuning jobs are submitted through the Azure AI Foundry fine-tuning API.

### 3.4 Prompt conditions

Every generation condition shares a common _task context_: the model is told it
is a member of EDT-HUB and that answers are substantive but conversational
forum posts — not formal reports. The user message always carries the full
question (title and body). Conditions differ only in what additional material
is attached to the system prompt:

| condition                     | additional material                                                                                                         |
| ----------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `zero_shot`                   | none (task context only)                                                                                                    |
| `with_expert_context`         | the expert-curated case study (theme description)                                                                           |
| `with_qa_context`             | 3 retrieved train QA pairs as examples of how the community answers                                                         |
| `with_expert_and_qa_context`  | case study + retrieved QA pairs                                                                                             |
| `with_style_guide`            | the explicit answer-construction guide (engage → link → ground → position)                                                  |
| `with_style_guide_and_expert` | construction guide + case study                                                                                             |
| `legacy_trained_format`       | (fine-tuned models only) the exact system prompt used at v2 training time — a prompt-match control                          |
| `plan_then_post`              | two-turn protocol (§3.7): question → model drafts its construction plan → "Write your forum post."; only the post is scored |

The **construction guide** operationalises how experienced members build an
answer: _engage_ (address what the question actually asks, including its
premises), _link_ (connect to the case study and adjacent legal/regulatory
frameworks, e.g. the EU AI Act or GDPR), _ground_ (concrete, case-specific
detail over generic lists), and _position_ (take a reasoned stance), while
keeping the first-person, collegial register of a forum post.

**Exemplar retrieval.** For `with_qa_context*` conditions, exemplars are
retrieved from the train split only. Candidate scoring combines a 2× weight for
same-theme pairs with the Jaccard similarity of question content tokens
(lower-cased, stop words removed); ties break by vote score, then answer
length. Platform test posts (title matching `test`) and answers shorter than 15
words are never eligible; at most one answer per question is returned, and the
top 3 overall are included. Exemplars are rendered with an explicit instruction
to study how the answers are _constructed_, not to copy their wording.

### 3.5 Fine-tuning arms

**v2 — direct SFT (style-mimicry).** Train and validation splits are converted
to chat-format records: system = the case study (theme name and description),
user = question title and body, assistant = the expert answer. All answers with
non-empty text are kept (no vote filtering; median answer length is 26 words),
giving **411 train / 37 validation records**. The model is fine-tuned for **1
epoch** through the Azure AI Foundry API (751k trained tokens, ≈US$2.25), and
deployed under an alias for evaluation. This arm is deliberately naive: it is
the baseline that imitates what expert answers _look like_.

**v3 — construction-first SFT.** The v2 arm proved to collapse into one-line
verdicts (§4.3), so v3 changes what the model is asked to _do_ with each
example, in three ways:

1. _Filtered and capped data._ Platform test posts and answers under 15 words
   are dropped; at most 3 answers per question are kept, ranked by vote score
   then length; exact-text duplicates are removed — yielding **50 train / 5
   validation answers** (19 train questions).
2. _Style-guide system prompt in training._ The training system prompt is the
   same task-context + construction-guide + case-study prompt used by the
   `with_style_guide*` evaluation conditions, aligning train-time and eval-time
   prompts.
3. _Rationale turn before the answer._ Each record gains an extra
   user→assistant turn pair: a short construction plan (5–8 lines: what the
   question really asks; which case-study issues it connects to; which adjacent
   laws or frameworks to bring in; what position to take — explicitly not a draft
   of the post), generated once by the _base_ model at temperature 0 and cached by
   answer id, followed by "Write your forum post." and the expert answer. Records
   are thus five-message multi-turn chats.

The v3 job (1 epoch, 120,878 trained tokens) is submitted through the same
machinery and evaluated on all conditions. We note the self-distillation risk:
rationale turns are model-generated, not expert-authored (§3.8).

### 3.6 Metrics

Each generated answer is scored with three complementary metric families.

**Overlap.** ROUGE-1/2/L (F1, Porter stemmer enabled) against the task's expert
references, using multi-reference scoring when several references exist. On
community threads this measures lexical overlap with the top-voted expert
answers — surface similarity, not correctness.

**LLM-as-judge.** A reasoning model (`gpt-5.6-sol`, deterministic settings,
JSON-constrained output) scores five dimensions on a 1–10 scale _relative to
the expert references_: `ethical_grounding`, `legal_grounding`, `specificity`,
`communication_style`, and `overall`. The rubric frames both candidate and
references as forum posts: length, headings, and report-style formatting are
not rewarded per se, and conversational tone is not penalised. References are
clipped to 2,000 characters each. Judge and rubric are versioned; reported
scores all use judge version 2.

**Lexicon metrics.** Three deterministic word-count measures, scored as the
percentage of a text's word tokens found in each vocabulary: _empathy_ (Empathy
Lexicon; 9,005 entries), _creativity_ (Creative Writing Vocabulary; 149
entries), and _tone sensitivity_ (NRC Emotion Lexicon v0.92; 14,152 entries).
Tokens are lowercased with diacritics folded; simple plural variants are folded
in. No LLM is involved. Applied to the expert answers of each split, they
provide the reference levels that generated answers are compared against:

| split | n   | empathy | creativity | tone sensitivity |
| ----- | --- | ------- | ---------- | ---------------- |
| train | 430 | 69.65   | 0.07       | 39.29            |
| valid | 41  | 77.50   | 0.00       | 22.48            |
| test  | 40  | 68.90   | 0.08       | 31.16            |

**Aggregation.** The grid enumerates model × condition × temperature ×
question; per-job pipeline is generate → lexicon scores → ROUGE → judge. We
report the mean over the 4 questions for every (model, condition, temperature)
cell, and — unless stated otherwise — the mean over the three temperatures
(0.0/0.5/1.0) as the headline number. Under the final prompt and judge versions
this covers **276 scored generations**: 72 base (6 conditions), 84 per
fine-tuned arm (7 conditions), and 36 plan-then-post (3 models × 3 temperatures
× 4 questions).

### 3.7 Plan-then-post protocol

Because v3 internalised its training scaffold so literally that a single-turn
prompt containing the construction guide makes it emit the _plan_ instead of
the post (§4.5), we additionally evaluate every arm under the two-turn protocol
that mirrors v3's training turns: the model first drafts its construction plan
for the question, receives "Write your forum post.", and only the post is
scored. For models that were _not_ trained on this pattern the plan functions
as inference-time chain-of-thought; for v3 it is a train/eval match.

### 3.8 Reproducibility, versioning, and threats to validity

**Reproducibility.** All generations and scores are cached in a
content-addressed store keyed by a hash of (model, condition, temperature,
prompt version, question). Versioning is two-layered: bumping the prompt
version invalidates cached _generations_, while bumping the judge version keeps
generations but forces re-_scoring_ — the reported grid therefore reflects
exactly one prompt version (v2) and one judge version (v2). Splits, fine-tuning
datasets, job ids, per-split lexicon levels, and results tables are persisted
as artifacts; the experiment log is regenerated from an in-notebook single
source of truth.

**Threats to validity.** (i) _Sample size._ Four held-out questions make every
comparison noisy; we treat differences within roughly half a judge point as
indistinguishable and avoid significance claims throughout. (ii) _Judge
reliability._ A single judge model scores all dimensions; its `overall` is
anchored to the references and can decouple from sub-scores on threads whose
references are content-free acknowledgements, and `communication_style` is
near-saturated (8–9) for every arm (§4.7). (iii) _Self-distillation._ v3's
rationale turns were generated by the base model itself. (iv) _Single seed,
single epoch._ Both fine-tunes ran one epoch on small data by design (budget
and data constraints); we do not claim variance-optimal training. (v) _Metric
validity._ ROUGE rewards lexical mimicry, which §4.4 shows anti-correlates with
judged quality after naive SFT — we therefore read it as a surface-similarity
diagnostic, not a quality measure.

---

## 4 Results

Unless stated otherwise, numbers are judge scores (1–10) and ROUGE-L F1,
averaged over the 4 held-out questions and the 3 generation temperatures. Table
1 reports the single-turn grid; Table 2 the plan-then-post protocol; Table 3
the lexicon metrics against expert reference levels.

**Model labels used in all three tables.** _base_ = `gpt-4o-mini`, no
fine-tuning. _v2_ = the **direct SFT (style-mimicry)** fine-tune of §3.5 — all
411 raw train answers, case-study system prompt, answer only. _v3_ = the
**construction-first SFT** fine-tune of §3.5 — 50 filtered answers, style-guide
system prompt, generated rationale turn. Both fine-tunes start from
`gpt-4o-mini-2024-07-18`. Condition identifiers are those defined in §3.4
(`legacy_trained_format` = the exact system prompt used at v2 training time,
a prompt-match control). Prose in §4 refers to the arms as the base model, v2,
and v3.

**Table 1 — Single-turn grid.** Judge scores and ROUGE-L per model and
condition (mean over temperatures; each cell averages 12 generations).

| model                       | condition                   | overall  | ethical | legal    | specificity | comm. style | ROUGE-L |
| --------------------------- | --------------------------- | -------- | ------- | -------- | ----------- | ----------- | ------- |
| base (no fine-tuning)       | zero_shot                   | 7.33     | 7.83    | 6.08     | 6.67        | 8.58        | 0.102   |
| base (no fine-tuning)       | with_expert_context         | 7.42     | 8.00    | 5.42     | 7.25        | 8.58        | 0.100   |
| base (no fine-tuning)       | with_qa_context             | **7.75** | 8.00    | 6.67     | 7.00        | 8.58        | 0.103   |
| base (no fine-tuning)       | with_expert_and_qa_context  | 7.58     | 8.00    | 5.83     | 7.50        | 8.50        | 0.097   |
| base (no fine-tuning)       | with_style_guide            | 7.67     | 8.08    | **6.92** | 7.17        | 8.67        | 0.097   |
| base (no fine-tuning)       | with_style_guide_and_expert | 7.67     | 8.17    | 6.67     | 7.50        | 8.58        | 0.095   |
| v2 (direct SFT)             | zero_shot                   | 3.83     | 3.50    | 1.75     | 3.50        | 6.08        | 0.155   |
| v2 (direct SFT)             | legacy_trained_format       | 3.25     | 2.08    | 1.25     | 2.17        | 5.58        | 0.209   |
| v2 (direct SFT)             | with_expert_context         | 3.25     | 3.58    | 1.58     | 2.75        | 5.83        | 0.112   |
| v2 (direct SFT)             | with_qa_context             | 4.08     | 4.33    | 2.42     | 3.83        | 5.83        | 0.123   |
| v2 (direct SFT)             | with_expert_and_qa_context  | **5.50** | 5.83    | 3.42     | 5.00        | 7.33        | 0.145   |
| v2 (direct SFT)             | with_style_guide            | 4.17     | 4.50    | 2.17     | 3.58        | 6.33        | 0.131   |
| v2 (direct SFT)             | with_style_guide_and_expert | 4.17     | 3.33    | 1.67     | 3.33        | 6.42        | 0.140   |
| v3 (construction-first SFT) | zero_shot                   | 6.33     | 6.67    | 4.75     | 5.50        | 7.92        | 0.101   |
| v3 (construction-first SFT) | legacy_trained_format       | **6.67** | 7.08    | 4.58     | 6.08        | 7.92        | 0.103   |
| v3 (construction-first SFT) | with_expert_context         | 6.50     | 6.83    | 4.33     | 5.58        | 7.92        | 0.113   |
| v3 (construction-first SFT) | with_qa_context             | 5.25     | 5.58    | 3.00     | 4.58        | 7.00        | 0.137   |
| v3 (construction-first SFT) | with_expert_and_qa_context  | 5.83     | 6.00    | 4.00     | 5.50        | 7.42        | 0.110   |
| v3 (construction-first SFT) | with_style_guide            | 3.50     | 4.75    | 3.42     | 3.25        | 4.42        | 0.111   |
| v3 (construction-first SFT) | with_style_guide_and_expert | 4.33     | 5.50    | 3.42     | 4.75        | 5.17        | 0.120   |

**Table 2 — Plan-then-post protocol** (two turns; only the post is scored).

| model                       | overall  | ethical | legal    | specificity | comm. style | ROUGE-L |
| --------------------------- | -------- | ------- | -------- | ----------- | ----------- | ------- |
| base (no fine-tuning)       | **7.83** | 8.42    | **6.75** | 7.75        | 8.83        | 0.101   |
| v2 (direct SFT)             | 4.17     | 4.50    | 1.75     | 3.83        | 6.42        | 0.127   |
| v3 (construction-first SFT) | 5.08     | 5.83    | 3.00     | 5.42        | 6.58        | 0.138   |

### 4.1 The base model is a strong forum answerer; retrieval helps, case-study

paraphrase does not (RQ1)

Cold, the base model averages 7.33 overall / 6.08 legal under the forum-post
framing. Its default essay structure (numbered considerations plus a
conclusion) maps naturally onto the rubric, so ethical grounding (7.83) and
communication style (8.58) start near ceiling; the discriminating dimension is
legal grounding (6.08 zero-shot on average): on questions that do not supply
their own legal anchors the model hedges ("regulations may require…") rather
than naming instruments — legal 3 on the COMPAS question zero-shot.

Attaching **retrieved QA exemplars is the best single-turn condition for the
base model** (7.75 overall / 6.67 legal, vs 7.33/6.08 zero-shot). Qualitatively
the gain is exactly the intended one: exemplars supply named instruments. On
the COMPAS fairness question the exemplars push the model to cite the EU AI
Act, lifting legal grounding from 3 to 5 over zero-shot with no case study
attached; on the biometric-data question only the exemplar condition cites GDPR
Article 6 and the EU AI Act by name, because the retrieved same-theme
neighbours are the platform's GDPR threads.

By contrast, the **expert case study alone does not help and slightly hurts
legal grounding** (5.42 vs 6.08 zero-shot): the model paraphrases the case
study back rather than reasoning past it. Combining case study and exemplars
(7.58 overall / 5.83 legal) is no better than exemplars alone — the case study
contributes nothing on top of good exemplars and again drags legal down.

The **explicit construction guide lifts legal grouning to 6.92** (with case
study: 6.67) from 6.08 zero-shot — a +0.8–0.9 effect from prompt text alone,
and the highest legal score of any single-turn base condition. This is direct
evidence that the engage → link → ground → position scaffold, which v3 trains
on, targets the right behaviour (§4.5).

### 4.2 Plan-then-post is the strongest inference-time technique for the base

model

Drafting a construction plan before writing costs one extra turn and yields the
**best condition in the entire study for the base model: 7.83 overall / 6.75
legal** (+0.5 overall, +0.7 legal over zero-shot; higher than every prompting
condition including QA context). The plan functions as chain-of-thought: the
post that follows engages premises, links instruments by name, and takes a
position. For an un-fine-tuned deployment this should be the default serving
mode.

### 4.3 Direct SFT collapses into verdict-only answers (RQ2)

Fine-tuning v2 on all 411 raw answers — the naive "imitate the community" arm —
is uniformly harmful. Its best condition (`with_expert_and_qa_context`, 5.50)
sits 2.25 overall points below the base model's best condition and 1.8 below
its zero-shot, and its zero-shot behaviour (3.83 overall / 1.75 legal) is a
one-line verdict: e.g. _"Yes, it can be considered fair if it is transparent,
accountable, and regularly audited for bias."_ — which also **flips the
top-voted expert position** on that thread. The mechanism is distributional:
the median training answer is 26 words, so the model learns that an answer _is_
a one-line position. All sub-scores collapse with it (legal 1.25–3.42 across
conditions), and the prompt-match control (`legacy_trained_format`, 3.25/1.25)
shows the degradation is not a train/eval prompt mismatch.

Two further failure modes are worth flagging for practitioners fine-tuning on
short forum data. First, **template-pressure hallucination**: asked to "share
some sources", v2 slot-fills the community's sources-sharing template with
fabricated citations ("González & Montalvo 2022", listed twice). Style mimicry
plus citation-shaped holes is worse than style mimicry alone — an unacceptable
failure mode for an expert-assistance tool. Second, **temperature
instability**: the standard deviation of overall across temperatures is ≤0.38
for every base condition but reaches 1.67 for v2 zero-shot (and 1.89 for v3
`with_qa_context`), i.e. the collapsed model does not just score lower, it is
less reliable at fixed settings.

### 4.4 ROUGE anti-correlates with quality after naive SFT

v2 posts the **highest ROUGE-L in the grid's single-turn conditions (0.209**,
`legacy_trained_format`, vs ≈0.10 for the base model) while posting the lowest
judge scores. The extreme case is question-by-question: on the
documentation-sufficiency question, v2 zero-shot reaches ROUGE-L 0.364 — the
highest of any generation in the study — with an overall judge score of 3, by
copying the expert answer's wording ("No—those documents can inform… not
legally sufficient…") while omitting _why_. Surface overlap with expert text is
therefore not merely uninformative here; it is a signature of the failure mode.
Reading ROUGE as "community-wording similarity" and the judge as "substance
relative to references" makes the two metrics complementary diagnostics.

### 4.5 In-context exemplars rescue the collapsed model; construction-first SFT

repairs it (RQ2, RQ3)

**Retrieval as a patch.** The same v2 model that collapses zero-shot reaches
**5.50 overall** under `with_expert_and_qa_context` (+1.7 over its zero-shot) —
retrieved exemplars steer even the style-collapsed model back to construction.
The starkest case: on the documentation-sufficiency question v2 goes from
overall 3 (zero-shot) to overall 8 with specificity 9 when given three
same-theme exemplars, producing a genuine paragraph on liability for defects of
a marketed-as-safety system. In-context QA pairs are thus the single best
condition for _both_ the base model (7.75) and v2 (5.50) — a cheap,
fine-tuning-free intervention that also mitigates fine-tuning damage.

**Construction-first SFT as a repair.** v3 — 50 filtered answers, the
style-guide system prompt, and a rationale turn, one epoch — recovers most of
the collapse: zero-shot **6.33 overall / 4.75 legal** (v2: 3.83/1.75; base:
7.33/6.08), within one point of the base model, with ROUGE-L back at the base
level (0.101 vs v2's 0.155): it no longer parrots expert wording. Its best
conditions are `legacy_trained_format` (6.67) and `with_expert_context` (6.50).
The interpretation is that v3 learned _depth-preservation plus community
register_ rather than answer-length mimicry.

### 4.6 v3 internalised the scaffold too literally, and the two-turn protocol

is bimodal

Two instructive negative results qualify §4.5. First, under `with_style_guide`
(the guide in the system prompt, single turn) v3 scores **3.50** — its worst
condition — because it emits the _construction plan_ ("1. Understanding the
Question … 4. Position or Practical Judgment") as its answer: training on
plan→post made the plan its first instinct whenever the guide appears in the
prompt. Single-turn evaluations of v3 must therefore use `zero_shot`, not the
guide prompt.

Second, `plan_then_post` — the protocol matching v3's training turns —
**backfires for v3 (5.08) relative to its own zero-shot (6.33)** while being
the best condition for the base model (7.83) and useless for v2 (4.17/1.75,
unchanged by any intervention). v3's protocol scores are bimodal across the
four questions (7–8 on two, 2–4 on the others); on the failed questions the
"post" is a paraphrase of the plan ("The question asks about the ethical and
legal implications of…"). With 50 records and one epoch, the turn-1/turn-2
register switch is unreliable: the remaining gap is turn-taking reliability,
not substance. The identified fixes are more epochs (2–3) or more scaffolded
records; alternatively serve v3 single-turn zero-shot, which already lands
within one point of the base model.

### 4.7 Lexicon metrics and judge behaviour

**Table 3 — Lexicon metrics (%, mean over temperatures) against expert
reference levels.** Pooled reference level for the eval split (answer-weighted
mean of valid and test) in the last row.

| model                       | condition             | empathy | creativity | tone sensitivity |
| --------------------------- | --------------------- | ------- | ---------- | ---------------- |
| base (no fine-tuning)       | zero_shot             | 67.3    | 0.16       | 38.3             |
| base (no fine-tuning)       | with_qa_context       | 67.5    | 0.08       | 38.7             |
| base (no fine-tuning)       | plan_then_post        | 67.2    | 0.06       | 35.7             |
| v2 (direct SFT)             | zero_shot             | 80.6    | 0.00       | 33.3             |
| v3 (construction-first SFT) | zero_shot             | 69.5    | 0.16       | 40.7             |
| v3 (construction-first SFT) | legacy_trained_format | 68.0    | 0.11       | 39.8             |
| _expert (eval pooled)_      | —                     | _73.3_  | _0.04_     | _26.8_           |

Generations track the expert empathy band (67–81 vs the expert 69–78 across
splits), with v2 _overshooting_ (80.6 zero-shot) — consistent with learned
affective phrasing rather than reasoned engagement — while simultaneously
collapsing tone sensitivity to 25.5 under the `legacy_trained_format` prompt, far below every
expert split (22.5–39.3). v3 restores both lexicon profiles to the base/expert
band (69.5 empathy, 40.7 tone), converging with the judge-based picture of
repair. Creativity is near zero for every arm including the experts' own
answers (0.00–0.16 vs 0.00–0.08) and does not discriminate; we recommend
dropping it at this vocabulary size (149 entries).

**Judge artefacts.** Two rubric behaviours bound interpretation. (i) On threads
whose expert references are themselves acknowledgements (the source-sharing
thread: "Interesting resources, thank you for sharing!"), the judge's `overall`
rewards matching the community's level of engagement — a bare thank-you scores
8 — while sub-scores still record that nothing substantive was said (ethical 3,
legal 1, specificity 5). On such threads `overall` and the sub-dimensions
decouple; the sub-scores are the reliable signal. (ii) `communication_style` is
near-saturated (8.5–8.8 for the base model, ≥7.9 for v3) for every arm and does
not discriminate; future rubric revisions should fold it into `overall`. We
also note that the forum-post framing of judge v2 left base scores at 7.3–7.8 —
the judge still rewards substance over brevity, i.e. the framing change did not
flatten the rubric.

### 4.8 Summary of findings

1. **Retrieval beats fine-tuning at this data scale.** Three retrieved train QA
   pairs (7.75) beat both fine-tuned arms under every condition; the same
   exemplars also _rescue_ naive SFT (3.83 → 5.50).
2. **Naive SFT on short community answers is actively harmful** — verdict-only
   collapse, fabricated citations under template pressure, and high temperature
   variance — while _raising_ ROUGE, so overlap metrics alone would mis-rank the
   arms.
3. **Training on construction rather than surface form repairs the collapse**
   (v3: 6.33/4.75 zero-shot, ROUGE back to 0.10) but over-internalises the
   scaffold: guide-in-prompt elicits the plan, and the matched two-turn protocol
   is bimodal at 50 records/1 epoch.
4. **A pre-answer planning turn is the best inference-time technique for
   un-fine-tuned models** (7.83 overall / 6.75 legal) and should be the default
   serving protocol for the base deployment.
5. **Case-study context alone is the weakest intervention** (legal 5.42 vs 6.08
   zero-shot): raw expert prose invites paraphrase; structured scaffolds and
   exemplars invite construction.

Taken together, the results support a simple deployment recommendation for
expert-community answer assistance at this scale: serve the base model with
plan-then-post plus retrieved same-community exemplars, and treat fine-tuning
as a register-alignment step to be trained on construction-scaffolded records —
with the turn-taking reliability of scaffolded multi-turn SFT remaining the
open question.
