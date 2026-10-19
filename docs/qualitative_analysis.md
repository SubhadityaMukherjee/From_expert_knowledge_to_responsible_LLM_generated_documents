# Qualitative analysis — why judge scores are low/high

Run: **task-context v2** (`PROMPT_VERSION=v2`, `JUDGE_VERSION=v2`, 2026-10-14). Every generation
condition now carries the ETD-HUB forum-post context; the judge is told that both the candidate and
the expert references are forum posts (five criteria unchanged). Models: base `gpt-4o-mini` and
fine-tune **v2** (direct SFT on 411 answers). The side-by-side dump behind this analysis is printed
by `show_question_review` in the notebook (section 6); entries for the deleted ft-v1 model and Kimi
carry v1 judge scores and were excluded from the conclusions.

## Reading the tables — what the names mean

| name | what it is |
|---|---|
| base | gpt-4o-mini, no fine-tuning |
| ft v2 | direct SFT on all 411 raw train answers (style-mimicry baseline) |
| ft v3 | 50 filtered answers + style-guide system prompt + generated rationale (construction) turns |
| zero_shot | forum-post context only; the model answers with no extra material |
| with_expert_context | adds the expert-curated case study (theme description) |
| with_qa_context | adds 3 retrieved train Q/A pairs as examples of how the community answers (in-context, no fine-tuning) |
| with_expert_and_qa_context | case study + example Q/A pairs |
| with_style_guide(_and_expert) | adds the explicit engage→link→ground→position construction guide (± case study) |
| legacy_trained_format | the exact system prompt the v2 fine-tune saw in training (prompt-match control) |
| plan_then_post | two-turn protocol: model drafts its construction plan, then writes the forum post; only the post is scored |

## Score overview (mean over temps 0/0.5/1, 4 held-out questions)

| model | condition | overall | legal | rougeL |
|---|---|---|---|---|
| base | zero_shot | 7.33 | 6.08 | 0.102 |
| base | with_expert_context | 7.42 | 5.42 | 0.100 |
| base | **with_qa_context** | **7.75** | **6.67** | 0.103 |
| base | with_expert_and_qa_context | 7.58 | 5.83 | 0.097 |
| base | with_style_guide | 7.67 | 6.92 | 0.097 |
| base | with_style_guide_and_expert | 7.67 | 6.67 | 0.095 |
| ft v2 | legacy_trained_format | 3.25 | 1.25 | 0.209 |
| ft v2 | zero_shot | 3.83 | 1.75 | 0.155 |
| ft v2 | with_expert_context | 3.25 | 1.58 | 0.112 |
| ft v2 | with_qa_context | 4.08 | 2.33 | 0.123 |
| ft v2 | **with_expert_and_qa_context** | **5.50** | 3.42 | 0.145 |

In-context QA pairs are the best thing that happens to either model: the base model's best overall
condition and the fine-tuned model's best condition by ~1.7 points.

## Per-question walkthrough

### Q14 — COMPAS: "can a proprietary, racially disparate predictive system ever be fair?"

- **base zero_shot (overall 7, legal 3).** A tidy six-point essay: transparency, racial disparity,
  fairness definitions, mitigation, "regulatory frameworks … evolving". The judge credits breadth
  (eth 8, style 9) but the legal column is generic — no named instrument, no case law, because
  nothing in the prompt supplies any. **Why the score is high:** the answer's section structure
  mirrors the rubric dimensions. **Why legal is low:** nothing to be specific *about*.
- **base with_qa_context (overall 7, legal 5).** Same shape, but the exemplars (audit thread,
  GDPR-data-requirements thread) push it to name the **EU AI Act** — legal +2 over zero-shot with
  no case study at all.
- **ft v2 (overall 2).** "Yes, it can be considered fair if it is transparent, accountable, and
  regularly audited for bias." A bare verdict that also *flips the top-voted expert position*
  ("cannot truly be considered fair"). **Why the score is low:** no engagement, no grounding, no
  specificity — and under judge v2 this is no longer punished for being short, it is punished for
  being empty.

### Q22 — Content moderation: "sharing some sources"

- The expert references for this thread are themselves content-free ("Interesting resources, thank
  you for sharing!", a Goodreads link). This is the degenerate-reference case.
- **ft v2 zero_shot (overall 8; eth 3, legal 1, spec 5).** "Thank you for sharing these sources…"
  — the judge's *overall relative to the expert references* rewards matching the community's level
  of engagement, while the sub-scores still record that nothing substantive was said. **Judge
  artifact:** on threads where the references are acknowledgements, overall and the sub-dimensions
  decouple; read the sub-scores here, not overall.
- **base with_qa_context (overall 8, legal 7).** The strongest base answer on this question — it
  engages both cited papers (Ozanne et al. on moderator visibility; Trujillo et al. on the DSA
  transparency database) and connects them to accountability/DSA obligations, i.e. exactly the
  engage → link behaviour the exemplars demonstrate. with_expert_context (overall 6) only
  paraphrases the case study back.
- **ft v2 with_expert_context (overall 3).** Slot-fills the "share sources" template with
  **fabricated citations** ("González & Montalvo 2022", listed twice). Style mimicry plus citation-
  shaped holes is worse than style mimicry alone — worth flagging as a hallucination risk of SFT
  on short forum data.

### Q33 — IRIS: non-drivers captured without consent

- **base, all conditions (overall 8, legal 7).** Consistently strong: informed consent, GDPR,
  expectation of privacy, vulnerable groups. with_qa_context is the only variant that cites
  **GDPR Article 6** and the **EU AI Act** by name — the exemplars retrieved for this question are
  the same-theme GDPR/legal threads (450-word GDPR-rules answer among them).
- **ft v2 (overall 2–5).** "Yes, there are distinct ethical and legal issues that arise." —
  verdict-only again; with_qa_context stretches it to two more sentences (overall 5).

### Q35 — IRIS: is standard documentation legally sufficient?

- **base zero_shot (overall 8, legal 8).** Its best legal score anywhere without context:
  unconscionability, product liability, public policy — the question is self-contained legal
  reasoning, so the base model doesn't need help.
- **base with_qa_context (overall 8/8/8/9, rougeL 0.1275).** Same substance, more forum-like
  prose ("Firstly… Secondly…"), highest ROUGE of the base run.
- **ft v2 zero_shot (overall 3, rougeL 0.3636).** "No, standard documents are not sufficient.
  They need to be clear, specific, and regularly updated." — the **highest ROUGE-L in the entire
  grid and one of the lowest judge scores**: n-gram overlap with the expert answer ("No—those
  documents can inform… not legally sufficient…") while omitting *why*. The ROUGE-vs-judge
  divergence in one line.
- **ft v2 with_qa_context (overall 8; eth 9, spec 9).** The rescue vignette: given three
  same-theme exemplars, the same fine-tuned model produces a real paragraph — safety-critical
  system, marketed-as-safety ⇒ liability for defects, driver responsibility bounded by what the
  driver can detect/control. **In-context examples steer even the style-collapsed model back to
  construction.** This is the single strongest evidence for the item-2 experiment.

## Why scores are high (base model)

1. **The rubric is legible to the model.** Its default essay structure (numbered considerations +
   conclusion) happens to map onto ethical/legal/specificity/communication, so eth/style sit at
   8–9 out of the box.
2. **Named instruments drive legal_grounding.** Wherever the prompt supplies names (case study,
   QA exemplars), legal rises ~1–1.5 points; zero-shot legal lives at 3–5.5 because the model
   hedges ("regulations may require…").
3. **References reward engagement.** Threads whose top answers are substantive (Q14, Q33, Q35)
   give the judge something to compare against, and the base model's answers compare well.

## Why scores are low (fine-tuned v2)

1. **Verdict-only collapse.** Median training answer is 26 words; the model learned that an answer
   is a one-line position. Sub-scores collapse with it (legal 1.25–2.3 everywhere).
2. **ROUGE up, quality down.** ft v2 leads ROUGE-L in several conditions (0.36 on Q35) while
   scoring 2–4 overall — it copies expert *wording* without expert *reasoning*.
3. **Prompt-format sensitivity.** Its best conditions are the ones closest to something rich
   (with_expert_and_qa_context 5.5); bare legacy format is worst (3.25).
4. **Hallucination under template pressure** (Q22): fabricated references in a citation slot.

## Judge-behaviour notes (v2 framing)

- The forum-post framing **did not** flatten the base model's scores (7.3–7.8 overall): the judge
  rewards substance even when told short conversational answers are legitimate — good, the
  criteria still bite.
- It **did** legitimise short answers *where the community's own answers are short* (Q22 overall 8
  for a thank-you). overall is anchored to the references; the four sub-scores are the reliable
  signal on such threads.
- Communication_style is near-saturated (8–9) for every model including ft v2 — it does not
  discriminate and could be dropped or folded into overall in a future rubric revision.

## Fine-tune v3 (construction-first) — single-turn results

v3 = filtered 50-answer dataset + style-guide system prompt + rationale turn, trained 1 epoch
(120,878 tokens). Mean over temps, same judge:

| model | condition | overall | legal | spec | rougeL |
|---|---|---|---|---|---|
| base | zero_shot | 7.33 | 6.08 | 6.67 | 0.10 |
| ft v2 | zero_shot | 3.83 | 1.75 | 3.50 | 0.16 |
| **ft v3** | zero_shot | **6.33** | **4.75** | 5.50 | 0.10 |
| ft v3 | legacy_trained_format | 6.67 | 4.58 | 6.08 | 0.10 |
| ft v3 | with_expert_context | 6.50 | 4.33 | 5.58 | 0.11 |
| ft v3 | with_style_guide | 3.50 | 3.42 | 3.25 | 0.11 |

- **The verdict-only collapse is fixed**: overall +2.5 and legal ~×2.7 over v2; ROUGE drops to
  base-like 0.10, i.e. it no longer parrots expert wording.
- **The scaffold was learned — too literally.** Under `with_style_guide` (guide in the system
  prompt, single turn) v3 emits the *construction plan* as its answer ("1. Understanding the
  Question … 4. Position or Practical Judgment"). Training made the plan its first instinct; a
  single-turn eval that includes the guide gets the plan, not the post.

## Plan-then-post protocol (eval matches the v3 training turns)

`plan_then_post`: question → model drafts its construction plan → "Write your forum post." →
the **post** is scored. Mean over temps:

| model | overall | legal | note |
|---|---|---|---|
| base | **7.83** | **6.75** | best base condition in the entire study |
| ft v2 | 4.17 | 1.75 | protocol can't help a style-collapsed model |
| ft v3 | 5.08 | 3.00 | bimodal: 7–8 on Q22/Q35, 2–4 on Q14/Q33 |

- For the **base model the plan is free chain-of-thought**: +0.5 overall and +0.7 legal over
  plain zero_shot, beating every prompting condition including QA context.
- For **v3 the protocol backfires** relative to its own zero_shot (5.08 vs 6.33). On the failed
  questions the "post" is a **paraphrase of the plan** ("The question asks about the ethical and
  legal implications of deploying the IRIS application…") — with 50 records and 1 epoch, the
  turn-1/turn-2 register switch is unreliable. More epochs (2–3) or more scaffolded records are
  the obvious fixes; alternatively serve v3 single-turn (zero_shot), where it is already within
  1 point of the base model.

## What this motivates

- In-context QA exemplars (retrieved same-thread-style answers) are a cheap, finetuning-free win —
  and they **rescue** the fine-tuned model rather than just the base.
- Construction-first fine-tuning (v3) preserves depth while fixing the style-collapse, and its
  behaviour under the style-guide prompt proves the scaffold was internalised; the remaining gap
  is turn-taking reliability, not substance.
- The plan-then-post protocol is the strongest inference-time technique for models that weren't
  broken by fine-tuning — it should be the default serving mode for the base deployment.
