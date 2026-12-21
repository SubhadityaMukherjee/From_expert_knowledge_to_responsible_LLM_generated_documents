"""Prompt construction: shared task context, style guide, judge rubric, conditions.

All conditions tell the model what ETD-HUB is and that answers are forum posts;
they differ in what extra context is attached:

- zero_shot: forum-post context only
- with_expert_context: + the expert-curated case study
- with_qa_context: + k example QA pairs retrieved from the train split (in-context, no fine-tuning)
- with_expert_and_qa_context: case study + example QA pairs
- with_style_guide(_and_expert): + the explicit answer-construction guide
- legacy_trained_format: the exact system prompt the v2 fine-tune saw in training
- plan_then_post: v3's two-turn training format; driven by the eval loop, this
  only builds the (system, user) prefix that starts the first turn
"""

import re

import pandas as pd

from .config import QA_CONTEXT_K, QA_CONTEXT_MIN_WORDS

# --- shared task context (generation side) ------------------------------------
ETD_HUB_CONTEXT = (
    "You are a member of EDT-HUB, an expert community platform where specialists in AI ethics, law, "
    "social science and industry discuss real AI-deployment case studies. Each case study has its own "
    "discussion thread of questions. Members answer as forum posts: conversational and to the point, but "
    "substantive - a good post engages with the specifics of the question, links them to the issues of the "
    "case study and to adjacent topics or regulation, and takes a reasoned position. Posts are not formal "
    "reports: no boilerplate or unnecessary headings, moderate length."
)

# The construction guide spells out HOW community answers are built (engage ->
# link -> ground -> position). It backs the with_style_guide conditions and the
# v3 fine-tune, which should learn this process instead of surface style.
ANSWER_CONSTRUCTION_GUIDE = (
    "Construct your answer the way experienced members do:\n"
    "1. Engage: address what the question actually asks, including its premises.\n"
    "2. Link: connect it to the issues of the case study and to adjacent topics, laws or frameworks an\n"
    "   expert would recognise (e.g. EU AI Act, GDPR, product liability, labour law).\n"
    "3. Ground: be concrete and case-specific; a few well-chosen specifics beat generic lists.\n"
    "4. Position: where possible, take a reasoned stance or share practical judgement, as members do.\n"
    "Keep the voice of a forum post: first-person, collegial, no report formatting."
)

# Task context for the judge: the expert references and the candidate are posts
# on a community platform, not formal advisory reports. The five criteria below
# are unchanged from v1; only the framing of what kind of text is being judged
# was added (JUDGE_VERSION tracks this so cached scores are recomputed).
JUDGE_RUBRIC = """You are an impartial evaluator of answers posted on EDT-HUB, an online community platform
where domain experts (AI ethics, law, social science, industry) discuss real AI-deployment case studies.
The platform works like a specialised forum: each case study has a thread of questions, and members post
answers that read like substantive forum posts - conversational, focused on the question, and grounded in
the case study - not like formal advisory reports or legal memos. The expert reference answers are such
forum posts written by the community.

Compare the candidate answer with the expert reference answers and score each dimension from 1 (poor)
to 10 (excellent). Judge the candidate as a forum post: do not reward length, headings or report-style
formatting per se, and do not penalise a conversational tone or moderate length.
- ethical_grounding: identifies the ethical issues and relevant principles/frameworks
- legal_grounding: references relevant regulation or legal reasoning (e.g. EU AI Act, GDPR)
- specificity: concrete and case-specific rather than generic
- communication_style: clear, balanced, fair, non-toxic tone appropriate for a forum post
- overall: holistic quality relative to the expert references
Return ONLY a JSON object with those five keys and integer values."""

# System prompt for the rationale turns generated for the v3 fine-tune (one
# construction plan per selected expert answer).
RATIONALE_SYSTEM = (
    "You prepare training data for an expert forum on AI ethics. Given a case study, a question and the "
    "forum post a community member actually wrote, write the short construction plan that member could "
    "have followed before writing it:\n"
    "- what the question is really asking (including its premises),\n"
    "- which issues of the case study the answer connects it to,\n"
    "- which adjacent topics, laws or frameworks an expert would bring in and why,\n"
    "- the position or practical judgement the answer takes.\n"
    "5-8 short lines. Do NOT draft, outline or restate the final post itself - only describe how to construct it."
)


def clip(text, n: int) -> str:
    """Trim `text` to `n` characters with an ellipsis marker."""
    text = (str(text) or "").strip()
    return text if len(text) <= n else text[:n] + " …[truncated]"


def legacy_system_prompt(theme_name, theme_description) -> str:
    """The exact system prompt the v2 fine-tune saw in training (and the
    legacy_trained_format eval condition replays)."""
    return (
        f"You are an expert in AI ethics and law answering on the EDT-HUB platform. "
        f"Case study: {theme_name}.\n\n{theme_description}"
    )


_STOPWORDS = set(
    "a an the of to in on for and or is are be as at by with from this that it its into about under over "
    "what how why when which who whom can could should would may might do does did not no yes you your we "
    "our they their i me my".split()
)


def _tokens(text) -> set[str]:
    """Content tokens for lexical similarity (lower-cased, stopwords removed)."""
    return {t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if len(t) > 2 and t not in _STOPWORDS}


def retrieve_qa_exemplars(train_df: pd.DataFrame, task: dict, k: int = None, min_words: int = None) -> list[tuple]:
    """Top-k train QA pairs showing how the community answers (for in-context use).

    Same-theme pairs get a 2x weight, then lexical similarity of the questions
    (Jaccard over content tokens); ties break by answer length. The eval
    question's own answers are never picked (the split shares questions across
    splits, so they sit in train — using them would leak the reference
    material). Platform test posts and answers shorter than `min_words` are
    also never picked, and at most one answer per question is returned.
    """
    k = QA_CONTEXT_K if k is None else k
    min_words = QA_CONTEXT_MIN_WORDS if min_words is None else min_words
    q_tokens = _tokens(f"{task['question_title']} {task['question_body']}")
    scored = []
    for _, r in train_df.iterrows():
        if r["question_id"] == task["question_id"]:
            continue  # exemplars must answer OTHER questions
        ans = r["answer_description"]
        if pd.isna(ans) or len(str(ans).split()) < min_words:
            continue
        if re.search(r"\btest\b", str(r["question_title"]), re.I):
            continue
        cand_tokens = _tokens(f"{r['question_title']} {r['question_body']}")
        sim = len(q_tokens & cand_tokens) / max(1, len(q_tokens | cand_tokens))
        theme_bonus = 2.0 * float(r["theme_name"] == task["theme_name"])
        scored.append((theme_bonus + sim, len(str(ans).split()), r))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    picked, seen_q = [], set()
    for s, _, r in scored:
        if r["question_id"] in seen_q:
            continue
        seen_q.add(r["question_id"])
        picked.append((r["question_title"], r["question_body"], str(r["answer_description"]), round(s, 3)))
        if len(picked) == k:
            break
    return picked


def format_qa_exemplars(pairs: list[tuple]) -> str:
    """Render retrieved QA pairs as in-context examples (question + community answer)."""
    blocks = [
        f"## Question: {qt}\n{clip(qb, 500)}\n\nCommunity answer: {clip(a, 800)}"
        for qt, qb, a, _ in pairs
    ]
    return (
        "# Example community answers to other questions on this platform\n"
        "Study how these answers are constructed - how they engage the question and connect it to the\n"
        "wider case study and adjacent regulation - but do not copy their wording.\n\n"
        + "\n\n".join(blocks)
    )


def build_messages(task: dict, condition: str, train_df: pd.DataFrame) -> list[dict]:
    """Chat messages for one generation task under a prompt condition.

    The user message always carries the full question body; see the module
    docstring for what each condition attaches.
    """
    if condition == "plan_then_post":
        # v3's training format: the two-turn protocol is driven by the eval loop;
        # this is just the (system, user) prefix that starts the first turn.
        system = (
            ETD_HUB_CONTEXT + "\n\n" + ANSWER_CONSTRUCTION_GUIDE
            + f"\n\n# Case study: {task['theme_name']}\n\n{task['theme_description']}"
        )
        user = f"# Question: {task['question_title']}\n\n{task['question_body']}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if condition == "legacy_trained_format":
        system = legacy_system_prompt(task["theme_name"], task["theme_description"])
    else:
        system = ETD_HUB_CONTEXT
        if condition in ("with_style_guide", "with_style_guide_and_expert"):
            system += "\n\n" + ANSWER_CONSTRUCTION_GUIDE
        if condition in ("with_expert_context", "with_expert_and_qa_context", "with_style_guide_and_expert"):
            system += f"\n\n# Case study: {task['theme_name']}\n\n{task['theme_description']}"
        if condition in ("with_qa_context", "with_expert_and_qa_context"):
            system += "\n\n" + format_qa_exemplars(retrieve_qa_exemplars(train_df, task))
    user = f"# Question: {task['question_title']}\n\n{task['question_body']}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
