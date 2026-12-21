#!/usr/bin/env python
"""Curated qualitative examples: score-justifying contrasts between arms/conditions.

Reads the eval cache (current prompt/judge versions, temperature 0, platform
test posts excluded), picks the question with the largest score gap for each
phenomenon (preferring questions not already used by an earlier section), and
writes data/qualitative_examples.md with the question, one expert reference
and the contrasting generated answers with their scores. The markdown stays
in data/ (gitignored): it contains export-derived expert content and must
not be published via the repo.

Run:
    uv run python scripts/qualitative_examples.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from etd_hub.config import DATA_DIR, JUDGE_VERSION, PROMPT_VERSION
from etd_hub.data import load_splits, platform_test_question_ids
from etd_hub.prompts import clip
from etd_hub.stats import load_cache_entries
from etd_hub.tables import classify_model

OUT_PATH = DATA_DIR / "qualitative_examples.md"
TEX_PATH = Path(__file__).resolve().parents[1] / "docs" / "paper" / "qualitative_examples_appendix.tex"
MIN_ANSWER_CHARS = 250  # shown answers must have real text, not one-liners

_TEX_ESCAPE = str.maketrans({
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
})


def tex(text) -> str:
    """Escape plain text for LaTeX (single-pass, so no double-escaping)."""
    return str(text).translate(_TEX_ESCAPE)


def entry_at(cache_entries, exclude_qids):
    """(arm, condition) -> {qid: entry} at temperature 0, TEST threads excluded."""
    table = {}
    for e in cache_entries:
        if e.get("temperature") != 0.0 or e["question_id"] in exclude_qids:
            continue
        arm = classify_model(e["model"])
        if arm:
            table.setdefault((arm, e["condition"]), {})[e["question_id"]] = e
    return table


def score_line(e) -> str:
    s, r = e.get("scores", {}), e.get("rouge", {})
    return (f"overall **{s.get('overall', '?')}** | ethical {s.get('ethical_grounding', '?')} | "
            f"legal {s.get('legal_grounding', '?')} | specificity {s.get('specificity', '?')} | "
            f"comm. style {s.get('communication_style', '?')} | ROUGE-L {r.get('rougeL', '?')}")


def max_gap(a_map, b_map, score_of, used):
    """Question with the largest a-vs-b score gap, preferring unused questions."""
    best = None
    for qid, a in a_map.items():
        b = b_map.get(qid)
        if not b or len(a["answer"] or "") < MIN_ANSWER_CHARS or len(b["answer"] or "") < MIN_ANSWER_CHARS:
            continue
        cand = ((qid in used), -(score_of(a) - score_of(b)), qid, a, b)
        if best is None or cand[:2] < best[:2]:
            best = cand
    if best is None:
        return None
    _, negd, qid, a, b = best
    return qid, a, b, -negd


def main() -> None:
    entries = load_cache_entries(DATA_DIR / "llm_eval_cache.json", PROMPT_VERSION, JUDGE_VERSION)
    table = entry_at(entries, platform_test_question_ids(DATA_DIR))

    splits = load_splits(DATA_DIR)
    eval_df = pd.concat([splits["valid"], splits["test"]])
    qmeta = {r["question_id"]: r for _, r in eval_df.iterrows()}
    refs = {qid: g["answer_description"].dropna().head(1).tolist()
            for qid, g in eval_df.groupby("question_id")}

    def block(qid, pair, title, note):
        (label_a, cond_a, e_a), (label_b, cond_b, e_b) = pair
        row = qmeta[qid]
        one_line = lambda t: clip(t, 400).replace("\n", " ")
        return [f"### {title}", "",
                f"**Q{qid:g} — {row['question_title']}**", "",
                clip(row["question_body"], 350).replace("\n", " "), "",
                f"*Expert reference (excerpt):* {one_line(refs.get(qid, ['—'])[0])}", "",
                f"**{label_a} / `{cond_a}`** — {score_line(e_a)}", "",
                clip(e_a["answer"], 1100), "",
                f"**{label_b} / `{cond_b}`** — {score_line(e_b)}", "",
                clip(e_b["answer"], 1100), "",
                f"*{note}*", ""]

    def tex_score_table(label_a, cond_a, e_a, label_b, cond_b, e_b) -> list[str]:
        """Transposed score table: metrics as rows, the two answers as columns
        (narrow enough for a two-column page)."""
        metrics = [("Overall", "scores", "overall"), ("Ethical", "scores", "ethical_grounding"),
                   ("Legal", "scores", "legal_grounding"), ("Specificity", "scores", "specificity"),
                   ("Comm.\\ style", "scores", "communication_style"), ("ROUGE-L", "rouge", "rougeL")]

        def val(e, where, key):
            return (e.get(where) or {}).get(key, "?")

        cell = lambda label, cond: rf"\textbf{{{tex(label)}}} / \texttt{{{tex(cond)}}}"
        return [r"{\scriptsize\setlength{\tabcolsep}{2pt}",
                r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{2.4cm}>{\raggedright\arraybackslash}p{2.4cm}@{}}",
                r"\hline",
                f" & {cell(label_a, cond_a)} & {cell(label_b, cond_b)} \\\\",
                r"\hline"] \
            + [f"{name} & {val(e_a, w, k)} & {val(e_b, w, k)} \\\\" for name, w, k in metrics] \
            + [r"\hline", r"\end{tabular}}", ""]

    def tex_block(qid, pair, number, title, note):
        (label_a, cond_a, e_a), (label_b, cond_b, e_b) = pair
        row = qmeta[qid]
        title = title.split(". ", 1)[-1]  # drop the "N. " prefix: the subsection carries the number
        one_line = lambda t: tex(clip(t, 400).replace("\n", " "))
        lines = [rf"\subsection*{{Example {number} (Q{qid:g}): {tex(title)}}}", "",
                 r"\begin{promptbox}",
                 rf"\textbf{{Q{qid:g} --- {tex(row['question_title'])}}}", "",
                 tex(clip(row["question_body"], 350).replace("\n", " ")), "",
                 rf"\textit{{Expert reference (excerpt):}} {one_line(refs.get(qid, ['—'])[0])}", "",
                 *tex_score_table(label_a, cond_a, e_a, label_b, cond_b, e_b),
                 rf"\textbf{{{tex(label_a)} / \texttt{{{tex(cond_a)}}}:}}", "",
                 tex(clip(e_a["answer"], 1100)), "",
                 rf"\textbf{{{tex(label_b)} / \texttt{{{tex(cond_b)}}}:}}", "",
                 tex(clip(e_b["answer"], 1100)), "",
                 rf"\textit{{{tex(note)}}}",
                 r"\end{promptbox}", ""]
        return [l if l.strip() else "" for l in lines]

    sections, tex_sections, summary, used = [], [], [], set()
    overall = lambda e: e["scores"]["overall"]

    def emit(qid, pair, title, note):
        sections.append(block(qid, pair, title, note))
        tex_sections.append(tex_block(qid, pair, len(sections), title, note))

    def add_contrast(name, key_a, key_b, label_a, label_b, score_of, title, note):
        got = max_gap(table.get(key_a, {}), table.get(key_b, {}), score_of, used)
        if not got:
            summary.append(f"{name}: NO EXAMPLE FOUND")
            return
        qid, a, b, gap = got
        used.add(qid)
        emit(qid, ((label_a, key_a[1], a), (label_b, key_b[1], b)), title, note)
        summary.append(f"{name}: Q{qid:g} (gap {gap:g})")

    add_contrast("base-vs-v2 collapse", ("base", "zero_shot"), ("v2", "zero_shot"), "Base", "v2", overall,
                 "1. Base vs v2 (zero-shot): the style-mimicry collapse",
                 "v2 imitates the surface of expert answers but loses the substance: grounding and "
                 "specificity collapse to near-minimum. ROUGE-L stays similar or rises — overlap with "
                 "expert wording is not quality.")
    add_contrast("v3-vs-v2 depth", ("v3", "zero_shot"), ("v2", "zero_shot"), "v3", "v2", overall,
                 "2. v3 vs v2 (zero-shot): construction-first preserves depth",
                 "v3's scaffolded training keeps ethical/legal grounding and specificity in the "
                 "expert range, exactly where v2 collapsed.")
    add_contrast("v3 register confusion", ("v3", "zero_shot"), ("v3", "with_style_guide"), "v3", "v3", overall,
                 "3. v3 zero-shot vs with_style_guide: the plan/post register confusion",
                 "v3 internalised the construction scaffold so literally that a prompt containing the "
                 "guide makes it emit the construction plan instead of the forum post — every rubric "
                 "dimension drops significantly (Wilcoxon, Holm-corrected).")
    add_contrast("base ptp legal gain", ("base", "plan_then_post"), ("base", "zero_shot"), "Base", "Base",
                 lambda e: e["scores"]["legal_grounding"],
                 "4. Base plan-then-post vs zero-shot: the plan works as chain-of-thought",
                 "Drafting the construction plan first pulls in the regulation the zero-shot answer "
                 "misses (legal +0.90 and specificity +0.90 on average, raw p <= 0.009) — the gains "
                 "are consistent across questions but do not survive Holm correction across the "
                 "11-metric family (legal p_holm = 0.052).")
    add_contrast("base qa comm gain", ("base", "with_qa_context"), ("base", "zero_shot"), "Base", "Base",
                 lambda e: e["scores"]["communication_style"],
                 "5. Base with_qa_context vs zero-shot: exemplars shape the register",
                 "Seeing retrieved community answers moves the candidate toward the forum's voice — "
                 "the +0.43 communication-style gain is one of the few Holm-significant base effects.")

    # 6) v2 plan-then-post: ROUGE anti-correlation (max ROUGE-L cell of the collapsed arm)
    if table.get(("v2", "plan_then_post")):
        qid, e = max(table[("v2", "plan_then_post")].items(),
                     key=lambda kv: (kv[1].get("rouge", {}).get("rougeL") or 0))
        b = table.get(("v2", "zero_shot"), {}).get(qid)
        if b:
            emit(qid, (("v2", "plan_then_post", e), ("v2", "zero_shot", b)),
                 "6. v2 plan-then-post: high ROUGE, low quality",
                 "The collapsed model's posts echo expert wording (highest ROUGE-L of the grid) "
                 "while the judge keeps overall near the floor — overlap and quality decouple.")
            summary.append(f"v2 rouge anti-correlation: Q{qid:g}")

    header = [
        "# Qualitative examples (answer-level split, 20 eval questions, temperature 0)",
        "",
        "Contrasts that justify the score differences between arms and conditions. Scores are the",
        "LLM-judge rubric (1-10) with ROUGE-L against the expert references; the platform TEST",
        "thread is excluded. Answer texts are clipped. Generated by",
        "`uv run python scripts/qualitative_examples.py`; this file is gitignored (expert content).",
        "",
    ]
    OUT_PATH.write_text("\n".join(header + [line for s in sections for line in s]), encoding="utf-8")
    print(f"wrote {OUT_PATH}")

    tex_header = [
        r"% Auto-generated by scripts/qualitative_examples.py from the eval cache -- do not edit by hand.",
        r"% Contains export-derived expert content: unlike data/, this file sits in the repo tree, so",
        r"% decide deliberately whether it belongs in the public repository.",
        r"\section{Qualitative Examples}",
        r"\label{app:qualitative-examples}",
        "",
        r"Each example contrasts two generated answers (temperature 0) for the question shown, with",
        r"their LLM-judge scores (1--10 per dimension) and ROUGE-L against the expert references.",
        r"Examples were selected automatically as the largest score gap for each phenomenon among",
        r"the evaluation questions (platform test threads excluded); answer texts are clipped.",
        "",
    ]
    TEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEX_PATH.write_text("\n".join(tex_header + [line for s in tex_sections for line in s]), encoding="utf-8")
    print(f"wrote {TEX_PATH}")
    for s in summary:
        print(" ", s)


if __name__ == "__main__":
    main()
