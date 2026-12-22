"""Render the paper's LaTeX result tables from the eval cache.

Two tables matching the paper's format:

- ``docs/tables/combined_results.tex`` (tab:combined-results) — judge rubric
  (1-10) and ROUGE-L per model x condition, averaged over questions and the
  three temperatures. Bold marks the best value per column within each model
  block (single-turn conditions) and within the plan-then-post section.
- ``docs/tables/lexicon_metrics.tex`` (tab:lexicon-metrics) — lexicon metrics
  (%) for the paper's representative rows against the answer-weighted pooled
  expert reference level of the valid+test answers.
- ``docs/tables/significance.tex`` (tab:significance) — paired Wilcoxon
  signed-rank tests of each condition against the same model's zero-shot
  baseline at $t=0$ (from `data/stats_wilcoxon.csv`, written by `etd-hub
  stats`): mean difference with Holm-corrected p per metric; Holm-significant
  cells in bold.

Models are identified by id: the base model by its exact id, fine-tunes by
suffix (``-edthub`` = v2, ``-edthub3`` = v3). Only cache entries under the
CURRENT PROMPT_VERSION/JUDGE_VERSION are used, so stale generations never mix
in. Missing models are skipped with a note (e.g. before the fine-tuned models
are deployed and evaluated).

Run:
    uv run etd-hub tables
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, REPO_ROOT
from .data import is_platform_test_title, platform_test_question_ids, load_splits
from .lexicon_metrics import lexicon_scores
from .stats import build_per_question_frame, load_cache_entries

TABLES_DIR = REPO_ROOT / "docs" / "tables"

MODEL_LABELS = {"base": r"Base (no fine-tuning)", "v2": r"v2 (direct SFT)", "v3": r"v3 (construction-first SFT)"}
LEX_MODEL_LABELS = {"base": r"Base", "v2": r"v2 (direct SFT)", "v3": r"v3 (construction-first SFT)"}
SHORT_MODEL_LABELS = {"base": r"Base", "v2": r"v2 (SFT)", "v3": r"v3 (constr.\ SFT)"}  # narrow label column

SINGLE_TURN = ["zero_shot", "legacy_trained_format", "with_expert_context", "with_qa_context",
               "with_expert_and_qa_context", "with_style_guide", "with_style_guide_and_expert"]
JUDGE_COLS = [("overall", "Overall"), ("ethical_grounding", "Ethical"), ("legal_grounding", "Legal"),
              ("specificity", "Specificity"), ("communication_style", "Comm. style"), ("rougeL", "ROUGE-L")]


def classify_model(model_id: str) -> str | None:
    """Map a model id to its arm: base, v2 fine-tune (-edthub) or v3 (-edthub3)."""
    if model_id == "gpt-4o-mini":
        return "base"
    if model_id.endswith("-edthub3"):
        return "v3"
    if model_id.endswith("-edthub"):
        return "v2"
    return None


def _tex_condition(condition: str) -> str:
    return rf"\texttt{{{condition.replace('_', r'\_')}}}"


def _cell(value: float, best: bool, digits: int) -> str:
    s = f"{value:.{digits}f}"
    return rf"\textbf{{{s}}}" if best else s


def cell_means(df: pd.DataFrame, arm: str, condition: str) -> dict[str, float] | None:
    """Mean over questions and temperatures of every metric for one (arm, condition)."""
    rows = df[(df["arm"] == arm) & (df["condition"] == condition)]
    if rows.empty:
        return None
    return {m: float(rows[m].dropna().mean()) for m, _ in JUDGE_COLS if m in rows.columns}


def render_combined(df: pd.DataFrame) -> str:
    """The tab:combined-results table: judge + ROUGE-L per model block and condition."""
    sections = []  # one entry per model block: (block_label, [(row_label, cond_tex, means)])
    for arm in ("base", "v2", "v3"):
        block = [(MODEL_LABELS[arm], _tex_condition(cond), cell_means(df, arm, cond)) for cond in SINGLE_TURN]
        if not any(m for _, _, m in block):
            print(f"note: no cached single-turn results for the {arm} arm — rows skipped")
            continue
        sections.append((MODEL_LABELS[arm], [r for r in block if r[2]]))
    ptp = [(MODEL_LABELS[arm], r"\textit{Plan-then-post}", cell_means(df, arm, "plan_then_post"))
           for arm in ("base", "v2", "v3")]
    ptp = [r for r in ptp if r[2]]
    if not ptp:
        print("note: no plan-then-post results in the cache — section skipped")

    def rows_with_bold(rows):
        """LaTeX body rows with per-column bolding of the block/section best."""
        best = {m: max((means[m] for _, _, means in rows if m in means), default=None) for m, _ in JUDGE_COLS}
        out = []
        for row_label, cond_tex, means in rows:
            cells = []
            for m, _ in JUDGE_COLS:
                v = means.get(m)
                digits = 3 if m == "rougeL" else 2
                cells.append(_cell(v, v is not None and v == best[m], digits))
            out.append(f"{row_label} & {cond_tex} & " + " & ".join(cells) + r" \\")
        return out

    lines = [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\caption{Judge rubric (1--10 per dimension) and ROUGE-L F1 against the expert references, "
        r"averaged over questions and the three temperatures (0/0.5/1), on the evaluation questions of the "
        r"answer-level split (references: up to five held-out expert answers per question). \textbf{Bold} marks "
        r"the best value per column within each model block (single-turn conditions) and within the "
        r"plan-then-post section.}", r"\label{tab:combined-results}",
        r"\begin{tabular}{@{}p{2.7cm}p{3.8cm}rrrrrr@{}}", r"\toprule",
        r"\textbf{Model} & \textbf{Condition} & \textbf{Overall} &", r"\textbf{Ethical} & \textbf{Legal} &",
        r"\textbf{Specificity} & \textbf{Comm. style} & \textbf{ROUGE-L} \\", r"\midrule",
        r"\multicolumn{8}{l}{\textbf{Single-turn}} \\", r"\midrule",
    ]
    for i, (_, rows) in enumerate(sections):
        lines += rows_with_bold(rows)
        if i < len(sections) - 1:
            lines.append(r"\midrule")
    if ptp:
        lines += [r"\midrule", r"\multicolumn{8}{l}{\textbf{Plan-then-post (two turns; only the post is scored)}} \\",
                  r"\midrule"]
        lines += rows_with_bold(ptp)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def expert_pooled_lexicons(data_dir: Path) -> dict[str, float]:
    """Answer-weighted pooled lexicon reference level over the valid+test answers
    (platform test posts excluded — they are placeholder threads)."""
    splits = load_splits(data_dir)
    pooled = pd.concat([splits["valid"], splits["test"]])
    answers = pooled[~pooled["question_title"].map(is_platform_test_title)]["answer_description"].dropna()
    per_answer = pd.DataFrame([lexicon_scores(a) for a in answers])
    return per_answer.mean().to_dict()


def render_lexicon(df: pd.DataFrame, data_dir: Path) -> str:
    """The tab:lexicon-metrics table: lexicon % for the paper's representative rows."""
    rows = [("base", "zero_shot"), ("base", "with_qa_context"), ("base", "plan_then_post"),
            ("v2", "zero_shot"), ("v3", "zero_shot"), ("v3", "legacy_trained_format")]
    metrics = [("empathy", 1), ("creativity", 2), ("tone_sensitivity", 1)]  # creativity is near zero: 2 decimals
    lines = [
        r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\caption{Lexicon metrics (\%), averaged over temperatures, against expert reference levels. "
        r"The final row reports the answer-weighted pooled reference level for validation and test.}",
        r"\label{tab:lexicon-metrics}",
        r"\begin{tabularx}{\columnwidth}{@{}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}X r r r@{}}",
        r"\toprule", r"\textbf{Model} & \textbf{Condition} & \textbf{Empathy} & \textbf{Creativity} & \textbf{Tone} \\",
        r"\midrule",
    ]
    prev_arm = None
    for arm, cond in rows:
        sub = df[(df["arm"] == arm) & (df["condition"] == cond)]
        if sub.empty:
            print(f"note: no cached results for {arm} / {cond} — row skipped")
            continue
        if prev_arm is not None and arm != prev_arm:
            lines.append(r"\midrule")
        prev_arm = arm
        vals = [f"{sub[m].dropna().mean():.{d}f}" for m, d in metrics if m in sub.columns]
        lines.append(rf"{LEX_MODEL_LABELS[arm]} & {_tex_condition(cond)} & " + " & ".join(vals) + r" \\")
    pooled = expert_pooled_lexicons(data_dir)
    lines += [r"\midrule", rf"\textit{{Expert (pooled)}} & --- & \textit{{{pooled['empathy']:.1f}}} & "
              rf"\textit{{{pooled['creativity']:.2f}}} & \textit{{{pooled['tone_sensitivity']:.1f}}} \\",
              r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""]
    return "\n".join(lines)


def render_significance(wilcoxon_csv: Path) -> str:
    """The tab:significance table: Wilcoxon vs zero-shot with Holm correction.

    Cells show the mean difference against the same model's zero-shot baseline
    (Holm-corrected p in parentheses) at temperature 0; Holm-significant cells
    are bolded. Only the six headline metrics of tab:combined-results are
    shown; the full 11-metric families live in the CSV.
    """
    df = pd.read_csv(wilcoxon_csv)
    df = df[(df["temperature"] == 0.0) & (df["metric"].isin([m for m, _ in JUDGE_COLS]))]
    got = {(classify_model(r.model), r.condition, r.metric): r for _, r in df.iterrows()
           if classify_model(r.model)}

    def cell(arm, cond, metric):
        r = got.get((arm, cond, metric))
        if r is None or pd.isna(r.p_value):
            return "---"
        digits = 3 if metric == "rougeL" else 2
        diff, p = r.mean_diff, r.p_holm
        p_txt = f".{int(round(p * 100)):02d}" if p >= 0.005 else r"$<$.001"
        if p >= 0.995:
            p_txt = ".99"
        txt = rf"${'+' if diff >= 0 else ''}{diff:.{digits}f}$\,({p_txt})"
        return rf"\textbf{{{txt}}}" if bool(r["significant_0.05"]) else txt

    def block(arm, conditions, section_label):
        lines = [r"\multicolumn{8}{l}{\textbf{" + section_label + r"}} \\", r"\midrule"]
        for cond in conditions:
            if not any((arm, cond, m) in got for m, _ in JUDGE_COLS):
                continue
            cells = " & ".join(cell(arm, cond, m) for m, _ in JUDGE_COLS)
            lines.append(rf"{SHORT_MODEL_LABELS[arm]} & {_tex_condition(cond)} & {cells} \\")
        return lines

    lines = [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\caption{Paired Wilcoxon signed-rank tests of each condition against the same "
        r"model's zero-shot baseline over the 20 evaluation questions at temperature 0. "
        r"Cells report the mean difference with the "
        r"Holm--Bonferroni-corrected p-value in parentheses, corrected across conditions "
        r"within each (model, metric) family over the full 11-metric set. \textbf{Bold} "
        r"marks comparisons significant at $\alpha=0.05$ after correction; --- marks "
        r"untested pairs.}", r"\label{tab:significance}",
        r"\begin{tabular}{@{}p{1.4cm}p{3.4cm}rrrrrr@{}}", r"\toprule",
        r"\textbf{Model} & \textbf{Condition} & \textbf{Overall} &", r"\textbf{Ethical} &",
        r"\textbf{Legal} & \textbf{Specificity} & \textbf{Comm. style} & \textbf{ROUGE-L} \\",
        r"\midrule",
    ]
    lines += block("base", SINGLE_TURN + ["plan_then_post"], "Base (no fine-tuning)")
    lines += [r"\midrule"] + block("v2", SINGLE_TURN + ["plan_then_post"], "v2 (direct SFT)")
    lines += [r"\midrule"] + block("v3", SINGLE_TURN + ["plan_then_post"], "v3 (construction-first SFT)")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def write_tables(cache_path: Path, data_dir: Path = DATA_DIR, out_dir: Path = TABLES_DIR) -> list[Path]:
    """Render both tables from the eval cache and write them to `out_dir`."""
    entries = load_cache_entries(cache_path)
    entries = [e for e in entries if e["question_id"] not in platform_test_question_ids(data_dir)]
    if not entries:
        raise RuntimeError("no eval-cache entries under the current prompt/judge versions — run evaluate first")
    df = build_per_question_frame(entries)
    arms = df["model"].map(classify_model)
    unknown = sorted(set(df.loc[arms.isna(), "model"]))
    if unknown:
        print(f"note: ignoring unknown models in the cache: {unknown}")
    df = df[arms.notna()].assign(arm=arms[arms.notna()])

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    wilcoxon_csv = data_dir / "stats_wilcoxon.csv"
    tables = [("combined_results.tex", render_combined(df)),
              ("lexicon_metrics.tex", render_lexicon(df, data_dir))]
    if wilcoxon_csv.exists():
        tables.append(("significance.tex", render_significance(wilcoxon_csv)))
    else:
        print("note: data/stats_wilcoxon.csv missing — run `etd-hub stats` first; significance.tex skipped")
    for name, tex in tables:
        path = out_dir / name
        path.write_text(tex, encoding="utf-8")
        print(f"wrote {path}")
        paths.append(path)
    return paths


def main(argv: list[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Render the paper's LaTeX result tables from the eval cache.")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=TABLES_DIR)
    args = ap.parse_args(argv)
    write_tables(args.data_dir / "llm_eval_cache.json", args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
