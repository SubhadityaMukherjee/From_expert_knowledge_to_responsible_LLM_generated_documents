"""Judge calibration: sample answers, collect blind expert scores, measure agreement.

Two-phase pipeline (the experts' scoring happens between the phases):

1. ``uv run etd-hub calibrate --sample [--n 60] [--seed 42]``
   draws a stratified sample from the eval cache (arm x condition x judge-score
   band, temperature 0, plus a few expert-written anchor answers), and writes to
   ``data/calibration/``:

   - ``sample_expert1.csv`` / ``sample_expert2.csv`` — blinded scoring sheets
     (question, references, answer; no model/condition/judge information),
     shuffled item order, five empty 1-10 rubric columns to fill in;
   - ``sample_key.json`` — the blinded metadata (model, condition, judge
     scores) per item id; never shown to the experts, used by --import;
   - ``codebook.md`` — instructions and the rubric the judge uses.

2. ``uv run etd-hub calibrate --import --e1 sample_expert1.csv --e2 sample_expert2.csv``
   validates the filled sheets, then reports agreement per rubric dimension:
   expert-expert (E1-E2) and judge-vs-expert (J-E1, J-E2), using
   quadratic-weighted Cohen's kappa, Spearman rho and MAE, and writes
   ``docs/tables/judge_calibration.tex`` (tab:judge-calibration).

3. ``uv run etd-hub calibrate --llm-raters DEPLOYMENT1 DEPLOYMENT2``
   fills the same blinded sheets with two OTHER LLMs (same rubric, same
   question/references/answer inputs) and writes the consensus table
   ``docs/tables/judge_consensus_llm.tex``. This is an inter-LLM robustness
   check, NOT a calibration against domain-expert judgement — LLM raters share
   biases with the judge, so keep the human-expert path for the paper's
   calibration claim.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import DATA_DIR, ENV_PATH, JUDGE_MODEL, REPO_ROOT
from .data import is_platform_test_title, load_splits, platform_test_question_ids
from .evaluate import _chat_with_retry, build_eval_tasks, parse_judge_json
from .prompts import JUDGE_RUBRIC
from .stats import load_cache_entries
from .tables import TABLES_DIR, classify_model

CALIB_DIR = DATA_DIR / "calibration"
DIMENSIONS = ["ethical_grounding", "legal_grounding", "specificity", "communication_style", "overall"]
DIMENSION_LABELS = {"ethical_grounding": r"Ethical grounding", "legal_grounding": r"Legal grounding",
                    "specificity": r"Specificity", "communication_style": r"Communication style",
                    "overall": r"Overall"}
BANDS = [("low", 1, 4), ("mid", 4, 7), ("high", 7, 11)]  # judge-overall bands: [1,4) [4,7) [7,10]


def band_of(overall: float) -> str:
    """Judge-overall score band (low / mid / high) used for stratification."""
    for name, lo, hi in BANDS:
        if lo <= overall < hi:
            return name
    return "mid"


def _task_references(data_dir: Path) -> dict:
    """question_id -> the same reference answers the judge saw (rebuilt from the splits)."""
    splits = load_splits(data_dir)
    tasks = build_eval_tasks(pd.concat([splits["valid"], splits["test"]]))
    return {t["question_id"]: t for t in tasks}


def build_sample(cache_path: Path, n: int = 60, n_anchors: int = 6, seed: int = 42,
                 data_dir: Path = DATA_DIR) -> dict:
    """Draw the stratified calibration sample from the eval cache.

    Stratification: arm x condition x judge-overall band (temperature 0 only, so
    near-duplicate generations at other temperatures are not sampled twice).
    Within each arm the budget is spread over its conditions, and picks rotate
    through the bands so the whole score range is covered. Expert-written
    answers from the test split are added as anchors (scored by the experts
    only; they anchor the top of the scale and are excluded from judge-vs-expert
    statistics because the judge never scored them).
    """
    entries = [e for e in load_cache_entries(cache_path)
               if e.get("temperature") == 0.0 and e.get("scores", {}).get("overall") is not None
               and e["question_id"] not in platform_test_question_ids(data_dir)]
    tasks = _task_references(data_dir)

    strata = {}  # (arm, condition, band) -> [entries]
    for e in entries:
        arm = classify_model(e["model"])
        if arm is None:
            continue
        strata.setdefault((arm, e["condition"], band_of(e["scores"]["overall"])), []).append(e)

    rng = random.Random(seed)
    picked = []
    arms = sorted({arm for arm, _, _ in strata})
    band_cycles = [("low", "mid", "high"), ("mid", "high", "low"), ("high", "low", "mid")]
    for arm in arms:
        conds = sorted({c for a, c, _ in strata if a == arm})
        budget = max(len(conds), n // len(arms))  # every condition of the arm gets >=1 item
        pick_of_cond = {}  # rotate the band preference per pick so mid-band items are sampled too
        for i in range(budget):
            cond = conds[i % len(conds)]
            j = pick_of_cond.get(cond, 0)
            pick_of_cond[cond] = j + 1
            for band in band_cycles[j % 3]:
                pool = strata.get((arm, cond, band))
                if pool:
                    picked.append(pool.pop(rng.randrange(len(pool))))
                    break

    anchors = []
    test = load_splits(data_dir)["test"]
    anchor_pool = test[test["answer_description"].notna()
                       & ~test["question_title"].map(is_platform_test_title)].to_dict("records")
    rng.shuffle(anchor_pool)
    for r in anchor_pool[:n_anchors]:
        anchors.append(r)

    items = ([{"item_id": f"cal_{i:03d}", "type": "generated", "model": e["model"], "condition": e["condition"],
               "question_id": e["question_id"], "answer": e["answer"], "judge": e["scores"]}
              for i, e in enumerate(picked, 1)]
             + [{"item_id": f"cal_{i:03d}", "type": "expert_anchor", "model": None, "condition": None,
                 "question_id": r["question_id"], "answer": r["answer_description"], "judge": None}
                for i, r in enumerate(anchors, len(picked) + 1)])
    rng.shuffle(items)  # blind order: anchors must not be identifiable by position
    for i, it in enumerate(items, 1):  # renumber after the shuffle
        it["item_id"] = f"cal_{i:03d}"
    return {"items": items, "tasks": tasks}


def write_sample(cache_path: Path, n: int, n_anchors: int, seed: int, data_dir: Path, out_dir: Path = CALIB_DIR) -> dict:
    """Build the sample and write the blinded expert sheets, the key and the codebook."""
    sample = build_sample(cache_path, n, n_anchors, seed, data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def render_row(it: dict) -> dict:
        task = sample["tasks"].get(it["question_id"], {})
        refs = it.get("refs") or task.get("references") or []
        if it["type"] == "expert_anchor":  # the anchor itself must not appear among its references
            refs = [r for r in refs if r != it["answer"]]
        return {"item_id": it["item_id"],
                "question_title": task.get("question_title", ""),
                "question_body": task.get("question_body", ""),
                "references": "\n\n---\n\n".join(refs),
                "answer": it["answer"],
                **{d: "" for d in DIMENSIONS}}

    rows = [render_row(it) for it in sample["items"]]
    for expert in (1, 2):
        path = out_dir / f"sample_expert{expert}.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"wrote {path} ({len(rows)} items) — expert {expert} fills the five score columns")

    key_path = out_dir / "sample_key.json"
    key_path.write_text(json.dumps(
        {it["item_id"]: {"type": it["type"], "model": it["model"], "condition": it["condition"],
                         "judge": it["judge"]} for it in sample["items"]}, indent=2))
    print(f"wrote {key_path} (blinded key — do not show the experts)")

    (out_dir / "codebook.md").write_text(
        "# Judge-calibration scoring instructions\n\n"
        "You are scoring answers posted on EDT-HUB, an expert community platform where specialists in AI\n"
        "ethics, law, social science and industry discuss real AI-deployment case studies. Each sheet lists\n"
        f"{len(rows)} answers; for each, read the question, the expert reference answers and the answer itself,\n"
        "then score FIVE dimensions from 1 (poor) to 10 (excellent), as integers, in the five empty columns.\n"
        "You do not know (and should not try to guess) who or what wrote each answer; score only what the text\n"
        "does. Judge the answer as a forum post: do not reward length, headings or report-style formatting per\n"
        "se, and do not penalise a conversational tone or moderate length.\n\n"
        "The dimensions (identical to the rubric the automated judge uses):\n\n"
        + JUDGE_RUBRIC.split("Compare the candidate")[1].split("Return ONLY")[0].strip().replace("- ", "* ")
        + "\n\nSome answers were written by human community members; most were not. Return the completed CSV.\n",
        encoding="utf-8")
    print(f"wrote {out_dir / 'codebook.md'}")
    return sample


# --- agreement statistics ------------------------------------------------------

def weighted_kappa(x, y, k: int = 10) -> float:
    """Quadratic-weighted Cohen's kappa for ordinal ratings on a 1..k scale."""
    O = np.zeros((k, k))
    for a, b in zip(x, y):
        O[int(a) - 1, int(b) - 1] += 1
    n = O.sum()
    if n == 0:
        return float("nan")
    E = np.outer(O.sum(axis=1), O.sum(axis=0)) / n
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    denom = (w * E).sum()
    if denom == 0:  # degenerate: one rater constant and always equal
        return float("nan")
    return float(1 - (w * O).sum() / denom)


def agreement_stats(x, y) -> dict:
    """kappa_w, Spearman rho and MAE between two rating vectors (NaN-safe)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rho = spearmanr(x, y).statistic if len(x) > 2 else float("nan")
    return {"kappa_w": round(weighted_kappa(x, y), 3),
            "rho": round(float(rho), 3) if np.isfinite(rho) else None,
            "mae": round(float(np.abs(x - y).mean()), 2)}


def render_calibration_table(stats: dict, n_generated: int, n_anchors: int, judge_model: str,
                             rater_desc: str = r"two domain experts (E1, E2), blind to condition",
                             label: str = "tab:judge-calibration") -> str:
    """The calibration/consensus table: agreement per dimension and rater pair."""
    pairs = ["E1-E2", "J-E1", "J-E2"]
    lines = [
        r"\begin{table}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.2}",
        rf"\caption{{Calibration of the LLM judge (\texttt{{{judge_model}}}) against {rater_desc}, "
        rf"on a stratified sample of {n_generated} generated answers plus {n_anchors} "
        r"expert-written anchors (anchors enter E1--E2 only). Quadratic-weighted Cohen's $\kappa$ "
        r"($\kappa_w$), Spearman $\rho$ and mean absolute error (MAE) per rubric dimension; "
        r"$\kappa_w \geq 0.6$ and $\rho \geq 0.7$ are the usual acceptance thresholds.}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{@{}l" + " rrr" * len(pairs) + r"@{}}", r"\toprule",
        r" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{p}}}" for p in pairs) + r" \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
        r"\textbf{Dimension} & " + " & ".join([r"$\kappa_w$ & $\rho$ & MAE"] * len(pairs)) + r" \\",
        r"\midrule",
    ]
    for dim in DIMENSIONS:
        cells = []
        for p in pairs:
            s = stats[dim][p]
            cells += [f"{s['kappa_w']:.2f}", "---" if s["rho"] is None else f"{s['rho']:.2f}", f"{s['mae']:.2f}"]
        lines.append(rf"{DIMENSION_LABELS[dim]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def import_scores(e1_path: Path, e2_path: Path, key_path: Path = CALIB_DIR / "sample_key.json",
                  out_path: Path = TABLES_DIR / "judge_calibration.tex",
                  rater_desc: str = r"two domain experts (E1, E2), blind to condition",
                  label: str = "tab:judge-calibration") -> dict:
    """Validate the filled expert sheets, compute agreement, write the LaTeX table."""
    key = json.loads(Path(key_path).read_text())
    sheets = {}
    for name, path in (("E1", e1_path), ("E2", e2_path)):
        df = pd.read_csv(path)
        missing = df[df[DIMENSIONS].isna().any(axis=1)]
        if len(missing):
            raise ValueError(f"{path}: {len(missing)} items have missing scores "
                             f"({missing['item_id'].tolist()[:5]}...) — every item needs all five dimensions")
        bad = df[((df[DIMENSIONS] < 1) | (df[DIMENSIONS] > 10)).any(axis=1)]
        if len(bad):
            raise ValueError(f"{path}: scores outside 1-10 ({bad['item_id'].tolist()[:5]}...)")
        sheets[name] = {row["item_id"]: {d: int(row[d]) for d in DIMENSIONS} for _, row in df.iterrows()}
    if set(sheets["E1"]) != set(sheets["E2"]):
        raise ValueError("the two sheets cover different item ids")

    stats = {}
    for dim in DIMENSIONS:
        e1_all = [sheets["E1"][i][dim] for i in sorted(sheets["E1"])]
        e2_all = [sheets["E2"][i][dim] for i in sorted(sheets["E1"])]
        stats[dim] = {"E1-E2": agreement_stats(e1_all, e2_all)}
        gen_ids = [i for i in sorted(sheets["E1"]) if key[i]["type"] == "generated" and key[i]["judge"]]
        for name, vec_all in (("E1", e1_all), ("E2", e2_all)):
            by_id = [sheets[name][i][dim] for i in gen_ids]
            judge = [key[i]["judge"][dim] for i in gen_ids]
            stats[dim][f"J-{name}"] = agreement_stats(judge, by_id)

    n_generated = sum(1 for v in key.values() if v["type"] == "generated")
    n_anchors = len(key) - n_generated
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_calibration_table(stats, n_generated, n_anchors, JUDGE_MODEL, rater_desc, label),
                        encoding="utf-8")
    print(f"wrote {out_path}")
    print("\nagreement summary (kappa_w / rho / MAE):")
    for dim in DIMENSIONS:
        row = " | ".join(f"{p}: {stats[dim][p]['kappa_w']}/{stats[dim][p]['rho']}/{stats[dim][p]['mae']}"
                         for p in ("E1-E2", "J-E1", "J-E2"))
        print(f"  {dim:<22} {row}")
    worst = min((stats[d][p]["kappa_w"], d, p) for d in DIMENSIONS for p in ("J-E1", "J-E2"))
    print(f"\nlowest judge-rater kappa_w: {worst[0]:.2f} ({worst[1]}, {worst[2]}) "
          f"— {'above' if worst[0] >= 0.6 else 'below'} the 0.6 acceptance threshold")
    return stats


def _rate_item(client, deployment: str, row: pd.Series) -> dict:
    """One LLM rater's verdict for one blinded item (same rubric and inputs as the judge)."""
    refs = str(row["references"])
    user = (f"# Question: {row['question_title']}\n\n{row['question_body']}\n\n"
            f"# Expert reference answers\n{refs}\n\n# Candidate answer to evaluate\n{row['answer']}")
    messages = [{"role": "system", "content": JUDGE_RUBRIC}, {"role": "user", "content": user}]
    for attempt in range(2):  # one retry for unparseable/invalid verdicts
        resp = _chat_with_retry(client, model=deployment, messages=messages)
        verdict = parse_judge_json(resp.choices[0].message.content or "") or {}
        if all(isinstance(verdict.get(d), (int, float)) and 1 <= verdict[d] <= 10 for d in DIMENSIONS):
            return {d: int(verdict[d]) for d in DIMENSIONS}
    raise ValueError(f"{deployment}: unparseable or out-of-range verdict for {row['item_id']}: {verdict}")


def llm_raters(deployments: list[str], sheet_path: Path = CALIB_DIR / "sample_expert1.csv",
               cache_path: Path = CALIB_DIR / "llm_rater_cache.json") -> list[Path]:
    """Fill the blinded sheets with LLM raters (same rubric and inputs as the judge).

    Each deployment scores every item at its default temperature; ratings are
    cached by model x item so re-runs never re-bill. Writes one filled sheet
    per deployment (``sample_llm{1,2,...}.csv``). With two raters the
    inter-LLM consensus table is written as well; with one, pair the sheet
    with a human sheet via ``--import``.
    """
    from .azure_client import connect_client, deployment_id, probe_deployment  # late import: avoids a cycle at module load

    client, _ = connect_client(ENV_PATH)
    for m in deployments:
        if not probe_deployment(client, deployment_id(m)):
            raise RuntimeError(f"no chat deployment for rater '{m}' on this endpoint — deploy it first")

    df = pd.read_csv(sheet_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    out_paths = []
    for i, model in enumerate(deployments, 1):
        fresh = 0
        for _, row in df.iterrows():
            key = f"{model}|{row['item_id']}"
            if key not in cache:
                cache[key] = _rate_item(client, deployment_id(model), row)
                fresh += 1
                if fresh % 10 == 0:  # crash-safe: keep finished ratings on outages
                    cache_path.write_text(json.dumps(cache, indent=2))
        cache_path.write_text(json.dumps(cache, indent=2))
        scored = df.copy()
        for d in DIMENSIONS:
            scored[d] = [cache[f"{model}|{iid}"][d] for iid in df["item_id"]]
        out = CALIB_DIR / f"sample_llm{i}.csv"
        scored.to_csv(out, index=False)
        out_paths.append(out)
        print(f"wrote {out} ({len(scored)} items, {fresh} newly rated)")

    if len(out_paths) == 2:
        import_scores(out_paths[0], out_paths[1],
                      out_path=TABLES_DIR / "judge_consensus_llm.tex",
                      rater_desc=r"two independent LLM raters (E1, E2), blind to condition and "
                                 r"sharing the judge's rubric (inter-LLM consensus, not "
                                 r"domain-expert calibration)",
                      label="tab:judge-consensus-llm")
    else:
        print("one rater scored — pair its sheet with a human sheet via:")
        print("  uv run etd-hub calibrate --import --e1 data/calibration/sample_expert1.csv "
              f"--e2 {out_paths[0]} --rater-desc '...' ")
    return out_paths


def main(argv: list[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Judge calibration: sample answers for blind expert scoring, then measure agreement.")
    ap.add_argument("--sample", action="store_true", help="Draw the stratified sample and write the blinded expert sheets")
    ap.add_argument("--import", dest="do_import", action="store_true", help="Score the filled sheets and write the LaTeX table")
    ap.add_argument("--llm-raters", nargs="+", metavar="DEPLOYMENT", help="Fill sheets with LLM raters (deployments on the Azure endpoint)")
    ap.add_argument("--n", type=int, default=60, help="Sample size for generated answers (default: 60)")
    ap.add_argument("--anchors", type=int, default=6, help="Expert-written anchor answers to include (default: 6)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--e1", type=Path, default=CALIB_DIR / "sample_expert1.csv", help="Filled sheet of rater 1 (for --import)")
    ap.add_argument("--e2", type=Path, default=CALIB_DIR / "sample_llm1.csv", help="Filled sheet of rater 2 (for --import)")
    ap.add_argument("--rater-desc", default=r"two domain experts (E1, E2), blind to condition",
                    help="How the caption describes the raters (for --import)")
    ap.add_argument("--label", default="tab:judge-calibration", help="LaTeX label of the table (for --import)")
    ap.add_argument("--out", type=Path, default=TABLES_DIR / "judge_calibration.tex", help="Output .tex path (for --import)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)

    actions = [bool(args.sample), bool(args.do_import), bool(args.llm_raters)]
    if sum(actions) != 1:
        ap.error("pass exactly one of --sample, --import or --llm-raters")
    if args.sample:
        write_sample(args.data_dir / "llm_eval_cache.json", args.n, args.anchors, args.seed, args.data_dir)
    elif args.llm_raters:
        llm_raters(args.llm_raters)
    else:
        import_scores(args.e1, args.e2, out_path=args.out, rater_desc=args.rater_desc, label=args.label)


if __name__ == "__main__":
    main()
