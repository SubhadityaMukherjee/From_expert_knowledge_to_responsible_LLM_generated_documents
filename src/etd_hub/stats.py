"""Significance tests and bootstrap CIs over the per-question eval cache.

Each condition is compared with the same model's zero-shot baseline using
paired Wilcoxon signed-rank tests over questions, with Holm-Bonferroni
correction across conditions within each (model, temperature, metric) family.
Every reported mean (and mean difference) carries a 95% bootstrap confidence
interval obtained by resampling questions.

Reads `data/llm_eval_cache.json` and keeps only entries generated AND judged
under the current PROMPT_VERSION/JUDGE_VERSION (stricter than `review`, which
also shows re-judged old prompts — mixing prompt versions inside one test
family would compare apples to oranges). Writes:

- `data/<prefix>_means.csv`    mean + 95% bootstrap CI per (model, condition, temperature, metric)
- `data/<prefix>_wilcoxon.csv` paired tests vs the baseline, Holm-corrected per family

Run:
    uv run etd-hub stats                                # t=0, baseline zero_shot
    uv run etd-hub stats --temperatures 0.0 0.5 1.0     # each temperature = its own family
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .config import DATA_DIR, JUDGE_VERSION, PROMPT_VERSION
from .data import platform_test_question_ids
from .evaluate import ROUGE_METRICS

JUDGE_METRICS = ["ethical_grounding", "legal_grounding", "specificity", "communication_style", "overall"]
LEXICON_METRICS = ["empathy", "creativity", "tone_sensitivity"]
METRICS = JUDGE_METRICS + ROUGE_METRICS + LEXICON_METRICS


def load_cache_entries(cache_path: Path, prompt_version: str = PROMPT_VERSION, judge_version: str = JUDGE_VERSION) -> list[dict]:
    """Eval-cache entries generated and judged under the given versions.

    Entries with errors, stale prompt versions or stale judge scores are
    skipped: their metrics are not comparable with current ones.
    """
    cache = json.loads(Path(cache_path).read_text())
    return [e for e in cache.values()
            if "error" not in e
            and e.get("prompt_version") == prompt_version
            and e.get("judge_version") == judge_version]


def build_per_question_frame(entries: list[dict]) -> pd.DataFrame:
    """One row per cache entry: model x condition x temperature x question -> metrics."""
    rows = []
    for e in entries:
        rows.append({
            "model": e["model"], "condition": e["condition"],
            "temperature": e["temperature"], "question_id": e["question_id"],
            **(e.get("scores") or {}), **(e.get("rouge") or {}), **(e.get("lexicon") or {}),
        })
    df = pd.DataFrame(rows)
    return df[[c for c in ["model", "condition", "temperature", "question_id"] + METRICS if c in df.columns]]


def bootstrap_mean_ci(values, n_boot: int = 10000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean, resampling the sampled units.

    The units here are questions (the independence unit of the study), and the
    fixed seed makes every CI use the same resample indices per group size, so
    CIs of different conditions are effectively paired.
    """
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return round(float(lo), 4), round(float(hi), 4)


def holm_bonferroni(pvals: list[float | None]) -> list[float | None]:
    """Holm-Bonferroni adjusted p-values (step-down); NaN/None stay unadjusted."""
    idx = [i for i, p in enumerate(pvals) if p is not None and not np.isnan(p)]
    m = len(idx)
    out = [None] * len(pvals)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: pvals[i])):
        running = max(running, (m - rank) * pvals[i])
        out[i] = min(1.0, running)
    return out


def means_with_ci(df: pd.DataFrame, metrics: list[str], n_boot: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Mean and 95% bootstrap CI (resampled questions) per cell of the grid."""
    rows = []
    for (model, cond, temp), g in df.groupby(["model", "condition", "temperature"]):
        for metric in metrics:
            v = g[metric].dropna() if metric in g.columns else pd.Series(dtype=float)
            if len(v) == 0:
                continue
            lo, hi = bootstrap_mean_ci(v.to_numpy(), n_boot, seed)
            rows.append({"model": model, "condition": cond, "temperature": temp, "metric": metric,
                         "mean": round(float(v.mean()), 4), "ci95_low": lo, "ci95_high": hi,
                         "n_questions": int(len(v))})
    return pd.DataFrame(rows)


def wilcoxon_vs_baseline(df: pd.DataFrame, metrics: list[str], baseline: str = "zero_shot",
                         n_boot: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank tests of every condition vs the baseline.

    Pairs are questions scored under both the condition and the baseline (same
    model, same temperature); zero differences are dropped (scipy's 'wilcox'
    method). Holm-Bonferroni correction is applied across conditions within
    each (model, temperature, metric) family.
    """
    rows = []
    for (model, temp), g in df.groupby(["model", "temperature"]):
        base = g[g["condition"] == baseline]
        if base.empty:
            continue
        base_by_q = base.set_index("question_id")
        for metric in metrics:
            if metric not in g.columns:
                continue
            fam = []
            for cond in sorted(c for c in g["condition"].unique() if c != baseline):
                o = g[g["condition"] == cond].set_index("question_id")[metric].dropna()
                b = base_by_q[metric].dropna()
                common = o.index.intersection(b.index)
                diff = (o.loc[common] - b.loc[common]).to_numpy(dtype=float)
                row = {"model": model, "condition": cond, "baseline": baseline, "temperature": temp,
                       "metric": metric, "n_pairs": int(len(common)),
                       "mean_diff": round(float(diff.mean()), 4) if len(common) else None}
                if len(common) and row["mean_diff"] is not None:
                    row["diff_ci95_low"], row["diff_ci95_high"] = bootstrap_mean_ci(diff, n_boot, seed)
                if len(diff[diff != 0]) >= 2:  # wilcoxon needs >=2 non-zero pairs
                    res = wilcoxon(o.loc[common], b.loc[common], zero_method="wilcox")
                    row["statistic"] = round(float(res.statistic), 4)
                    row["p_value"] = float(res.pvalue)
                else:
                    row["statistic"], row["p_value"] = None, None
                fam.append(row)
            for row, p_adj in zip(fam, holm_bonferroni([r["p_value"] for r in fam])):
                row["p_holm"] = p_adj
                row["significant_0.05"] = bool(p_adj is not None and p_adj < 0.05)
            rows.extend(fam)
    return pd.DataFrame(rows)


def run_stats(cache_path: Path, temperatures: list[float], baseline: str = "zero_shot",
              n_boot: int = 10000, seed: int = 42, csv_prefix: str = "stats",
              data_dir: Path = DATA_DIR, prompt_version: str = PROMPT_VERSION,
              judge_version: str = JUDGE_VERSION) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full stage: eval cache -> means+CI table and Wilcoxon table (+ CSVs)."""
    entries = load_cache_entries(cache_path, prompt_version, judge_version)
    test_qids = platform_test_question_ids(data_dir)
    entries = [e for e in entries if e["question_id"] not in test_qids]  # placeholder threads are not eval material
    if not entries:
        raise RuntimeError(
            f"no eval-cache entries under prompt {prompt_version} / judge {judge_version} — "
            "run `uv run etd-hub evaluate` first (the versions bump when prompts/rubric change)")
    df = build_per_question_frame(entries)
    temperatures = [t for t in temperatures if t in set(df["temperature"])]
    if not temperatures:
        raise RuntimeError(f"no cached entries at temperatures {temperatures} — check --temperatures")

    means = means_with_ci(df, METRICS, n_boot, seed)
    wilcox = wilcoxon_vs_baseline(df[df["temperature"].isin(temperatures)], METRICS, baseline, n_boot, seed)

    for name, table in [(f"{csv_prefix}_means.csv", means), (f"{csv_prefix}_wilcoxon.csv", wilcox)]:
        out_path = Path(data_dir) / name
        table.to_csv(out_path, index=False)
        print(f"wrote {out_path} ({len(table)} rows)")
    return means, wilcox


def main(argv: list[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Paired Wilcoxon tests vs the baseline + bootstrap CIs from the eval cache.")
    ap.add_argument("--baseline", default="zero_shot", help="Condition every other condition is compared with (default: zero_shot)")
    ap.add_argument("--temperatures", nargs="+", type=float, default=[0.0], help="Temperatures to compare (default: 0.0)")
    ap.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples for the CIs (default: 10000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--csv-prefix", default="stats", help="Output files data/<prefix>_means.csv / <prefix>_wilcoxon.csv")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args(argv)

    _, wilcox = run_stats(args.data_dir / "llm_eval_cache.json", args.temperatures, args.baseline,
                          args.bootstrap, args.seed, args.csv_prefix, args.data_dir)

    sig = wilcox[wilcox["significant_0.05"] == True]  # noqa: E712 (NaN-safe boolean filter)
    print(f"\n{len(wilcox)} comparisons, {len(sig)} significant after Holm-Bonferroni (alpha=0.05)")
    if len(sig):
        cols = ["model", "condition", "metric", "n_pairs", "mean_diff", "diff_ci95_low", "diff_ci95_high", "p_holm"]
        print(sig[cols].to_string(index=False))


if __name__ == "__main__":
    main()
