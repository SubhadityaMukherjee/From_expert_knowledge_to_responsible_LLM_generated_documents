"""Command-line entry point: `etd-hub <command>` (see README.md for examples)."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="etd-hub",
        description="ETD-HUB study: LLM-generated AI-ethics answers on expert forum QA.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare-data", help="Excel export -> QA pairs -> train/valid/test JSONL splits")
    sub.add_parser("lexicons", help="Lexicon metrics for a text file, or per split (dataset reference levels)")
    sub.add_parser("evaluate", help="Evaluation grid: ROUGE + LLM judge + lexicons, cached in data/llm_eval_cache.json")
    sub.add_parser("finetune", help="Fine-tune v2: chat-format SFT datasets + Azure AI Foundry job")
    sub.add_parser("finetune-v3", help="Fine-tune v3: filtered answers + rationale turns + Azure AI Foundry job")
    sub.add_parser("review", help="Qualitative side-by-side review from the eval cache")
    sub.add_parser("stats", help="Wilcoxon vs baseline (Holm-Bonferroni) + bootstrap CIs from the eval cache")
    sub.add_parser("tables", help="Render the paper's LaTeX result tables from the eval cache")
    sub.add_parser("calibrate", help="Judge calibration: blinded expert sheets (--sample) then agreement tables (--import)")
    sub.add_parser("experiment-log", help="Regenerate EXPERIMENTS.md from the study trackers")
    sub.add_parser("train-lora", help="LoRA fine-tune of an open-weight model (requires the 'lora' extra)", add_help=False)
    # each stage module owns its flags; the dispatcher only picks the command
    args, rest = parser.parse_known_args()

    # train-lora imports torch/transformers, so import it only when requested
    if args.command == "train-lora":
        from . import train_lora
        train_lora.main(rest)
        return

    from . import calibrate, data, evaluate, experiment_log, finetune, finetune_v3, lexicon_metrics, review, stats, tables

    {"prepare-data": data,
     "lexicons": lexicon_metrics,
     "evaluate": evaluate,
     "finetune": finetune,
     "finetune-v3": finetune_v3,
     "review": review,
     "stats": stats,
     "tables": tables,
     "calibrate": calibrate,
     "experiment-log": experiment_log}[args.command].main(rest)
