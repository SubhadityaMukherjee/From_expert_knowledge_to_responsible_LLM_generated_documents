"""ETD-HUB study code: LLM-generated AI-ethics answers on expert forum QA.

Pipeline stages, each runnable via the `etd-hub` CLI (see README.md):

1. `data.prepare_data`   — Excel export -> QA pairs -> train/valid/test splits
2. `finetune`            — v2 fine-tune: chat-format SFT datasets + Azure job
3. `finetune_v3`         — v3 fine-tune: filtered answers + rationale turns
4. `evaluate`            — baseline/fine-tuned eval grid (ROUGE + LLM judge + lexicons)
5. `review`              — qualitative side-by-side review from the eval cache
6. `experiment_log`      — regenerate EXPERIMENTS.md from the study trackers

`notebooks/merge_etd_hub.ipynb` is the archived record of the study as it was
run; this package is the maintained implementation of the same code.
"""

__version__ = "0.1.0"
