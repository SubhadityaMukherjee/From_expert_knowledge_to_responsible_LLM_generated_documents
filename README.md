# Ethical LLM Reports on ETD-HUB

Code and evaluation pipeline for the paper ***From expert knowledge to responsible LLM-generated documents***: can LLMs write AI-ethics answers that match what domain experts write on ETD-HUB, an expert community platform where AI-ethics/law/social-science/industry specialists discuss real AI-deployment case studies?

The study compares a base model against the same model fine-tuned on the platform's expert answers, across a grid of prompt conditions on the platform's questions (eval answers held out), scored with ROUGE (overlap with expert references), an LLM-as-judge rubric (ethical grounding, legal grounding, specificity, communication style, overall) and three deterministic lexicon metrics (empathy, creativity, tone sensitivity); conditions are tested against each model's zero-shot baseline with paired Wilcoxon signed-rank tests (Holm–Bonferroni) and bootstrap confidence intervals. `EXPERIMENTS.md` lists every experiment run in order with the key findings.

## Repository structure

```
├── src/etd_hub/            # the study pipeline (runnable via the `etd-hub` CLI)
│   ├── config.py           # study configuration: models, conditions, prompt versions, Azure deployment aliases
│   ├── data.py             # Excel export -> QA pairs -> train/valid/test splits (answer-level, stratified by question)
│   ├── lexicon_metrics.py  # empathy / creativity / tone-sensitivity word-match metrics
│   ├── azure_client.py     # Azure OpenAI client from .env + deployment probing
│   ├── prompts.py          # forum-post context, style guide, judge rubric, condition builder
│   ├── evaluate.py         # the eval grid: generation + ROUGE + LLM judge, disk-cached
│   ├── stats.py            # Wilcoxon vs baseline (Holm-Bonferroni) + bootstrap CIs from the eval cache
│   ├── tables.py           # renders the paper's LaTeX result tables from the eval cache
│   ├── calibrate.py        # judge calibration: blinded expert scoring sheets + agreement table
│   ├── finetune.py         # fine-tune v2: direct SFT on expert answers (style-mimicry baseline)
│   ├── finetune_v3.py      # fine-tune v3: filtered answers + rationale turns (construction-first)
│   ├── review.py           # qualitative side-by-side review from the eval cache
│   ├── experiment_log.py   # the study trackers; renders EXPERIMENTS.md
│   └── train_lora.py       # LoRA SFT of an open-weight model (local or Azure ML)
├── notebooks/
│   └── merge_etd_hub.ipynb # archived record of the full study as it was run
├── scripts/
│   └── finish_calibration.sh # waits for the filled expert sheets, imports + commits the calibration table
├── docs/figures/           # study-architecture figure (TikZ source, PDF, preview)
├── docs/tables/            # rendered LaTeX result tables (etd-hub tables)
├── data/                   # gitignored: raw export, splits, caches, result tables
├── EXPERIMENTS.md          # what was run, in order, and the key findings
└── .env.example            # template for the Azure credentials
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv sync                 # core pipeline (evaluation, Azure fine-tuning, lexicons)
uv sync --extra lora    # additionally: torch/peft/transformers for the open-weight LoRA baseline
```

Then provide three things:

1. **Azure credentials** — `cp .env.example .env` and fill in your Azure OpenAI endpoint, API key and default chat deployment (see [Azure notes](#azure-notes)).
2. **Data export** — the ETD Hub Excel export at `data/etd_hub_export_20261006_101923.xlsx`. The export contains the community's expert content and is kept out of the repository; everything in `data/` is gitignored.
3. **Raw lexicon files** — `lexicon_metrics.py` parses three vocabularies from `data/lexicons/` (also gitignored; sources are listed in that file's docstring and in the error message if a file is missing).

## Running the pipeline

Every stage is a subcommand of the `etd-hub` CLI (installed by `uv sync`); each has `--help`. The stages chain through files in `data/`:

```bash
# 1) merge the export into QA pairs and write the train/valid/test splits
#    (answer-level, stratified by question: every question keeps train answers,
#     its other answers become eval references)
uv run etd-hub prepare-data

# 2) lexicon reference levels on the expert answers per split (or score one text file)
uv run etd-hub lexicons
uv run etd-hub lexicons some_text.txt

# 3) baseline eval grid: MODELS x prompt conditions x temperatures on the eval questions
uv run etd-hub evaluate                          # writes data/results_base.csv
uv run etd-hub evaluate --plan-then-post         # the two-turn protocol (v3's training format)

# 4) fine-tuning on Azure AI Foundry (submit is always opt-in)
uv run etd-hub finetune                          # v2: write chat-format datasets + report known jobs
uv run etd-hub finetune --submit                 # upload + submit + poll (~$2, ~1h for this dataset)
uv run etd-hub finetune-v3 --submit              # v3: filtered answers + rationale turns + submit

# 5) evaluate fine-tuned models once deployed (adds every succeeded job's model)
uv run etd-hub evaluate --add-known-ft-models --ft-conditions --csv results_ft.csv
uv run etd-hub evaluate --add-known-ft-models --plan-then-post --csv results_plan_then_post.csv

# 6) significance tests vs each model's zero-shot baseline (t=0, Holm-Bonferroni
#    across conditions) and means with 95% bootstrap CIs over questions
uv run etd-hub stats                             # writes data/stats_means.csv + stats_wilcoxon.csv

# 7) render the paper's LaTeX result tables from the eval cache
uv run etd-hub tables                            # writes docs/tables/*.tex

# 8) judge calibration: draw the blinded sample, raters score, then measure agreement
uv run etd-hub calibrate --sample                # data/calibration/{sample_expert1,2}.csv + codebook.md (+ hidden sample_key.json)
uv run etd-hub calibrate --llm-raters gpt-5.6-sol # fill a sheet with an LLM rater (data/calibration/sample_llm1.csv)
uv run etd-hub calibrate --import                # agreement table from two filled sheets -> docs/tables/judge_calibration.tex
                                                  # (--e1/--e2 pick the sheets; --rater-desc/--label set the caption)

# 9) qualitative review of cached generations vs expert references
uv run etd-hub review --question-id 35

# open-weight LoRA baseline (needs `uv sync --extra lora`)
uv run etd-hub train-lora --train data/ft_train.jsonl --valid data/ft_valid.jsonl \
    --base-model Qwen/Qwen2.5-0.5B-Instruct --epochs 1 --output models/edthub-ft
```

**Notebook.** `notebooks/merge_etd_hub.ipynb` is the archived record of the study as it was run (every section, including the intermediate previews and the experiment trackers). It runs against the same caches with:

```bash
uv run jupyter lab notebooks/merge_etd_hub.ipynb
```

**Study configuration** (models, prompt conditions, `PROMPT_VERSION`/`JUDGE_VERSION`, deployment aliases, fine-tune caps) lives once in `src/etd_hub/config.py`; the notebook's "Study configuration" cell mirrors it. Bump `PROMPT_VERSION` when generation prompts change (invalidates cached answers) and `JUDGE_VERSION` when the judge rubric changes (re-scores cached answers).

## Azure notes

Everything that calls a model runs against **Azure**, not public APIs. This is a limitation of the funding for this project: the models were only accessible through Azure (Azure OpenAI / Azure AI Foundry), so all results depend on the Azure resources described below:

- **Chat completions (eval grid, judge, rationale generation)** — an **Azure OpenAI** resource. `.env` provides `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_DEPLOYMENT`; every model in `MODELS` plus the judge model needs its own chat deployment on that resource. Undeployed models are probed at startup (`check_deployments`) and skipped with a warning rather than crashing the run.
- **Closed-model fine-tuning** — **Azure AI Foundry** supervised fine-tuning (`client.fine_tuning.jobs`). Job ids are persisted to `data/ft_jobs.json` / `data/ft3_jobs.json`, so jobs are never re-submitted and files never re-uploaded on re-runs; polling survives restarts. After a job succeeds you must create a chat deployment for the fine-tuned model id before it can be evaluated.
- **Deployment-name truncation gotcha** — Azure auto-created deployment names truncate long fine-tuned ids (the `-edthub` suffix deploys as `-edt`). `DEPLOYMENT_ALIASES` in `config.py` maps full model ids to their actual deployment names; check the portal after deploying and add an entry if yours differs.
- **Open-weight LoRA baseline** — `train_lora.py` runs anywhere (locally or on **Azure ML** managed compute; the Azure ML workspace settings are commented in `.env.example`) and writes a merged standalone model to `--output`.
- **Costs & caching** — every generation and every judge score is cached in `data/llm_eval_cache.json` keyed by model × condition × temperature × prompt version × question, so re-runs never re-bill. Fine-tuning costs were ~$2–3 per job on this dataset.

## Results

Result tables are written to `data/results_*.csv` (with model/condition legend columns), significance tests and bootstrap CIs to `data/stats_means.csv` / `data/stats_wilcoxon.csv`, and the raw cache to `data/llm_eval_cache.json`; all are gitignored because they derive from the non-public export. `EXPERIMENTS.md` summarises the study's experiments and findings, including the main result: the style-mimicry fine-tune (v2) collapsed into verdict-only pastiche, while the construction-first fine-tune (v3, style-guide prompt + plan-then-post protocol) preserves depth, and retrieved in-context QA pairs are the strongest condition for the base model.

## Citation

If this code supports your research, please cite the paper:

> ***From expert knowledge to responsible LLM-generated documents*** — full citation (authors, venue, year, DOI) to be added on publication.

## Acknowledgment

ALFIE has received funding by the European Union's Horizon Europe research and innovation programme under Grant Agreement Nº 101177912. The website reflects only the view of the author(s) and the Commission is not responsible for any use that may be made of the information it contains.
