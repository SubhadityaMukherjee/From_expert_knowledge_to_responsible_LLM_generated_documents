"""Study configuration: paths, models, prompt conditions and cache versions.

Edit these once; every stage (baseline grid and fine-tuned comparison) uses the
same MODELS list so results stay comparable. A model needs a chat deployment on
the Azure OpenAI resource — missing ones are probed at runtime and skipped with
a warning until deployed in Azure AI Foundry.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Raw export, splits, caches and result tables live in data/ (gitignored —
# the expert content of the export must not be published).
DATA_DIR = REPO_ROOT / "data"
DEFAULT_EXCEL = DATA_DIR / "etd_hub_export_20261006_101923.xlsx"
ENV_PATH = REPO_ROOT / ".env"

# Only models that can be fine-tuned on this endpoint (OpenAI bases); other
# baselines would break the clean baseline-vs-fine-tuned comparison.
MODELS = ["gpt-4o-mini"]
JUDGE_MODEL = "gpt-5.6-sol"     # LLM-as-judge (reasoning model: default temperature only)
TEMPERATURES = [0.0, 0.5, 1.0]  # generation temperatures compared in the grid

# --- prompt versioning --------------------------------------------------------
# Bump PROMPT_VERSION when generation prompts change (invalidates cached answers)
# and JUDGE_VERSION when the rubric changes (re-scores cached answers).
PROMPT_VERSION = "v3"   # v3: answer-level split changes the train exemplar pool and the eval question set
JUDGE_VERSION = "v2"    # v2: judge told answers are forum posts (criteria unchanged)

CONDITIONS = [
    "zero_shot", "with_expert_context",
    "with_qa_context", "with_expert_and_qa_context",    # in-context QA pairs instead of fine-tuning
    "with_style_guide", "with_style_guide_and_expert",  # explicit answer-construction guide
]
FT_ONLY_CONDITIONS = ["legacy_trained_format"]  # the exact system prompt the v2 fine-tune saw in training
PLAN_THEN_POST = "plan_then_post"               # two-turn protocol matching the v3 training format
QA_CONTEXT_K = 3            # example QA pairs injected for the with_qa_context conditions
QA_CONTEXT_MIN_WORDS = 15   # example answers must be at least this long (skips test posts & one-liners)

# --- fine-tuning (v2: direct SFT, v3: construction-first) ----------------------
FT_MODEL_DEFAULT = "gpt-4o-mini-2024-07-18"  # overridable via AZURE_FT_MODEL in .env
FT_EPOCHS = 1

FT3_MIN_WORDS = 15         # answers shorter than this are style noise (acks, one-liners)
FT3_MAX_PER_QUESTION = 3   # cap per question so dominant threads don't swamp the rest

# model id -> chat deployment name overrides. Azure auto-created deployments
# may truncate long fine-tuned ids ('-edthub'/'-edthub3' deploy as '...-edt')
DEPLOYMENT_ALIASES = {
    # v2 fine-tune on the answer-level split (ftjob-1b9abce0dff64a2f8dee19cde70d93fa, succeeded)
    "gpt-4o-mini-2024-07-18.ft-1b9abce0dff64a2f8dee19cde70d93fa-edthub":
    "gpt-4o-mini-2024-07-18.ft-1b9abce0dff64a2f8dee19cde70d93fa-edt",
    # v3 fine-tune on the answer-level split (ftjob-5438e2fc51984483bdb8bbf7db153da6, succeeded)
    "gpt-4o-mini-2024-07-18.ft-5438e2fc51984483bdb8bbf7db153da6-edthub3":
    "gpt-4o-mini-2024-07-18.ft-5438e2fc51984483bdb8bbf7db153da6-edt",
}

# One-sentence legends attached to every saved results table so the model /
# condition ids stay readable outside the notebook.
MODEL_DESCRIPTIONS = {
    "gpt-4o-mini": "Base model, no fine-tuning.",
    "gpt-4o-mini-2024-07-18.ft-1b9abce0dff64a2f8dee19cde70d93fa-edthub":
    "Fine-tune v2 (answer-level split): direct SFT on all 397 raw train answers (style-mimicry baseline).",
    "gpt-4o-mini-2024-07-18.ft-5438e2fc51984483bdb8bbf7db153da6-edthub3":
    "Fine-tune v3 (answer-level split): 54 filtered answers + style-guide system prompt + generated rationale turns.",
}

CONDITION_DESCRIPTIONS = {
    "zero_shot": "Forum-post context only; the model answers with no extra material.",
    "with_expert_context": "Adds the expert-curated case study (theme description) to the prompt.",
    "with_qa_context": "Adds 3 retrieved train Q/A pairs as examples of how the community answers (in-context, no fine-tuning).",
    "with_expert_and_qa_context": "Adds both the case study and the retrieved example Q/A pairs.",
    "with_style_guide": "Adds the explicit engage->link->ground->position construction guide (no case study).",
    "with_style_guide_and_expert": "Adds the construction guide plus the case study.",
    "legacy_trained_format": "The exact system prompt the v2 fine-tune saw in training (prompt-match control).",
    "plan_then_post": "Two-turn protocol: model drafts its construction plan, then writes the forum post; only the post is scored.",
}


def ft_model() -> str:
    """Base model for supervised fine-tuning (AZURE_FT_MODEL in .env, or the default)."""
    return os.environ.get("AZURE_FT_MODEL", FT_MODEL_DEFAULT)
