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
PROMPT_VERSION = "v2"   # v2: ETD-HUB forum-post context, QA exemplars, style guide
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
MIN_VOTE_SCORE = 0  # toggle: 0 = train on all expert answers, 1 = only community-endorsed (vote_score >= 1)

FT3_MIN_WORDS = 15         # answers shorter than this are style noise (acks, one-liners)
FT3_MAX_PER_QUESTION = 3   # cap per question so dominant threads don't swamp the rest

# model id -> chat deployment name overrides. Azure auto-created deployments
# may truncate long fine-tuned ids (this one deploys as '...-edt', not '...-edthub')
DEPLOYMENT_ALIASES = {
    # v1 fine-tune (deployment deleted)
    "gpt-4o-mini-2024-07-18.ft-92c0dc965b5740e4896aea5b1a1c9b86-edthub":
    "gpt-4o-mini-2024-07-18.ft-92c0dc965b5740e4896aea5b1a1c9b86-edt",
    # v2 fine-tune (assumes Azure truncates '-edthub' -> '-edt' again; adjust if the portal shows otherwise)
    "gpt-4o-mini-2024-07-18.ft-8664f20617114f02961698809a325a89-edthub":
    "gpt-4o-mini-2024-07-18.ft-8664f20617114f02961698809a325a89-edt",
    # v3 fine-tune (ftjob-06e54e37c5f44882aaefee7395e96dec, succeeded, 120,878 trained tokens):
    # deploy it in Azure AI Foundry under the '-edt' name below (<=64 chars), then evaluate it
    "gpt-4o-mini-2024-07-18.ft-06e54e37c5f44882aaefee7395e96dec-edthub3":
    "gpt-4o-mini-2024-07-18.ft-06e54e37c5f44882aaefee7395e96dec-edt",
}

# One-sentence legends attached to every saved results table so the model /
# condition ids stay readable outside the notebook.
MODEL_DESCRIPTIONS = {
    "gpt-4o-mini": "Base model, no fine-tuning.",
    "gpt-4o-mini-2024-07-18.ft-8664f20617114f02961698809a325a89-edthub":
    "Fine-tune v2: direct SFT on all 411 raw train answers (style-mimicry baseline).",
    "gpt-4o-mini-2024-07-18.ft-06e54e37c5f44882aaefee7395e96dec-edthub3":
    "Fine-tune v3: 50 filtered answers + style-guide system prompt + generated rationale (construction) turns.",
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
