"""Fine-tuning v2 — direct SFT on expert answers (style-mimicry baseline).

Converts the train/valid splits to OpenAI chat-format records (system = the
expert case study, user = question, assistant = expert answer), uploads them
and submits supervised fine-tuning jobs on Azure AI Foundry. Job ids are
persisted to `data/ft_jobs.json`, so polling survives restarts and jobs are
never re-submitted or files re-uploaded on re-runs.

v2 collapsed into one-line forum pastiche (it mimics the style of 411 mostly
short answers) — kept as the style-mimicry baseline; see finetune_v3 for the
construction-first variant that fixed it.

Run (submit is opt-in; without it the stage only reports known jobs):
    uv run etd-hub finetune                 # write datasets + report known jobs
    uv run etd-hub finetune --submit        # upload + submit + poll until done
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
from openai import APIConnectionError, OpenAI

from .azure_client import connect_client
from .config import DATA_DIR, ENV_PATH, FT_EPOCHS, MIN_VOTE_SCORE, ft_model
from .data import load_splits
from .prompts import legacy_system_prompt


def to_chat_records(split_df: pd.DataFrame, min_vote_score: int = 0) -> list[dict]:
    """Convert a QA split to OpenAI chat-format fine-tuning records.

    system = theme context (the expert case study), user = question title + body,
    assistant = expert answer. Rows below `min_vote_score` and rows without
    answer text are skipped.
    """
    records = []
    for _, r in split_df.iterrows():
        if r["vote_score"] < min_vote_score or pd.isna(r["answer_description"]):
            continue
        records.append({"messages": [
            {"role": "system", "content": legacy_system_prompt(r["theme_name"], r["theme_description"])},
            {"role": "user", "content": f"{r['question_title']}\n\n{r['question_body']}"},
            {"role": "assistant", "content": r["answer_description"]},
        ]})
    return records


def write_ft_datasets(splits: dict[str, pd.DataFrame], data_dir: Path, min_vote_score: int = 0) -> tuple[Path, Path]:
    """Write the train/valid fine-tuning files `ft_train.jsonl` / `ft_valid.jsonl`.

    Returns:
        (train_path, valid_path) of the written JSONL files.
    """
    ft_train = to_chat_records(splits["train"], min_vote_score)
    ft_valid = to_chat_records(splits["valid"], min_vote_score)
    print(f"train records: {len(ft_train)} (all answers) / {len(to_chat_records(splits['train'], 1))} (vote_score >= 1)")
    print(f"valid records: {len(ft_valid)}")

    train_path = Path(data_dir) / "ft_train.jsonl"
    valid_path = Path(data_dir) / "ft_valid.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ft_train))
    valid_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ft_valid))
    print(f"wrote {train_path} and {valid_path}")
    return train_path, valid_path


def wait_for_file(client: OpenAI, file_id: str, timeout_minutes: int = 30) -> None:
    """Block until Azure finishes processing an uploaded fine-tune file.

    Azure file imports are async: a job can only reference a processed file.
    Raises RuntimeError on error/deleted status and TimeoutError when the
    deadline passes.
    """
    deadline = time.time() + timeout_minutes * 60
    while time.time() < deadline:
        f = client.files.retrieve(file_id)
        if str(f.status) == "processed":
            print(f"file {file_id}: processed")
            return
        if str(f.status) in {"error", "deleted"}:
            raise RuntimeError(f"file {file_id}: {f.status}")
        print(f"file {file_id}: {f.status} — retry in 10s", flush=True)
        time.sleep(10)
    raise TimeoutError(f"file {file_id} not processed within {timeout_minutes} min")


def submit_finetune_jobs(client: OpenAI, ft_models: list[str], ft_jobs_path: Path, train_path: Path,
                         valid_path: Path, n_epochs: int, submit: bool = True, suffix: str = "edthub") -> dict[str, str]:
    """Submit (at most once per base model) supervised fine-tuning jobs via Foundry.

    Job IDs are persisted to `ft_jobs_path`, so polling survives restarts
    and jobs are never re-submitted or files re-uploaded on re-runs. With
    `submit=False`, only the known jobs are reported.

    Returns:
        Mapping base model -> fine-tune job id.
    """
    ft_jobs = json.loads(Path(ft_jobs_path).read_text()) if Path(ft_jobs_path).exists() else {}
    if not submit:
        print(f"submit=False — pass --submit to submit jobs for {ft_models}.")
        print(f"known jobs: {ft_jobs or 'none yet'}")
        return ft_jobs

    train_file = valid_file = None
    pending = [m for m in ft_models if m not in ft_jobs]  # never re-submit or re-upload on re-runs
    if not pending:
        print(f"fine-tune jobs already submitted: {ft_jobs}")
    else:
        train_file = client.files.create(file=open(train_path, "rb"), purpose="fine-tune")
        valid_file = client.files.create(file=open(valid_path, "rb"), purpose="fine-tune")
        wait_for_file(client, train_file.id)
        wait_for_file(client, valid_file.id)
    for ft_model in ft_models:
        if ft_model in ft_jobs:
            continue
        job = client.fine_tuning.jobs.create(
            model=ft_model,
            training_file=train_file.id,
            validation_file=valid_file.id,
            hyperparameters={"n_epochs": n_epochs},
            suffix=suffix,
        )
        ft_jobs[ft_model] = job.id
        print(f"submitted {ft_model}: {job.id}")
    Path(ft_jobs_path).write_text(json.dumps(ft_jobs, indent=2))
    return ft_jobs


def wait_for_finetuned_models(client: OpenAI, ft_jobs: dict[str, str], wait_minutes: int = 240,
                              poll_seconds: int = 60, enabled: bool = True) -> list[str]:
    """Poll the fine-tune jobs until they finish; return the fine-tuned model ids.

    Transient connection errors are retried (up to 10 times) so network blips
    don't kill the poll. When `enabled` is False or the deadline passes, the
    current status is reported and polling stops. Only jobs that succeeded
    with a fine_tuned_model are returned.
    """
    ft_ready = []
    for base_model, job_id in ft_jobs.items():
        deadline = time.time() + wait_minutes * 60
        failures = 0
        while True:
            try:
                job = client.fine_tuning.jobs.retrieve(job_id)
                failures = 0
            except APIConnectionError:  # transient network blips must not kill the poll
                failures += 1
                if failures > 10:
                    raise
                print(f"status poll failed ({failures}/10) — retry in {poll_seconds}s", flush=True)
                time.sleep(poll_seconds)
                continue
            done = str(job.status) in {"succeeded", "failed", "cancelled"}
            if done or not enabled or time.time() > deadline:
                break
            print(f"{base_model} [{job_id}]: {job.status} — retry in {poll_seconds}s", flush=True)
            time.sleep(poll_seconds)
        print(f"{base_model} [{job_id}]: {job.status}")
        if str(job.status) == "succeeded" and job.fine_tuned_model:
            ft_ready.append(job.fine_tuned_model)
    return ft_ready


def known_ft_models(client: OpenAI, data_dir: Path = DATA_DIR) -> list[str]:
    """Fine-tuned model ids of all succeeded jobs in the v2 and v3 job stores."""
    ids = []
    for jobs_path in (Path(data_dir) / "ft_jobs.json", Path(data_dir) / "ft3_jobs.json"):
        if not jobs_path.exists():
            continue
        for _, jid in json.loads(jobs_path.read_text()).items():
            job = client.fine_tuning.jobs.retrieve(jid)
            if str(job.status) == "succeeded" and job.fine_tuned_model:
                ids.append(job.fine_tuned_model)
    return ids


def main(argv: list[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Fine-tune v2: write chat-format SFT datasets and submit the Azure AI Foundry job.")
    ap.add_argument("--submit", action="store_true", help="Upload datasets and submit the fine-tune job (otherwise report known jobs only)")
    ap.add_argument("--ft-model", default=None, help=f"Base model to fine-tune (default: AZURE_FT_MODEL from .env or {ft_model()})")
    ap.add_argument("--epochs", type=int, default=FT_EPOCHS)
    ap.add_argument("--min-vote-score", type=int, default=MIN_VOTE_SCORE, help="0 = train on all expert answers, 1 = only community-endorsed")
    ap.add_argument("--suffix", default="edthub", help="Job suffix; the fine-tuned model id ends in '.ft-<job>-<suffix>'")
    ap.add_argument("--wait-minutes", type=int, default=240, help="How long to poll for job completion after submitting")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--env-file", type=Path, default=ENV_PATH)
    args = ap.parse_args(argv)

    splits = load_splits(args.data_dir)
    train_path, valid_path = write_ft_datasets(splits, args.data_dir, args.min_vote_score)

    client, _ = connect_client(args.env_file)
    ft_jobs = submit_finetune_jobs(client, [args.ft_model or ft_model()], args.data_dir / "ft_jobs.json",
                                   train_path, valid_path, args.epochs, submit=args.submit, suffix=args.suffix)
    ft_ready = wait_for_finetuned_models(client, ft_jobs, args.wait_minutes, enabled=args.submit)
    if ft_ready:
        print("\nfine-tuned model(s) ready:", ft_ready)
        print("next: create a chat deployment in Azure AI Foundry, then run e.g.")
        print("  uv run etd-hub evaluate --add-known-ft-models --ft-conditions --csv results_ft.csv")
    elif ft_jobs:
        print("no finished jobs yet — re-run this command later (ids in data/ft_jobs.json)")


if __name__ == "__main__":
    main()
