"""Data preparation: merge the ETD Hub Excel export into QA pairs and split.

Merge graph (join keys in parentheses):

    Themes (Theme ID) <- Questions (Theme ID, Question ID) <- Answers (Question ID, Answer ID) <- Votes (Answer ID, Vote ID)

Sheets are merged with prefixed columns (`theme_`, `question_`, `answer_`,
`vote_`) so same-named fields don't collide. From the merged frame we build
**QA pairs** (one row per answer, votes aggregated into `vote_score` as a
quality signal) and a train/valid/test split **grouped by `question_id`**, so
all answers to the same question land in the same split (no leakage between
train and eval). Splits are written to `data/etd_qa_<split>.jsonl` and are the
input of every later stage (fine-tuning, evaluation, review).

Run:
    uv run etd-hub prepare-data [--excel PATH] [--out-dir DIR]
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from .config import DEFAULT_EXCEL, DATA_DIR

# Columns kept in the exported split files (theme_description is needed by the
# fine-tuning and expert-context stages).
EXPORT_COLS = [
    "theme_id", "theme_name", "theme_description",
    "theme_problem_category", "theme_model_category", "theme_domain_category",
    "question_id", "question_title", "question_body", "question_language",
    "answer_id", "answer_description", "answer_language", "answer_parent_answer_id",
    "vote_score", "vote_count",
]

SHEET_KEYS = [("Themes", "theme_id"), ("Questions", "question_id"), ("Answers", "answer_id"), ("Votes", "vote_id")]


def _snake(name: str) -> str:
    """Convert a column name like 'File Size (bytes)' to 'file_size_bytes'."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _prefix_columns(df: pd.DataFrame, prefix: str, keep: set[str]) -> pd.DataFrame:
    """Rename columns to '<prefix>_<snake_name>'; key columns in `keep` and names
    that already start with the prefix (e.g. 'Theme Name') are left unprefixed."""
    renamed = {}
    for c in df.columns:
        s = _snake(c)
        renamed[c] = s if s in keep or s.startswith(f"{prefix}_") else f"{prefix}_{s}"
    return df.rename(columns=renamed)


def create_merged_dataframe(excel_path, how: str = "left") -> pd.DataFrame:
    """Merge the Themes, Questions, Answers and Votes sheets into one dataframe.

    Join keys: Theme ID, Question ID, Answer ID (renamed to snake_case).

    Args:
        excel_path: Path to the ETD Hub Excel export.
        how: Merge strategy. 'left' keeps every theme/question/answer even if it
            has no votes; 'inner' keeps only rows that have votes.

    Returns:
        Merged dataframe with prefixed columns from each sheet.
    """
    themes = _prefix_columns(pd.read_excel(excel_path, sheet_name="Themes"), "theme", keep={"theme_id"})
    questions = _prefix_columns(pd.read_excel(excel_path, sheet_name="Questions"), "question", keep={"question_id", "theme_id"})
    answers = _prefix_columns(pd.read_excel(excel_path, sheet_name="Answers"), "answer", keep={"answer_id", "question_id"})
    votes = _prefix_columns(pd.read_excel(excel_path, sheet_name="Votes"), "vote", keep={"vote_id", "answer_id"})

    for name, df, key in [("Themes", themes, "theme_id"), ("Questions", questions, "question_id"), ("Answers", answers, "answer_id"), ("Votes", votes, "vote_id")]:
        if not df[key].is_unique:
            raise ValueError(f"{name}: '{key}' is not a unique key")

    merged = (
        themes
        .merge(questions, on="theme_id", how=how)
        .merge(answers, on="question_id", how=how)
        .merge(votes, on="answer_id", how=how)
    )
    return merged


def print_merge_sanity_checks(excel_path, merged: pd.DataFrame) -> None:
    """Check the left-join merge invariants against the raw sheet row counts.

    Verifies that every vote row of the Votes sheet appears exactly once in the
    merged frame and prints the row counts of all four source sheets.
    """
    sheets = {name: pd.read_excel(excel_path, sheet_name=name) for name in ["Themes", "Questions", "Answers", "Votes"]}

    print("Sanity checks")
    print("-" * 40)
    for name, s in sheets.items():
        print(f"{name:<10} {len(s):>5} rows")
    print("-" * 40)
    print(f"Rows in merged (left join): {len(merged)}")
    print(f"Rows with an answer:        {merged['answer_id'].notna().sum()}")
    print(f"Rows with a vote:           {merged['vote_id'].notna().sum()}")
    print(f"Vote rows == Votes sheet:   {merged['vote_id'].notna().sum() == len(sheets['Votes'])}")
    print(f"Duplicate non-null votes:   {merged['vote_id'].dropna().duplicated().sum()}")


def create_qa_training_dataframe(excel_path) -> pd.DataFrame:
    """One row per answer: its question, theme and aggregated vote score.

    Collapses the vote-duplicated merged dataframe into clean QA pairs for
    LLM training; vote_score (sum of vote values) is a quality signal.
    """
    merged = create_merged_dataframe(excel_path, how="left")

    answers = merged[merged["answer_id"].notna()].drop_duplicates(subset="answer_id")

    vote_agg = (
        merged[merged["vote_id"].notna()]
        .groupby("answer_id", as_index=False)
        .agg(vote_score=("vote_value", "sum"), vote_count=("vote_id", "size"))
    )

    qa = (
        answers
        .drop(columns=[c for c in answers.columns if c.startswith("vote_")])
        .merge(vote_agg, on="answer_id", how="left")
    )
    qa[["vote_score", "vote_count"]] = qa[["vote_score", "vote_count"]].fillna(0).astype(int)
    return qa


def split_train_valid_test(qa_df: pd.DataFrame, valid_frac: float = 0.1, test_frac: float = 0.1, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Split QA pairs into train/valid/test, grouped by question_id so all
    answers to the same question land in the same split (no leakage)."""
    questions = qa_df[["question_id"]].drop_duplicates().sample(frac=1.0, random_state=seed)
    n = len(questions)
    n_test = round(n * test_frac)
    n_valid = round(n * valid_frac)
    test_q = questions.iloc[:n_test]["question_id"]
    valid_q = questions.iloc[n_test:n_test + n_valid]["question_id"]
    return {
        "train": qa_df[qa_df["question_id"].isin(questions.iloc[n_test + n_valid:]["question_id"])],
        "valid": qa_df[qa_df["question_id"].isin(valid_q)],
        "test": qa_df[qa_df["question_id"].isin(test_q)],
    }


def save_splits(splits: dict[str, pd.DataFrame], qa_df: pd.DataFrame, data_dir: Path, export_cols: list[str] = None) -> dict[str, Path]:
    """Verify the splits partition `qa_df` exactly, then write each split to JSONL.

    Args:
        splits: Mapping split name -> dataframe, as returned by `split_train_valid_test`.
        qa_df: The full QA dataframe the splits were built from (for the partition check).
        data_dir: Directory to write `etd_qa_<split>.jsonl` files to.
        export_cols: Columns to keep in the exported files (default EXPORT_COLS).

    Returns:
        Mapping split name -> path of the written file.
    """
    export_cols = export_cols or EXPORT_COLS
    assert sorted(pd.concat(splits.values())["answer_id"]) == sorted(qa_df["answer_id"])

    paths = {}
    for name, split_df in splits.items():
        out_path = Path(data_dir) / f"etd_qa_{name}.jsonl"
        split_df[export_cols].to_json(out_path, orient="records", lines=True, force_ascii=False)
        print(f"{name:<6} {len(split_df):>4} answers, {split_df['question_id'].nunique():>2} questions -> {out_path}")
        paths[name] = out_path
    return paths


def load_splits(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load the `etd_qa_<split>.jsonl` files written by `prepare_data`."""
    data_dir = Path(data_dir)
    splits = {}
    for name in ("train", "valid", "test"):
        path = data_dir / f"etd_qa_{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run `uv run etd-hub prepare-data` first")
        splits[name] = pd.read_json(path, lines=True)
    return splits


def prepare_data(excel_path: Path, data_dir: Path, valid_frac: float = 0.1, test_frac: float = 0.1, seed: int = 42) -> dict[str, Path]:
    """Full stage: Excel export -> QA pairs -> train/valid/test JSONL splits."""
    qa_df = create_qa_training_dataframe(excel_path)
    print(f"QA pairs: {qa_df.shape[0]} answers x {qa_df.shape[1]} columns")
    print(f"Questions covered: {qa_df['question_id'].nunique()}")

    splits = split_train_valid_test(qa_df, valid_frac=valid_frac, test_frac=test_frac, seed=seed)
    return save_splits(splits, qa_df, data_dir)


def main(argv: list[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Merge the ETD Hub Excel export into QA pairs and write train/valid/test JSONL splits.")
    ap.add_argument("--excel", type=Path, default=DEFAULT_EXCEL, help=f"Path to the Excel export (default: {DEFAULT_EXCEL})")
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR, help=f"Directory for etd_qa_<split>.jsonl (default: {DATA_DIR})")
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    prepare_data(args.excel, args.out_dir, args.valid_frac, args.test_frac, args.seed)


if __name__ == "__main__":
    main()
