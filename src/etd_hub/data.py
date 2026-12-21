"""Data preparation: merge the ETD Hub Excel export into QA pairs and split.

Merge graph (join keys in parentheses):

    Themes (Theme ID) <- Questions (Theme ID, Question ID) <- Answers (Question ID, Answer ID)

Sheets are merged with prefixed columns (`theme_`, `question_`, `answer_`)
so same-named fields don't collide. From the merged frame we build **QA pairs**
(one row per answer) and a train/valid/test split **at the answer level,
stratified by question**: each question's answers are shuffled and dealt to
the splits proportionally, so every question keeps train answers (exemplar and
fine-tuning material) while its other answers become eval references. Splits
are written to `data/etd_qa_<split>.jsonl` and are the input of every later
stage (fine-tuning, evaluation, review).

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
]

SHEET_KEYS = [("Themes", "theme_id"), ("Questions", "question_id"), ("Answers", "answer_id")]

PLATFORM_TEST_RE = re.compile(r"\btest\b", re.I)


def is_platform_test_title(title) -> bool:
    """True for the 'TEST: ...' questions used to kick the platform's tyres.

    These are noise (placeholder bodies, mash text): every stage that computes
    scores — evaluation tasks, stats, tables, calibration sampling — excludes
    them; the raw splits keep them as data.
    """
    return bool(PLATFORM_TEST_RE.search(str(title)))


def platform_test_question_ids(data_dir: Path = DATA_DIR) -> set:
    """Question ids of the platform test posts, read from the split files."""
    ids = set()
    for name in ("train", "valid", "test"):
        path = Path(data_dir) / f"etd_qa_{name}.jsonl"
        if path.exists():
            df = pd.read_json(path, lines=True)
            ids |= set(df[df["question_title"].map(is_platform_test_title)]["question_id"])
    return ids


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
    """Merge the Themes, Questions and Answers sheets into one dataframe.

    Join keys: Theme ID, Question ID (renamed to snake_case).

    Args:
        excel_path: Path to the ETD Hub Excel export.
        how: Merge strategy. 'left' keeps every theme/question even if it has
            no answers; 'inner' keeps only rows that have answers.

    Returns:
        Merged dataframe with prefixed columns from each sheet.
    """
    themes = _prefix_columns(pd.read_excel(excel_path, sheet_name="Themes"), "theme", keep={"theme_id"})
    questions = _prefix_columns(pd.read_excel(excel_path, sheet_name="Questions"), "question", keep={"question_id", "theme_id"})
    answers = _prefix_columns(pd.read_excel(excel_path, sheet_name="Answers"), "answer", keep={"answer_id", "question_id"})

    for name, df, key in [("Themes", themes, "theme_id"), ("Questions", questions, "question_id"), ("Answers", answers, "answer_id")]:
        if not df[key].is_unique:
            raise ValueError(f"{name}: '{key}' is not a unique key")

    merged = (
        themes
        .merge(questions, on="theme_id", how=how)
        .merge(answers, on="question_id", how=how)
    )
    return merged


def print_merge_sanity_checks(excel_path, merged: pd.DataFrame) -> None:
    """Check the left-join merge invariants against the raw sheet row counts.

    Verifies that every answer row of the Answers sheet appears exactly once in
    the merged frame and prints the row counts of all three source sheets.
    """
    sheets = {name: pd.read_excel(excel_path, sheet_name=name) for name in ["Themes", "Questions", "Answers"]}

    print("Sanity checks")
    print("-" * 40)
    for name, s in sheets.items():
        print(f"{name:<10} {len(s):>5} rows")
    print("-" * 40)
    print(f"Rows in merged (left join): {len(merged)}")
    print(f"Rows with an answer:        {merged['answer_id'].notna().sum()}")
    print(f"Answer rows == Answers sheet: {merged['answer_id'].notna().sum() == len(sheets['Answers'])}")
    print(f"Duplicate non-null answers: {merged['answer_id'].dropna().duplicated().sum()}")


def create_qa_training_dataframe(excel_path) -> pd.DataFrame:
    """One row per answer: its question and theme context.

    Collapses the merged dataframe into clean QA pairs for LLM training.
    """
    merged = create_merged_dataframe(excel_path, how="left")
    return merged[merged["answer_id"].notna()].drop_duplicates(subset="answer_id")


def split_train_valid_test(qa_df: pd.DataFrame, valid_frac: float = 0.1, test_frac: float = 0.1, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Split QA pairs at the answer level, stratified by question.

    Each question's answers are shuffled and dealt proportionally to test and
    valid (at least one answer each when the question has enough of them, and
    train always keeps at least one), so every question appears in train and —
    for questions with >=3 answers — in every split. Unlike a question-grouped
    split this deliberately lets the same question occur in train and eval:
    its train answers act as exemplars/fine-tuning material while its other
    answers become eval references.
    """
    parts = {"train": [], "valid": [], "test": []}
    for _, g in qa_df.groupby("question_id"):
        g = g.sample(frac=1.0, random_state=seed)  # shuffle within the question
        n = len(g)
        n_test = max(1 if n >= 3 else 0, round(n * test_frac))
        n_valid = max(1 if n >= 2 else 0, round(n * valid_frac))
        if n_test + n_valid > n - 1:  # train always keeps at least one answer
            n_valid = max(0, n - 1 - n_test)
        parts["test"].append(g.iloc[:n_test])
        parts["valid"].append(g.iloc[n_test:n_test + n_valid])
        parts["train"].append(g.iloc[n_test + n_valid:])
    return {name: pd.concat(dfs) for name, dfs in parts.items()}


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
