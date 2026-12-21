"""Lexicon match-making metrics for LLM-generated text.

Scores a text against three vocabularies and returns the percentage of its
word tokens found in each:

- empathy:          Empathy Lexicon (Whiteley, Kaggle)
                    https://www.kaggle.com/datasets/georgiwhiteley/empathy-lexicon
- creativity:       Creative Writing Vocabulary (scribd)
                    https://www.scribd.com/document/376474173/Creative-WritingVocabulary-Lists1
- tone_sensitivity: NRC Emotion Lexicon, word-level v0.92 (Mohammad & Turney)
                    https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm

The raw lexicon files are parsed directly from data/lexicons/ (no external
lexicon packages; the directory is gitignored — fetch the files from the
sources above):

- empathy_lexicon.txt                              word,rating CSV  -> words from column 1
- NRC-Emotion-Lexicon-Wordlevel-v0.92.txt          word<TAB>emotion<TAB>flag -> words from column 1
- creativity.txt                                   numbered list -> the word immediately
                                                   after each "N)" marker (definitions ignored)

Run:
    uv run etd-hub lexicons <textfile>          # scores for one text
    uv run etd-hub lexicons                     # per-split table over the expert answers
"""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from .config import DATA_DIR

LEXICON_DIR = DATA_DIR / "lexicons"
EMPATHY_PATH = LEXICON_DIR / "empathy_lexicon.txt"
CREATIVITY_PATH = LEXICON_DIR / "creativity.txt"
NRC_PATH = LEXICON_DIR / "NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"

DATASET_CACHE = DATA_DIR / "lexicon_dataset_metrics.json"

LEXICON_SOURCES = (
    "data/lexicons/ is missing the raw lexicon files. They are gitignored; fetch them from:\n"
    f"  - empathy:          {EMPATHY_PATH.name}  https://www.kaggle.com/datasets/georgiwhiteley/empathy-lexicon\n"
    f"  - creativity:       {CREATIVITY_PATH.name}  https://www.scribd.com/document/376474173/Creative-WritingVocabulary-Lists1\n"
    f"  - tone_sensitivity: {NRC_PATH.name}  https://saifmohammad.com/WebPages/NRC-Emotion-Lexicon.htm"
)

TOKEN_RE = re.compile(r"[a-z']+")
WORD_RE = re.compile(r"[a-z']+")
# "1)word", "10) word", "10)Naïve" ... but not "(11-20)" where the digits follow a hyphen
CREATIVITY_ENTRY_RE = re.compile(r"(?<![\d-])\d{1,3}\)\s*([^\W\d_](?:[^\W\d_'\-]*[^\W\d_])?)", re.UNICODE)


def _fold(word: str) -> str:
    """Lowercase and strip diacritics (naïve -> naive) so ASCII text matches."""
    ascii_word = unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode()
    return ascii_word.lower()


def load_empathy(path: Path = EMPATHY_PATH) -> set[str]:
    """Unique lowercase words from column 1 of the word,rating CSV (header
    skipped). Punctuation-only tokens the lexicon also contains are dropped."""
    words = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines()[1:]:
        first = _fold(line.split(",", 1)[0].strip().strip('"').strip("'"))
        if WORD_RE.fullmatch(first):
            words.add(first)
    return words


def load_creativity(path: Path = CREATIVITY_PATH) -> set[str]:
    """Unique lowercase words immediately after each 'N)' marker;
    definitions are ignored."""
    text = Path(path).read_text(encoding="utf-8")
    return {_fold(w) for w in CREATIVITY_ENTRY_RE.findall(text)}


def load_nrc(path: Path = NRC_PATH) -> set[str]:
    """Unique lowercase words from column 1 of the tab-separated word-level
    lexicon (one word per 10 emotion rows -> duplicates collapsed)."""
    words = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        first = line.split("\t", 1)[0].strip().lower()
        if first:
            words.add(first)
    return words


def get_lexicons() -> dict[str, set[str]]:
    """Unique words of length >= 3 (one/two-letter entries like 'a' are dropped)."""
    try:
        return {
            "empathy": {w for w in load_empathy() if len(w) >= 3},
            "creativity": {w for w in load_creativity() if len(w) >= 3},
            "tone_sensitivity": {w for w in load_nrc() if len(w) >= 3},
        }
    except FileNotFoundError as e:
        raise FileNotFoundError(LEXICON_SOURCES) from e


def _variants(token: str) -> set[str]:
    variants = {token}
    if token.endswith("s") and len(token) > 3:
        variants.add(token[:-1])
    return variants


def lexicon_scores(text: str, lexicons: dict[str, set[str]] | None = None) -> dict[str, float]:
    """Percentage (0-100) of the text's word tokens matching each vocabulary.

    The percentage is frequency-weighted: a vocabulary word occurring k times
    counts k times. Simple plural variants are folded in ("concerns" also
    matches "concern").

    These are deterministic word counts computed locally — no LLM is involved
    (the LLM-as-judge only produces the rubric columns of the results tables).
    """
    lexicons = lexicons or get_lexicons()
    tokens = [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]
    if not tokens:
        return {metric: 0.0 for metric in lexicons}
    scores = {}
    for metric, vocab in lexicons.items():
        hits = sum(1 for t in tokens if _variants(t) & vocab)
        scores[metric] = round(100 * hits / len(tokens), 1)
    return scores


def lexicon_vocabulary_table(lexicons: dict[str, set[str]]) -> pd.DataFrame:
    """One row per lexicon: metric name, vocabulary size and five sample words."""
    return pd.DataFrame(
        [{"metric": m, "vocabulary_size": len(v), "sample_words": ", ".join(sorted(v)[:5])} for m, v in lexicons.items()]
    )


def dataset_lexicon_table(split_dfs: dict[str, pd.DataFrame], cache_path: Path = DATASET_CACHE,
                          lexicons: dict[str, set[str]] | None = None) -> pd.DataFrame:
    """Mean lexicon metrics over the expert answers of each split — the
    reference level the LLM generations are compared against. Platform test
    posts are excluded, matching every other scoring stage.

    Cached on disk, keyed by a hash of the split's texts, so nothing is
    recomputed when the stage re-runs on unchanged data.
    """
    from .data import is_platform_test_title  # late import keeps the module import graph flat

    lexicons = lexicons or get_lexicons()
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    rows = []
    for name in ["train", "valid", "test"]:
        split = split_dfs[name]
        split = split[~split["question_title"].map(is_platform_test_title)]
        texts = [t for t in split["answer_description"].dropna() if t]
        digest = hashlib.sha256("\n\n".join(texts).encode()).hexdigest()
        if digest not in cache:
            per_answer = [lexicon_scores(t, lexicons) for t in texts]
            cache[digest] = {
                "split": name,
                "n_answers": len(texts),
                **{m: round(sum(s[m] for s in per_answer) / len(per_answer), 2) for m in lexicons},
            }
        rows.append(cache[digest])
    cache_path.write_text(json.dumps(cache, indent=2))
    return pd.DataFrame(rows).set_index("split")


def main(argv: list[str] = None) -> None:
    ap = argparse.ArgumentParser(description="Lexicon metrics (empathy / creativity / tone sensitivity) for a text file, or per split.")
    ap.add_argument("textfile", nargs="?", type=Path, help="Text file to score; omit to print the per-split dataset table")
    args = ap.parse_args(argv)

    if args.textfile:
        for metric, pct in lexicon_scores(args.textfile.read_text(encoding="utf-8")).items():
            print(f"{metric}: {pct}%")
    else:
        from .data import load_splits
        print(dataset_lexicon_table(load_splits(DATA_DIR)))


if __name__ == "__main__":
    main()
