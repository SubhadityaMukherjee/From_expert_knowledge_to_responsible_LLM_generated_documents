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
lexicon packages):

- empathy_lexicon.txt                              word,rating CSV  -> words from column 1
- NRC-Emotion-Lexicon-Wordlevel-v0.92.txt          word<TAB>emotion<TAB>flag -> words from column 1
- creativity.txt                                   numbered list -> the word immediately
                                                   after each "N)" marker (definitions ignored)

Usage:
    python lexicon_metrics.py <textfile>
"""

import re
import sys
import unicodedata
from pathlib import Path

LEXICON_DIR = Path(__file__).resolve().parent.parent / "data" / "lexicons"
EMPATHY_PATH = LEXICON_DIR / "empathy_lexicon.txt"
CREATIVITY_PATH = LEXICON_DIR / "creativity.txt"
NRC_PATH = LEXICON_DIR / "NRC-Emotion-Lexicon-Wordlevel-v0.92.txt"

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
    return {
        "empathy": {w for w in load_empathy() if len(w) >= 3},
        "creativity": {w for w in load_creativity() if len(w) >= 3},
        "tone_sensitivity": {w for w in load_nrc() if len(w) >= 3},
    }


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


if __name__ == "__main__":
    for metric, pct in lexicon_scores(Path(sys.argv[1]).read_text(encoding="utf-8")).items():
        print(f"{metric}: {pct}%")
