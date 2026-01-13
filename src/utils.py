import re
from typing import List, Optional


def pick_first_existing_column(df, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def basic_clean_text(text: str) -> str:
    """
    Light cleaning to improve embedding quality while preserving meaning.
    - lowercase
    - remove boilerplate openers (common complaint intros)
    - remove excessive whitespace
    - keep punctuation minimal
    """
    if text is None:
        return ""

    t = str(text).strip()
    if not t:
        return ""

    t = t.lower()

    # Remove common boilerplate phrases (keep conservative to avoid deleting meaning)
    boilerplate_patterns = [
        r"\bi am writing to file a complaint\b",
        r"\bi am writing to complain\b",
        r"\bthis is a complaint\b",
        r"\bdear (sir|madam)\b",
    ]
    for p in boilerplate_patterns:
        t = re.sub(p, " ", t)

    # Remove weird control chars, keep letters/numbers/basic punctuation
    t = re.sub(r"[\r\n\t]+", " ", t)
    t = re.sub(r"[^a-z0-9\.\,\;\:\?\!\-\(\)\'\"\s]", " ", t)

    # Collapse whitespace
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t


def word_count(text: str) -> int:
    if not text:
        return 0
    return len(text.split())

