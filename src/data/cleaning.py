"""Non-destructive text cleaning helpers for Arabic-English code-switched text."""

import re
from typing import Iterable, List, Optional

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
CORRUPTED_PN_RE = re.compile(r"(?:positive|negative){2,}|(?:\d+(?:positive|negative)|(?:positive|negative)\d+)", re.IGNORECASE)


def clean_text(
    text: Optional[str],
    mask_urls: bool = True,
    mask_mentions: bool = True,
) -> str:
    """Clean whitespace and optionally mask URLs and @mentions while preserving punctuation and emojis."""
    if text is None:
        return ""
    value = str(text)
    if mask_urls:
        value = URL_RE.sub("<URL>", value)
    if mask_mentions:
        value = MENTION_RE.sub("<USER>", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def has_corrupted_placeholder(text: Optional[str]) -> bool:
    """Detect upstream dataset artifacts (e.g. 'positivenegative' numeric corruption or bare 'review')."""
    if text is None:
        return True
    cleaned = clean_text(text, mask_urls=False, mask_mentions=False)
    if not cleaned or cleaned.lower() == "review":
        return True
    if CORRUPTED_PN_RE.search(cleaned):
        return True
    if re.search(r"[\u0600-\u06FF]\s*(?:positive|negative)\s*[\u0600-\u06FF]?", cleaned, re.IGNORECASE) and (
        re.search(r"[\u0600-\u06FF](?:positive|negative)|(?:positive|negative)[\u0600-\u06FF]", cleaned, re.IGNORECASE)
    ):
        return True
    return False


def remove_empty_and_duplicates(texts: Iterable[Optional[str]]) -> List[str]:
    """Clean a sequence of texts and deduplicate while preserving original order."""
    seen = set()
    result: List[str] = []
    for value in texts:
        text = clean_text(value)
        if text and text not in seen:
            seen.add(text)
            result.append(text)
    return result
