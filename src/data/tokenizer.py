"""Tokenization and rule-based token language identification (AR / EN / OTHER_NE)."""

import re
from typing import List

from .normalizer import is_franco_token

SPECIAL_SET = {"<URL>", "<USER>", "<PAD>", "<UNK>"}
TOKEN_PATTERN = re.compile(
    r"<[A-Z]+>"
    r"|[\u0600-\u06FF]+"
    r"|[A-Za-z0-9]*[A-Za-z][A-Za-z0-9']*"
    r"|\d+"
    r"|[^\w\s]",
    re.UNICODE,
)


def tokenize(text: str) -> List[str]:
    """Split text into word/Franco/number/punctuation/special tokens without breaking Franco words."""
    if text is None:
        return []
    return TOKEN_PATTERN.findall(str(text))


def identify_language(token: str) -> str:
    """Map one token to AR (Arabic script or Franco/Arabizi), EN (English), or OTHER_NE."""
    if not token or token in SPECIAL_SET:
        return "OTHER_NE"
    if re.search(r"[\u0600-\u06FF]", token):
        return "AR"
    if is_franco_token(token):
        return "AR"
    if re.search(r"[A-Za-z]", token):
        return "EN"
    return "OTHER_NE"


def tag_tokens(tokens: List[str]) -> List[str]:
    """Assign word-level LID labels ('AR', 'EN', 'OTHER_NE') for each token."""
    return [identify_language(tok) for tok in tokens]
