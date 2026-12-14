"""Arabic, Franco/Arabizi, and transliterated-English normalization utilities."""

import json
import re
from pathlib import Path
from typing import Dict, Optional

DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
ALEF_RE = re.compile(r"[أإآ]")
REPETITION_RE = re.compile(r"([\u0600-\u06FF])\1{2,}")
ELONGATED_LATIN_RE = re.compile(r"([A-Za-z])\1{2,}")

# Protected special tokens produced by cleaning
SPECIAL_TOKENS = {"<URL>", "<USER>", "<PAD>", "<UNK>"}

# Curated Egyptian Franco/Arabizi lexicon (lowercased keys)
FRANCO_LEXICON: Dict[str, str] = {
    "3ayez": "عايز",
    "3aiz": "عايز",
    "3ayza": "عايزة",
    "3aiza": "عايزة",
    "3ayzin": "عايزين",
    "3andi": "عندي",
    "3andak": "عندك",
    "3ala": "على",
    "3ashan": "عشان",
    "3shan": "عشان",
    "3amel": "عامل",
    "3amla": "عاملة",
    "3arabi": "عربي",
    "7abibi": "حبيبي",
    "7abibti": "حبيبتي",
    "7elw": "حلو",
    "7elwa": "حلوة",
    "7aga": "حاجة",
    "7agat": "حاجات",
    "7ad": "حد",
    "5alas": "خلاص",
    "5ales": "خالص",
    "2alb": "قلب",
    "2albi": "قلبي",
    "2awi": "قوي",
    "9alam": "قلم",
    "e7na": "احنا",
    "ya3ni": "يعني",
    "fe3lan": "فعلا",
    "sa3at": "ساعات",
    "kwayes": "كويس",
    "kwayesa": "كويسة",
    "gamda": "جامدة",
    "gamed": "جامد",
    "gedan": "جدا",
    "gedn": "جدا",
    "keda": "كدا",
    "awi": "اوي",
    "bgd": "بجد",
    "msh": "مش",
    "mesh": "مش",
    "enta": "انت",
    "enti": "انتي",
    "bardo": "برضو",
    "sho8l": "شغل",
    "mabsoot": "مبسوط",
    "za3lan": "زعلان",
    "tamam": "تمام",
}

# Digit-to-Arabic letter mapping applied only inside mixed alphanumeric Franco tokens
ARABIZI_DIGIT_MAP: Dict[str, str] = {
    "2": "ء",
    "3": "ع",
    "5": "خ",
    "6": "ط",
    "7": "ح",
    "8": "غ",
    "9": "ق",
}

# Transliterated English words written in Arabic script (normalized Arabic keys)
ARABIC_TO_ENGLISH: Dict[str, str] = {
    "كومنت": "comment",
    "كومنتات": "comments",
    "موفي": "movie",
    "لايك": "like",
    "لايكات": "likes",
    "شير": "share",
    "فيلم": "film",
    "فيديو": "video",
    "سيرفر": "server",
    "اونلاين": "online",
    "ابلكيشن": "application",
    "موبايل": "mobile",
    "جيم": "game",
    "جروب": "group",
    "بوست": "post",
    "اكونت": "account",
    "لينك": "link",
    "كورس": "course",
    "بروجكت": "project",
    "تيم": "team",
}

# Match either <SPECIAL>, word-like token, or non-whitespace run
TOKEN_SCAN_RE = re.compile(r"<[A-Z]+>|[A-Za-z0-9\u0600-\u06FF]+")
MIXED_FRANCO_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*[2356789])[A-Za-z0-9]+$")


def _load_extended_lexicon() -> Dict[str, str]:
    lex_path = Path(__file__).with_name("arabizi_lexicon.json")
    if lex_path.exists():
        data = json.loads(lex_path.read_text(encoding="utf-8"))
        return {**data, **FRANCO_LEXICON}
    return dict(FRANCO_LEXICON)


FULL_FRANCO_LEXICON: Dict[str, str] = _load_extended_lexicon()


def is_franco_token(token: str) -> bool:
    """Return True if token is a recognized Franco/Arabizi word or mixed Arabizi digit+letter form."""
    if not token or token in SPECIAL_TOKENS:
        return False
    low = token.lower()
    if low in FULL_FRANCO_LEXICON:
        return True
    if MIXED_FRANCO_RE.match(token):
        return True
    squeezed = ELONGATED_LATIN_RE.sub(r"\1", low)
    return squeezed in FULL_FRANCO_LEXICON


def _normalize_franco_token(token: str) -> str:
    low = token.lower()
    if low in FULL_FRANCO_LEXICON:
        return FULL_FRANCO_LEXICON[low]
    squeezed = ELONGATED_LATIN_RE.sub(r"\1", low)
    if squeezed in FULL_FRANCO_LEXICON:
        return FULL_FRANCO_LEXICON[squeezed]
    if MIXED_FRANCO_RE.match(token):
        return "".join(ARABIZI_DIGIT_MAP.get(ch, ch) for ch in token)
    return token


def _normalize_arabic_script(text: str, clamp_repetitions: bool = False) -> str:
    text = DIACRITICS_RE.sub("", text)
    text = text.replace("ـ", "")
    text = ALEF_RE.sub("ا", text)
    text = text.replace("ى", "ي")
    if clamp_repetitions:
        text = REPETITION_RE.sub(r"\1\1", text)
    return text


def normalize_arabic(
    text: Optional[str],
    normalize_franco: bool = True,
    map_arabic_english: bool = True,
    clamp_repetitions: bool = False,
) -> str:
    """Normalize Arabic script, optional Franco/Arabizi, and transliterated English while keeping punctuation."""
    if text is None:
        return "None"

    value = _normalize_arabic_script(str(text), clamp_repetitions=clamp_repetitions)

    if normalize_franco or map_arabic_english:
        def _replace(match: re.Match) -> str:
            tok = match.group(0)
            if tok in SPECIAL_TOKENS:
                return tok
            if map_arabic_english and tok in ARABIC_TO_ENGLISH:
                return ARABIC_TO_ENGLISH[tok]
            if normalize_franco and is_franco_token(tok):
                return _normalize_franco_token(tok)
            return tok

        value = TOKEN_SCAN_RE.sub(_replace, value)

    value = re.sub(r"\s+", " ", value).strip()
    return value


def normalize_text(
    text: Optional[str],
    normalize_franco: bool = True,
    map_arabic_english: bool = True,
    clamp_repetitions: bool = False,
) -> str:
    """Alias for normalize_arabic with explicit multi-script normalization controls."""
    return normalize_arabic(
        text,
        normalize_franco=normalize_franco,
        map_arabic_english=map_arabic_english,
        clamp_repetitions=clamp_repetitions,
    )
