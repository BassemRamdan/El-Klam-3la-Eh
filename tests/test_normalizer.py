"""Unit tests for text cleaning and multi-script normalization (Arabic, Franco, English-in-Arabic)."""

from src.data.cleaning import clean_text, has_corrupted_placeholder
from src.data.normalizer import normalize_arabic, normalize_text


def test_arabic_diacritics_removed():
    assert normalize_arabic("إِنَّ الطَّالِبَ") == "ان الطالب"


def test_tatweel_removed():
    assert normalize_arabic("أنا أحب البرمجةـ") == "انا احب البرمجة"


def test_alef_variants():
    assert normalize_arabic("أإآ") == "ااا"


def test_alef_maqsura():
    assert normalize_arabic("على فتى") == "علي فتي"


def test_english_preserved():
    assert normalize_arabic("reading books") == "reading books"


def test_negation_preserved():
    assert normalize_arabic("أنا مش مبسوط") == "انا مش مبسوط"


def test_question_mark_preserved():
    assert normalize_arabic("ليه؟") == "ليه؟"


def test_exclamation_preserved():
    assert normalize_arabic("جميل!!!") == "جميل!!!"


def test_comma_preserved():
    assert normalize_arabic("اهلا، وسهلا") == "اهلا، وسهلا"


def test_period_preserved():
    assert normalize_arabic("تمام.") == "تمام."


def test_extra_spaces():
    assert normalize_arabic("انا   كويس") == "انا كويس"


def test_empty_string():
    assert normalize_arabic("") == ""


def test_none_stringified():
    assert normalize_arabic(None) == "None"


def test_franco_3ayez():
    assert normalize_arabic("3ayez") == "عايز"


def test_franco_3aiz():
    assert normalize_arabic("3aiz") == "عايز"


def test_franco_3ayza():
    assert normalize_arabic("3ayza") == "عايزة"


def test_franco_3andi():
    assert normalize_arabic("3andi") == "عندي"


def test_franco_3ala():
    assert normalize_arabic("3ala") == "على"


def test_franco_3ashan():
    assert normalize_arabic("3ashan") == "عشان"


def test_franco_7abibi():
    assert normalize_arabic("7abibi") == "حبيبي"


def test_franco_7elw():
    assert normalize_arabic("7elw") == "حلو"


def test_franco_7aga():
    assert normalize_arabic("7aga") == "حاجة"


def test_franco_gamda_gedan():
    assert normalize_arabic("gamda gedan") == "جامدة جدا"


def test_franco_5alas():
    assert normalize_arabic("5alas") == "خلاص"


def test_franco_2alb():
    assert normalize_arabic("2alb") == "قلب"


def test_franco_digit_mapping_general():
    assert normalize_arabic("a3b") == "aعb"


def test_arabizi_disabled():
    assert normalize_arabic("3ayez", normalize_franco=False) == "3ayez"


def test_arabic_english_comment():
    assert normalize_arabic("كومنت") == "comment"


def test_arabic_english_movie():
    assert normalize_arabic("موفي") == "movie"


def test_arabic_english_like():
    assert normalize_arabic("لايك") == "like"


def test_arabic_english_share():
    assert normalize_arabic("شير") == "share"


def test_arabic_english_mapping_disabled():
    assert normalize_arabic("كومنت", map_arabic_english=False) == "كومنت"


def test_punctuation_around_franco():
    assert normalize_arabic("(3ayez!)") == "(عايز!)"


def test_standalone_number_unchanged():
    assert normalize_arabic("2026") == "2026"


def test_english_number_unchanged():
    assert normalize_arabic("room 203") == "room 203"


def test_raw_input_not_mutated():
    raw = "أهلا 3ayez"
    normalize_text(raw)
    assert raw == "أهلا 3ayez"


def test_mixed_sentence():
    assert normalize_arabic("أنا 3ayez comment جديد!") == "انا عايز comment جديد!"


def test_repetition_clamping_optional():
    assert normalize_arabic("حلووو", clamp_repetitions=True) == "حلوو"


def test_repetition_not_clamped_by_default():
    assert normalize_arabic("حلووو") == "حلووو"


def test_cleaning_masks_urls_and_mentions_keeps_emojis():
    cleaned = clean_text("Check https://example.com @ahmed حلو جداً 😍!")
    assert "<URL>" in cleaned
    assert "<USER>" in cleaned
    assert "😍!" in cleaned
    assert normalize_arabic(cleaned).startswith("Check <URL> <USER>")


def test_corrupted_placeholder_detection():
    assert has_corrupted_placeholder("بنسبة positivenegativenegative%")
    assert has_corrupted_placeholder("review")
    assert not has_corrupted_placeholder("el movie كانت gamda gedan!")
