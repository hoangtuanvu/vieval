import unicodedata

import pytest

from vieval.text import (
    answer_language,
    canonical_tone,
    fold,
    foreign_word_share,
    is_syllable,
    iy_variant,
    merge_iy,
    normalize,
    parse_syllable,
    script_leaks,
    tone_style,
    words_to_int,
)


def same(a, b, level):
    return normalize(a, level) == normalize(b, level)


@pytest.mark.parametrize(
    "a,b",
    [
        ("Hòa Bình", "Hoà Bình"),
        ("khỏe", "khoẻ"),
        ("THỦY", "thuỷ"),
        ("tòa án", "toà án"),
        ("Khánh Hòa", "Khánh Hoà"),
        ("lòe loẹt", "loè loẹt"),
        ("ủy ban", "uỷ ban"),
    ],
)
def test_tone_placement_conventions_meet_at_the_tone_rung(a, b):
    assert not same(a, b, "basic")
    assert same(a, b, "tone")


@pytest.mark.parametrize("word", ["hoàn", "toán", "huỳnh", "ngoài", "xoáy", "khuỷu", "người", "quả", "giá", "múa"])
def test_syllables_spelled_one_way_are_untouched(word):
    assert canonical_tone(word) == word


def test_misplaced_tone_before_a_coda_is_not_a_style_but_still_canonicalises():
    assert not is_syllable("hòang")
    assert canonical_tone("hòang") == "hoàng"


def test_nfd_and_half_composed_text_compose_at_the_nfc_rung():
    nfd = unicodedata.normalize("NFD", "Hà Nội, Việt Nam")
    assert nfd != "Hà Nội, Việt Nam"
    assert same(nfd, "Hà Nội, Việt Nam", "nfc")
    half = "Việt"  # ê precomposed + combining dot below
    assert same(half, "Việt", "nfc")


@pytest.mark.parametrize(
    "a,b",
    [
        ("kỹ thuật", "kĩ thuật"),
        ("công ty", "công ti"),
        ("lý do", "lí do"),
        ("quý", "quí"),
        ("tỷ lệ", "tỉ lệ"),
        ("Mỹ", "Mĩ"),
    ],
)
def test_iy_spellings_meet_at_the_iy_rung(a, b):
    assert not same(a, b, "tone")
    assert same(a, b, "iy")


def test_iy_leaves_a_bare_y_and_gi_alone():
    assert merge_iy("ý") == "ý"
    assert merge_iy("gì") == "gì"
    assert iy_variant("kỹ") == "y" and iy_variant("kĩ") == "i" and iy_variant("tiền") is None


@pytest.mark.parametrize(
    "a,b",
    [
        ("1.000", "1000"),
        ("1,000", "1000"),
        ("2,5", "2.5"),
        ("1.500.000", "1500000"),
        ("10,50", "10.5"),
        ("2.50", "2,5"),
        ("3,14159", "3.14159"),
        ("1.000,5", "1,000.5"),
        ("hai mươi lăm", "25"),
        ("mười hai", "12"),
        ("mười một", "11"),
        ("Ba.", "3"),
        ("một trăm linh năm", "105"),
        ("bốn mươi tư", "44"),
        ("một trăm mười một", "111"),
        ("hai mươi mốt", "21"),
        ("không", "0"),
    ],
)
def test_numbers_meet_at_the_number_rung(a, b):
    assert same(a, b, "number")


@pytest.mark.parametrize("text", ["năm 2020", "ba xe máy", "hai người"])
def test_number_words_inside_a_phrase_stay_words(text):
    assert normalize(text, "number") == text


@pytest.mark.parametrize(
    "bad", ["mười một năm", "hai mươi không", "hai mươi năm", "mười năm", "mười mốt", "trăm", "tư"]
)
def test_words_to_int_refuses_what_is_not_a_number(bad):
    assert words_to_int(bad) is None


def test_basic_keeps_plates_times_and_decimals_and_drops_other_punctuation():
    assert normalize("Biển số: 29A-123.45.", "basic") == "biển số 29a-123.45"
    assert normalize("Mở cửa 7:30!", "basic") == "mở cửa 7:30"
    assert normalize('"Có"', "basic") == "có"


@pytest.mark.parametrize(
    "word",
    [
        "người",
        "khuỷu",
        "gì",
        "gìn",
        "nghiêng",
        "quốc",
        "hoàng",
        "thuyền",
        "rượu",
        "xoong",
        "huỳnh",
        "ngoẹo",
        "khuya",
        "giếng",
        "gieo",
        "ghế",
        "hoặc",
        "thuở",
        "oanh",
        "hòa",
        "hoà",
        "ke",
        "kĩ",
    ],
)
def test_valid_syllables(word):
    assert is_syllable(word)


@pytest.mark.parametrize(
    "word", ["vehicles", "ave", "àc", "ce", "ge", "gha", "ci", "ngiêng", "aim", "kao", "quu", "street", "the4"]
)
def test_invalid_syllables(word):
    assert not is_syllable(word)


def test_tone_style_names_the_convention_only_where_there_is_a_choice():
    assert tone_style("hòa") == "first"
    assert tone_style("hoà") == "main"
    assert tone_style("hoàn") is None
    assert tone_style("hoa") is None


def test_parse_syllable_splits_onset_nucleus_coda():
    assert parse_syllable("nghiêng")[:3] == ("ngh", "iê", "ng")
    assert parse_syllable("quốc")[:3] == ("qu", "ô", "c")
    assert parse_syllable("gì")[:3] == ("g", "i", "")


def test_fold_strips_diacritics_for_the_diagnostic_only():
    assert fold("xa hội") == fold("Xã hội") == "xa hoi"
    assert fold("Đường") == "duong"


@pytest.mark.parametrize(
    "text,lang",
    [
        ("Có", "vi"),
        ("hai xe máy màu đỏ", "vi"),
        ("two motorbikes", "en"),
        ("the car", "en"),
        ("The answer is Hòa Bình", "mixed"),
        ("Xe này is màu đỏ and có biển số", "mixed"),
        ("车辆 xe", "other"),
        ("Cửa hàng Honda ở TP.HCM bán xe máy", "vi"),
        ("Dòng chữ Superstore được trang trí bằng màu vàng", "vi"),
        ("ba xe", "short"),
        ("", "short"),
    ],
)
def test_answer_language(text, lang):
    assert answer_language(text) == lang


def test_grammar_words_from_the_question_or_reference_do_not_count():
    assert answer_language("Khẩu hiệu là The Best of Hà Nội", "Khẩu hiệu? The Best of Hà Nội") == "vi"


def test_untranslated_words_skip_names_abbreviations_and_context():
    from vieval.text import untranslated_words

    assert untranslated_words("Một chiếc bicycle màu đỏ đi ngược chiều") == ["bicycle"]
    assert untranslated_words("Cửa hàng Honda ở TP.HCM, cách 2 km") == []
    assert untranslated_words("Quán bán coffee", "Quán bán gì? coffee") == []


def test_script_leaks_and_foreign_words():
    assert script_leaks("xe máy 的") == ["han"]
    assert script_leaks("tr�") == ["replacement"]
    assert foreign_word_share("Xe đeo trên 4th Ave S") > 0.2
    assert foreign_word_share("Xe máy màu đỏ đi ngược chiều") == 0


def test_unknown_level_is_an_error():
    with pytest.raises(ValueError):
        normalize("x", "everything")


def test_tp_hcm_with_or_without_a_space_and_lists_split():
    assert normalize("TP.HCM", "basic") == normalize("TP. HCM", "basic") == "tp hcm"
    assert normalize("đỏ,xanh", "basic") == "đỏ xanh"
    assert normalize("29A-123.45", "basic") == "29a-123.45"


@pytest.mark.parametrize("word", ["tiê", "mươ", "câ", "ơng", "ic", "êng", "hơng"])
def test_impossible_syllables_are_refused(word):
    assert not is_syllable(word)


def test_iy_merges_only_where_both_spellings_exist():
    assert merge_iy("lý") == "lí" and merge_iy("quý") == "quí" and merge_iy("sỹ") == "sĩ"
    assert iy_variant("đi") is None and iy_variant("khi") is None and iy_variant("thi") is None
    assert merge_iy("by") == "by"
