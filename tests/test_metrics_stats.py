import math
import unicodedata

import pytest

from vieval.metrics import anls, bleu, choice_letter, contains, exact, ladder, token_f1, yes_no
from vieval.stats import bootstrap_ci, detectable, half_width, mcnemar_p, paired, verdict


def test_exact_and_f1_and_anls_on_vietnamese():
    assert exact("Hoà Bình", ["Hòa Bình"], "tone") == 1
    assert exact("Hoà Bình", ["Hòa Bình"], "basic") == 0
    assert token_f1("xe tải màu trắng", ["xe tải trắng"]) == pytest.approx(2 * (3 / 4) * 1 / (3 / 4 + 1))
    assert anls("29A-123.45", ["29A-123.46"]) == pytest.approx(1 - 1 / 10)
    assert anls("hoàn toàn khác", ["29A-123.45"]) == 0


def test_contains_finds_the_reference_inside_a_sentence():
    assert contains("Biển số của xe là 29A-123.45.", ["29A-123.45"]) == 1
    assert contains("Biển số 29A-123.456", ["29A-123.45"]) == 0


def test_the_ladder_never_loses_points_and_folds_last():
    nfd = unicodedata.normalize("NFD", "Thuỷ điện")
    lad = ladder(nfd, ["Thủy điện"], "exact")
    assert lad["raw"] == 0 and lad["nfc"] == 0 and lad["tone"] == 1
    values = [lad[k] for k in ("raw", "nfc", "basic", "tone", "iy", "number", "fold")]
    assert values == sorted(values)
    sentence = ladder("Câu trả lời là hai", ["hai"], "contains")
    assert sentence["number"] == 1  # "hai" -> "2" for a bare answer must not cost the sentence
    assert ladder("xa hội", ["xã hội"], "exact")["number"] == 0
    assert ladder("xa hội", ["xã hội"], "exact")["fold"] == 1


def test_bleu_is_one_for_identical_and_lower_for_changed_text():
    refs = [["một xe máy màu đỏ đi ngược chiều"], ["hai xe va chạm ở ngã tư"]]
    assert bleu(["một xe máy màu đỏ đi ngược chiều", "hai xe va chạm ở ngã tư"], refs) == pytest.approx(1.0)
    assert 0 < bleu(["một xe máy màu đỏ đi ngược", "hai xe va chạm ở ngã ba"], refs) < 1


@pytest.mark.parametrize(
    "text,letter",
    [
        ("B", "B"),
        ("B) Biển cấm", "B"),
        ("(C) km/h", "C"),
        ("Đáp án: D", "D"),
        ("Đáp án đúng là A.", "A"),
        ("Tôi chọn C", "C"),
        ("Answer: B", "B"),
        ("**B**", "B"),
        ("Biển cấm", "B"),
        ("không biết", None),
    ],
)
def test_choice_letter(text, letter):
    options = {"A": "Biển nguy hiểm", "B": "Biển cấm", "C": "Biển hiệu lệnh", "D": "Biển chỉ dẫn"}
    assert choice_letter(text, "ABCD", options) == letter


@pytest.mark.parametrize(
    "text,verdict_",
    [
        ("Có", "yes"),
        ("Có.", "yes"),
        ("Không", "no"),
        ("Không có xe nào.", "no"),
        ("Đúng vậy", "yes"),
        ("Sai.", "no"),
        ("Vâng.", "yes"),
        ("Câu trả lời: Không", "no"),
        ("Có thể có, nhưng không rõ.", None),
        ("Điều này không đúng.", "no"),
        ("Tôi không thể xác định.", None),
        ("Không chính xác", "no"),
        ("Trong ảnh có xe. Không.", "no"),
        ("Yes, there is.", "yes"),
        ("không phải", "no"),
        ("", None),
        ("Màu đỏ", None),
    ],
)
def test_yes_no(text, verdict_):
    assert yes_no(text) == verdict_


def test_bootstrap_ci_brackets_the_mean():
    m, lo, hi = bootstrap_ci([1] * 60 + [0] * 40, n=1000)
    assert m == pytest.approx(0.6) and lo < 0.6 < hi and hi - lo < 0.25


def test_paired_sees_a_real_gain_and_not_noise():
    a = [1] * 50 + [0] * 50
    b = [1] * 50 + [1] * 20 + [0] * 30  # 20 items fixed, none broken
    res = paired(a, b, n=2000)
    assert res["diff"] == pytest.approx(0.2) and res["low"] > 0 and verdict(res) == "better"
    assert mcnemar_p(a, b) < 0.001
    same = paired(a, a)
    assert same["diff"] == 0 and verdict(same) == "same"
    noisy_a = [1, 0] * 50
    noisy_b = [0, 1] * 50  # every item disagrees, no net change
    assert verdict(paired(noisy_a, noisy_b, n=2000)) == "same"


def test_power_shrinks_with_more_items():
    assert detectable(500, 0.2) > detectable(2000, 0.2)
    assert half_width(1000, 0.5) == pytest.approx(1.96 * math.sqrt(0.25 / 1000), rel=1e-3)
    assert math.isnan(detectable(0))


def test_paired_needs_the_same_items():
    with pytest.raises(ValueError):
        paired([1, 0], [1])


def test_mtvqa_official_scorer_drops_dots_from_the_answer_only():
    from vieval.metrics import mtvqa_acc, substring

    assert mtvqa_acc("Giá vé là 50.000 đồng", ["50.000"]) == 0  # as written upstream: never matches
    assert mtvqa_acc("Giá vé là 50000 đồng", ["50.000"]) == 0
    assert mtvqa_acc("Cửa hàng Hoà Phát", ["hoà phát"]) == 1
    assert substring("Giá vé là 50.000 đồng", ["50.000"], "number") == 1  # the fair rung matches it


def test_braces_letter_and_choice_letter_read_vmmu_answers():
    from vieval.metrics import braces_letter

    assert braces_letter("Phương án A sai vì ... Vậy đáp án là {C}.") == "C"
    assert braces_letter("Đáp án: C") is None
    assert choice_letter("Phương án A sai, B đúng: {B}", "ABCDEF") == "B"
    assert choice_letter("{3}", "1234") == "3"


@pytest.mark.parametrize(
    "text,letter",
    [
        ("A là sai, đáp án đúng là C", "C"),
        ("Phương án C sai, vì xe đi ngược chiều.", None),
        ("Answer is a dog", None),
        ("đáp án: b", "B"),
        ("b", "B"),
        ("Tôi chọn phương án C", "C"),
        ("Đáp án đúng là phương án B.", "B"),
    ],
)
def test_choice_letter_does_not_guess(text, letter):
    assert choice_letter(text, "ABCD") == letter


def test_paired_p_is_never_zero_and_one_item_is_not_evidence():
    from vieval.stats import paired, verdict

    one = paired([0], [1])
    assert one["p"] == 1.0 and verdict(one) == "same"
    three = paired([0] * 3, [1] * 3)
    assert three["p"] == 0.25 and verdict(three) == "same"
    many = paired([0] * 20, [1] * 20)
    assert many["p"] < 0.001 and verdict(many) == "better"


def test_viinfographic_official_scorer_uses_the_indel_ratio():
    from vieval.metrics import anls, indel_ratio, viinfographic_anls

    assert indel_ratio("abc", "abd") == pytest.approx(2 * 2 / 6)
    assert viinfographic_anls('"Nam Bộ, Tây Nguyên".', ["nam bộ, tây nguyên"]) == 1.0
    assert viinfographic_anls("hoàn toàn khác", ["nam bộ"]) == 0.0
    # They agree on substitutions but not on length: half of a two-part answer scores 0 under the
    # paper's ANLS and 0.5 under the official code.
    assert anls("nam bộ", ["nam bộ, tây nguyên"], "basic") == 0.0
    assert viinfographic_anls("nam bộ", ["nam bộ, tây nguyên"]) == pytest.approx(0.5)
