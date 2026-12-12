"""Edge cases of the answer readers, the scores and their statistics, each found failing first. Synthetic answers only."""

import time
import unicodedata

import pytest

from vieval.data import check, write_benchmark
from vieval.metrics import choice_letter, exact, yes_no
from vieval.score import aggregate, iou, score_item, valid_format
from vieval.stats import mcnemar_p, paired, verdict
from vieval.text import normalize


@pytest.mark.parametrize(
    "text,letter",
    [
        ("**Đáp án đúng:** B", "B"),
        ("**Đáp án đúng**: B", "B"),
        ("**The answer is:** C", "C"),
        ("Xe máy đỏ đi ngược chiều, nên **đáp án đúng là:** C", "C"),
        ("__Câu trả lời__: D", "D"),
        ("**Đáp án:** **b**", "B"),
        ("**Phương án C sai**, vì xe đi ngược chiều.", None),  # still no label: C is named, not chosen
        # the bold may also start after "phương án" / "option", as the readers allowed before the bold-label fix
        ("Đáp án: phương án **B**", "B"),
        ("Đáp án là phương án **C**.", "C"),
        ("The answer is option **D**", "D"),
        ("Chọn phương án **A** vì xe đỏ.", "A"),
    ],
)
def test_a_label_in_bold_is_still_a_label(text, letter):
    """Models often write the label in markdown bold, the colon inside or outside the stars. The label must still
    be read: the answer is too long for the short-answer fallback, and without the label it reads as nothing."""
    assert choice_letter(text, "ABCD") == letter


@pytest.mark.parametrize(
    "text,verdict_",
    [
        ("**Câu trả lời**: Không. Trong ảnh có một chiếc xe tải.", "no"),
        ("**Trả lời**: Có. Không có xe nào đi ngược chiều.", "yes"),
        ("**Đáp án** là Có, vì trong ảnh không có biển cấm.", "yes"),
        ("__Kết luận__: Không, xe đỏ có đèn xanh.", "no"),
    ],
)
def test_a_yes_no_label_in_bold_wins_over_the_explanation(text, verdict_):
    """Without the label, the last verdict word of the explanation decides, which is often the opposite."""
    assert yes_no(text) == verdict_


def test_paired_never_claims_more_than_the_items_that_moved_can_show():
    """An exact sign-flip test on m changed items never gives p below 2 / 2**m (all of them one way); the
    bootstrap does when few items moved, and so called 2 or 3 items "better"."""
    same_gain = paired([0, 0, 0], [1, 1, 1])  # the sign test: p = 0.25
    smaller_gain = paired([0, 0, 0], [0.5, 1, 1])  # less gain on the same three items is not more evidence
    assert same_gain["p"] == smaller_gain["p"] == 0.25 and verdict(smaller_gain) == "same"
    assert verdict(paired([0.0, 0.5], [0.2, 0.7])) == "same"  # two equal gains that float arithmetic makes unequal
    assert verdict(paired([0, 0, 0.5], [1, 1, 0.4])) == "same"  # two up, one down
    # 0/1 scores, 5 items fixed and none broken out of 100: the verdict agrees with McNemar's exact test
    a, b = [0] * 100, [1] * 5 + [0] * 95
    res = paired(a, b)
    assert res["p"] == mcnemar_p(a, b) == 0.0625 and verdict(res) == "same"
    # many items: the bound is far below the bootstrap's own p and changes nothing
    big = paired([1] * 50 + [0] * 50, [1] * 70 + [0] * 30)
    assert big["p"] < 0.001 and verdict(big) == "better"


@pytest.mark.parametrize(
    "a,b",
    [("0,250", "0,25"), ("0.500", "0,5"), ("0,125 kg", "0.125 kg"), ("0,001", "0.001"), ("1.500", "1500")],
)
def test_a_number_that_starts_with_a_lone_zero_is_a_decimal_never_thousands(a, b):
    """Three digits after the separator read as thousands ("1.500" = 1500), but a group of thousands never follows
    a lone 0: "0,250" is 0.25 in Vietnamese and "0.500" is 0.5 in English, not "0250" and "0500", which equal
    nothing a reference can hold."""
    assert normalize(a, "number") == normalize(b, "number")


@pytest.mark.parametrize(
    "code,misread",
    [
        ("29A-123.40", "29A-123.4"),
        ("51F-001.50", "51F-001.5"),
        ("29B1-123.40", "29B1-123.4"),
        ("29-B1-123.40", "29-B1-123.4"),
        ("30E-123,40", "30E-123.4"),
    ],
)
def test_the_digits_after_a_hyphen_in_a_code_are_kept_as_written(code, misread):
    """A plate or code joins letters and digits with a hyphen, and the basic rung keeps it in one piece. The number
    rung still read the digits after the hyphen as a decimal and dropped a trailing zero, so a misread plate
    "29A-123.4" scored right against "29A-123.40" on the fair score. Those digits are now kept as written."""
    assert normalize(code, "number") == normalize(code, "basic")
    assert normalize(misread, "number") != normalize(code, "number")
    assert exact(misread, [code], "number") == 0.0


@pytest.mark.parametrize("a,b", [("1.000-2.000", "1000-2000"), ("1,5-2m", "1.5-2m"), ("Cao 2,50 m", "cao 2.5 m")])
def test_a_number_joined_to_no_letter_before_it_still_meets_its_other_forms(a, b):
    """Only the digits after a hyphen that follows a letter are a code's: a range, or a range with its unit
    after it, is numbers, and meets its other spellings as before."""
    assert normalize(a, "number") == normalize(b, "number")


def test_an_item_whose_meta_is_not_an_object_is_scored_without_it(tmp_path):
    """`check` accepted any meta, so a set whose meta is a bare label passed it, was run against a model, and then
    `score` stopped on it. `check` now names such meta; and since a run made before that still holds it, meta is
    kept with the results, never scored: one that is not an object is not kept."""
    items = [
        {"id": "m/test/1", "task": "short", "question": "Màu gì?", "answers": ["đỏ"], "meta": "cam-01"},
        {"id": "m/test/2", "task": "short", "question": "Màu gì?", "answers": ["đỏ"], "meta": ["cam-02"]},
        {"id": "m/test/3", "task": "short", "question": "Màu gì?", "answers": ["đỏ"], "meta": {"camera": "cam-03"}},
    ]
    bench = write_benchmark(tmp_path / "m", {"name": "m", "lang": "vi"}, {"test": items})
    problems = check(bench.root)
    assert len(problems) == 2 and all("meta must be an object" in p for p in problems), problems
    rows = [score_item(bench, it, {"prediction": "Đỏ"}) for it in bench.items("test")]
    assert [r["fair"] for r in rows] == [1.0, 1.0, 1.0]
    assert ["meta" in r for r in rows] == [False, False, True] and rows[2]["meta"] == {"camera": "cam-03"}
    preds = {(bench.name, it["id"]): {"prediction": "Đỏ"} for it in items}
    assert aggregate(bench, rows, bench.items("test"), preds)["primary"]["fair"] == 1.0


@pytest.mark.parametrize("word", ["Có", "Không.", "có"])
def test_a_decomposed_yes_no_word_has_the_requested_form(word):
    """The same word in NFD (e + combining marks) is the same text: the readers and the nfc rung compose it, and
    the format check must too, or a right, exact "Có" counts as not in the requested form."""
    nfd = unicodedata.normalize("NFD", word)
    assert nfd != word and valid_format({"task": "yes_no"}, nfd, "vi") is True


def test_a_number_too_long_to_convert_makes_a_temporal_answer_unreadable_not_a_crash():
    """json.loads raises a plain ValueError, not a JSONDecodeError, on an integer of more than 4,300 digits
    (Python's guard against slow conversions); a model stuck repeating a digit can write one. `score` reads
    such an answer as any malformed JSON, instead of stopping on it."""
    ref = '{"start": "00:01", "end": "00:03"}'
    endless = '{"start": 1' + "0" * 4400 + ', "end": 3}'
    assert iou(endless, ref) is None and valid_format({"task": "temporal"}, endless, "vi") is False
    assert iou('Từ 00:01 đến 00:03 {"n": 1' + "0" * 4400 + "}", ref) == 1.0  # the span in the text is still read


@pytest.mark.parametrize("filler", [" ", "*", "_", " *"])
def test_a_long_run_of_spaces_or_stars_after_a_label_reads_in_linear_time(filler):
    """Adjacent runs in a label pattern that can share a character backtrack polynomially when nothing follows
    them: 1,600 spaces after "Đáp án" took 26 s, and a degenerate 1,024-token answer (VMMU allows that many) would
    have held `score` for hours. Each run now follows a word or mark it cannot take."""
    for text in (
        "Đáp án" + filler * 1500 + "x",
        "Câu trả lời" + filler * 1500 + "x",
        "Đáp án: phương án" + filler * 1500 + "x",
    ):
        started = time.perf_counter()
        assert choice_letter(text, "ABCD") is None and yes_no(text) is None
        assert time.perf_counter() - started < 2.0  # linear: milliseconds; the patterns before: minutes


def test_a_fence_left_open_on_a_long_run_of_newlines_is_checked_in_linear_time():
    """A degenerate temporal answer can open a ```json fence and pour out newlines without closing it. The
    fence pattern's three adjacent runs took cubic time on that (4,000 newlines: about 27 s per answer); the
    check now reads it in one pass and still accepts exactly the fences it accepted."""
    span = '{"start": "00:01", "end": "00:03"}'
    started = time.perf_counter()
    assert valid_format({"task": "temporal"}, "```json" + "\n" * 4000 + "x", "vi") is False
    assert time.perf_counter() - started < 2.0
    for answer, ok in [
        (f"```json\n{span}\n```", True),
        (f"```\n{span}\n```", True),
        (f"```json {span}```", True),
        (f"```JSON\n{span}\n```", False),
        (f"```json\n{span}", False),
        ("```json```", False),
    ]:
        assert valid_format({"task": "temporal"}, answer, "vi") is ok, answer
