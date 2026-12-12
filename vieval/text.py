"""Vietnamese text handling for scoring model answers. Standard library only.

Vietnamese has several spellings of the same word, and a string compare treats each as a
different answer. ``normalize`` removes them one rung at a time, so a report can say how many
points each rung is worth:

========  =====================================================================================
level     what it adds
========  =====================================================================================
raw       nothing: the exact string
nfc       Unicode NFC. Decomposed (NFD) and half-composed text compose ("ế" as e + ̂ + ́).
basic     nfc, casefold, punctuation to spaces (kept inside numbers and codes), spaces collapsed.
          Most VQA scorers stop here.
tone      one tone-placement convention: "hòa" = "hoà", "khỏe" = "khoẻ", "thủy" = "thuỷ".
          Both conventions are in everyday use; only open syllables in oa / oe / uy differ.
iy        i/y spellings merged in open syllables after a consonant: "kỹ" = "kĩ", "lý" = "lí",
          "công ty" = "công ti", "quy" = "qui".
number    numbers in one form: "1.000" = "1,000" = "1000", "2,5" = "2.5"; and an answer that is
          only a number in words becomes digits ("hai mươi lăm" = "25"). A code keeps its
          digits as written: "29A-123.40" is not "29A-123.4".
========  =====================================================================================

``fold`` is a diagnostic, never a score: it strips every diacritic. An answer that matches the
reference only after folding has the right content in the wrong spelling ("xa hội" for "xã hội"),
which points at the model's Vietnamese, not at its vision.
"""

from __future__ import annotations

import re
import unicodedata

LEVELS = ("raw", "nfc", "basic", "tone", "iy", "number")

# --- letters ------------------------------------------------------------------------------------

TONES = {"̀": "huyền", "́": "sắc", "̉": "hỏi", "̃": "ngã", "̣": "nặng"}
VOWELS = frozenset("aăâeêioôơuưy")
MODIFIED = frozenset("ăâêôơư")
# Longest first, so "ngh" wins over "ng" and "gi" / "qu" over "g" / "q".
ONSETS = (
    "ngh",
    "ng",
    "gh",
    "gi",
    "kh",
    "nh",
    "ph",
    "th",
    "tr",
    "ch",
    "qu",
    "b",
    "c",
    "d",
    "đ",
    "g",
    "h",
    "k",
    "l",
    "m",
    "n",
    "p",
    "r",
    "s",
    "t",
    "v",
    "x",
)
CODAS = frozenset({"", "c", "ch", "m", "n", "ng", "nh", "p", "t"})
STOP_CODAS = frozenset({"c", "ch", "p", "t"})  # checked syllables take only sắc or nặng
# Every vowel cluster written in standard Vietnamese (glides included).
NUCLEI = frozenset(
    """a ă â e ê i o ô ơ u ư y ai ao au âu ay ây eo êu ia iê iu oa oă oe oi ôi ơi oo
    ua uâ uê ui uô uơ ưa ưi ươ ưu uy yê iêu yêu oai oay oeo uây uôi ươi ươu uya uyê uyu""".split()
)
# Nuclei that never end a syllable: "ăn", "cân", "tiên", "muốn", "lươn", "thuyền" all need a coda.
_NEEDS_CODA = frozenset({"ă", "â", "iê", "yê", "uô", "ươ", "uyê", "uâ", "oă"})
# Nuclei that may close with "ch" or "nh" (they follow only a, ê, i, y and their glides).
_CH_NH = frozenset({"a", "ê", "i", "oa", "uê", "uy", "y"})
# Nuclei that end in a glide and so take no coda ("ai", "ao", "iêu"...). "oo", "uy", "ươ", "uô",
# "iê", "yê", "uyê", "uâ", "oa", "oă", "oe", "uê" end in a full vowel and may.
_GLIDE_END = frozenset(
    {
        "ai",
        "ao",
        "au",
        "âu",
        "ay",
        "ây",
        "eo",
        "êu",
        "ia",
        "iu",
        "oi",
        "ôi",
        "ơi",
        "ua",
        "ui",
        "ưa",
        "ưi",
        "ưu",
        "iêu",
        "yêu",
        "oai",
        "oay",
        "oeo",
        "uây",
        "uôi",
        "ươi",
        "ươu",
        "uya",
        "uyu",
    }
)
_VI_ONLY = frozenset("ăâđêôơư")

_TONE_CHARS = "".join(TONES)
_LETTER = re.compile(r"[^\W\d_]+", re.UNICODE)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def split_tone(syllable: str) -> tuple[str, str] | None:
    """("hoà" -> ("hoa", "̀")). None when a syllable carries two tone marks."""
    d = unicodedata.normalize("NFD", syllable)
    tones = [c for c in d if c in TONES]
    if len(tones) > 1:
        return None
    base = "".join(c for c in d if c not in TONES)
    return nfc(base), (tones[0] if tones else "")


def parse_syllable(syllable: str) -> tuple[str, str, str, str] | None:
    """Split one syllable into (onset, nucleus, coda, tone mark), lowercased, or None.

    The nucleus is the whole vowel cluster, glides included ("oai" in "ngoài").
    """
    split = split_tone(nfc(syllable).lower())
    if split is None:
        return None
    base, tone = split
    onset = ""
    for o in ONSETS:
        if base.startswith(o):
            rest = base[len(o) :]
            if o in ("gi", "qu") and not any(c in VOWELS for c in rest):
                continue  # "gì", "gìn": onset g, vowel i
            onset = o
            break
    rest = base[len(onset) :]
    i = 0
    while i < len(rest) and rest[i] in VOWELS:
        i += 1
    nucleus, coda = rest[:i], rest[i:]
    if not nucleus or coda not in CODAS:
        return None
    return onset, nucleus, coda, tone


def tone_index(nucleus: str, coda: str, style: str = "main") -> int:
    """Which vowel of the nucleus carries the tone.

    style "main" puts it on the main vowel in open oa / oe / uy (hoà, khoẻ, thuỷ);
    style "first" on the first vowel (hòa, khỏe, thủy). Every other syllable is the same in both.
    """
    marked = [i for i, c in enumerate(nucleus) if c in MODIFIED]
    if marked:
        return marked[-1]  # ươ -> ơ, uyê -> ê, ưa -> ư
    if coda or len(nucleus) == 1:
        return len(nucleus) - 1  # hoàn, huỳnh, toán
    if len(nucleus) == 3:
        return 1  # ngoài, xoáy, khuỷu, ngoẹo
    if nucleus in ("oa", "oe", "uy"):
        return 1 if style == "main" else 0
    return 0  # hái, màu, kìa, múa, túi


def render(onset: str, nucleus: str, coda: str, tone: str, index: int) -> str:
    chars = list(nucleus)
    if tone:
        chars[index] = nfc(unicodedata.normalize("NFD", chars[index]) + tone)
    return onset + "".join(chars) + coda


def is_syllable(token: str) -> bool:
    """A well-formed Vietnamese syllable: shape, spelling rules and tone rules.

    True for "người", "khuỷu", "gì", "hòa" and "hoà"; False for "vehicles", "ave", "àc", "ce".
    """
    p = parse_syllable(token)
    if p is None:
        return False
    onset, nucleus, coda, tone = p
    if nucleus not in NUCLEI:
        return False
    front = nucleus[0] in "eêiy"
    if (onset in ("k", "gh", "ngh") and not front) or (onset in ("c", "ng") and front):
        return False
    if onset == "g" and front and nucleus[0] != "i":
        return False  # "ge" is spelled "ghe"; "gì", "gìn" are gi + i
    if onset == "qu" and nucleus[0] in "uo":
        return False
    if coda in STOP_CODAS and tone not in ("", "́", "̣"):
        return False
    if coda in ("ch", "nh") and nucleus not in _CH_NH:
        return False
    if coda and nucleus in _GLIDE_END:
        return False  # a glide takes no coda: "aim", "aon"
    if not coda and nucleus in _NEEDS_CODA:
        return False  # "tiê", "mươ", "câ"
    if coda in ("c", "ng") and nucleus in ("i", "ê", "ơ", "y") and not (onset == "gi" and nucleus == "ê"):
        return False  # "ich", "inh", "êch", "ênh" are the spellings; "ơng" is none
        # ("giếng" is gi + iê + ng, so it passes)
    if coda in ("ch", "nh") and nucleus == "ơ":
        return False
    word = nfc(token).lower()
    if not tone:
        return True
    return word in (
        render(onset, nucleus, coda, tone, tone_index(nucleus, coda, "main")),
        render(onset, nucleus, coda, tone, tone_index(nucleus, coda, "first")),
    )


def tone_style(token: str) -> str | None:
    """ "main" (hoà), "first" (hòa) or None when the syllable is spelled the same in both."""
    p = parse_syllable(token)
    if p is None:
        return None
    onset, nucleus, coda, tone = p
    main, first = tone_index(nucleus, coda, "main"), tone_index(nucleus, coda, "first")
    if not tone or main == first:
        return None
    word = nfc(token).lower()
    if word == render(onset, nucleus, coda, tone, main):
        return "main"
    if word == render(onset, nucleus, coda, tone, first):
        return "first"
    return None


def canonical_tone(token: str) -> str:
    """One syllable with its tone on the main vowel; anything that isn't a syllable is unchanged."""
    p = parse_syllable(token)
    if p is None or p[1] not in NUCLEI:
        return token
    onset, nucleus, coda, tone = p
    if token != token.lower():
        return token  # callers lowercase first; keep odd casing intact
    return render(onset, nucleus, coda, tone, tone_index(nucleus, coda, "main"))


# The onsets after which an open syllable is written with either i or y ("kỹ/kĩ", "lý/lí", "Mỹ/Mĩ",
# "tỷ/tỉ", "sỹ/sĩ", "quý/quí"). After đ, ch, th, ph, kh, nh, b, g... only i is written ("đi", "khi").
IY_ONSETS = frozenset({"h", "k", "l", "m", "t", "s", "v", "d", "n", "qu"})


def merge_iy(token: str) -> str:
    """ "kỹ" -> "kĩ", "lý" -> "lí", "ty" -> "ti", "quy" -> "qui": open syllables after IY_ONSETS."""
    p = parse_syllable(token)
    if p is None or token != token.lower():
        return token
    onset, nucleus, coda, tone = p
    if nucleus != "y" or coda or onset not in IY_ONSETS:
        return token
    return render(onset, "i", "", tone, 0)


def iy_variant(token: str) -> str | None:
    """ "y" or "i" when the syllable is one of the i/y pairs (kỹ/kĩ), else None."""
    p = parse_syllable(token)
    if p is None:
        return None
    onset, nucleus, coda, _ = p
    if nucleus in ("i", "y") and not coda and onset in IY_ONSETS:
        return nucleus
    return None


# --- numbers ------------------------------------------------------------------------------------

_UNITS = {
    "không": 0,
    "một": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "năm": 5,
    "sáu": 6,
    "bảy": 7,
    "bẩy": 7,
    "tám": 8,
    "chín": 9,
}
# A last digit after "mười" or "X mươi": "mốt", "tư", "lăm", "nhăm" join the units; "năm" does not,
# because "mười năm" and "hai mươi năm" mean ten and twenty years.
_TAIL = {
    "một": 1,
    "mốt": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "tư": 4,
    "lăm": 5,
    "nhăm": 5,
    "sáu": 6,
    "bảy": 7,
    "bẩy": 7,
    "tám": 8,
    "chín": 9,
}


def words_to_int(words: str) -> int | None:
    """Vietnamese number words 0–999 ("mười một" -> 11, "hai mươi lăm" -> 25, "một trăm linh năm" -> 105)."""
    toks = words.split()
    if not toks:
        return None
    total = 0
    if len(toks) >= 2 and toks[1] == "trăm" and _UNITS.get(toks[0], 0) > 0:
        total, toks = 100 * _UNITS[toks[0]], toks[2:]
        if not toks:
            return total
        if toks[0] in ("lẻ", "linh"):
            return total + _UNITS[toks[1]] if len(toks) == 2 and _UNITS.get(toks[1], 0) > 0 else None
    elif len(toks) == 1:
        return _UNITS.get(toks[0])
    if toks[0] == "mười":
        if len(toks) == 1:
            return total + 10
        if len(toks) == 2 and toks[1] in _TAIL and toks[1] != "mốt":
            return total + 10 + _TAIL[toks[1]]
        return None
    if len(toks) >= 2 and _UNITS.get(toks[0], 0) >= 2 and toks[1] == "mươi":
        value = total + 10 * _UNITS[toks[0]]
        if len(toks) == 2:
            return value
        if len(toks) == 3 and toks[2] in _TAIL:
            return value + _TAIL[toks[2]]
    return None


_NUMBER = re.compile(r"(?<![\w.,])\d[\d.,]*\d(?![\w]|[.,]\d)|(?<![\w.,])\d(?![\w.,])")


def _one_number(tok: str) -> str:
    # A group of thousands never follows a lone 0: "0,250" and "0.500" are decimals, so they fall through.
    if re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?", tok):  # 1.500.000 or 1.000,5 (Vietnamese)
        whole, _, dec = tok.partition(",")
        out = whole.replace(".", "") + (f".{dec}" if dec else "")
    elif re.fullmatch(r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", tok):  # 1,500,000 or 1,000.5 (English)
        out = tok.replace(",", "")
    elif re.fullmatch(r"\d+,\d+", tok):  # 2,5 or 3,14159 (decimal comma)
        out = tok.replace(",", ".")
    elif re.fullmatch(r"\d+(?:\.\d+)?", tok):
        out = tok
    else:
        return tok  # 1.2.3, 29.4,5: not a plain number
    if "." in out:
        out = out.rstrip("0").rstrip(".")  # 10.50 -> 10.5, 2.0 -> 2
    return out


def _word_numbers(word: re.Match) -> str:
    w = word.group(0)
    letter = _LETTER.search(w)
    cut = w.find("-", letter.start()) + 1 if letter else 0  # past the first hyphen after a letter; 0: none
    head, code = (w[:cut], w[cut:]) if cut else (w, "")
    return _NUMBER.sub(lambda m: _one_number(m.group(0)), head) + code


def canonical_numbers(text: str) -> str:
    """One form per number: 1.000 / 1,000 -> 1000; 2,5 / 2.50 -> 2.5; 1.000,5 / 1,000.5 -> 1000.5.

    "1,500" and "1.500" read as thousands (three-digit groups), the way models and Vietnamese
    prices write them; a comma before one, two, or four and more digits reads as a decimal comma,
    and so does any separator after a lone 0 ("0,250" = "0.250" = 0.25).

    The digits after a hyphen that follows a letter in the same word are a code's, kept as written:
    the plate "29A-123.40" is not "29A-123.4". A range is numbers ("1.000-2.000", "1,5-2m").
    """
    return re.sub(r"\S+", _word_numbers, text)


# --- the ladder ---------------------------------------------------------------------------------

# Punctuation becomes a space, except . , : / between two digits (2,5 · 1.000 · 10:30 · 12/2026) and a
# hyphen touching a digit (29A-123.45). "TP.HCM" and "TP. HCM" both become "tp hcm".
_KEEP = re.compile(r"(?<=\d)[.,:/](?=\d)|(?<=[^\W_])-(?=\d)|(?<=\d)-(?=[^\W_])")
_DROP = re.compile(r"[^\w\s]|_")


def _basic(text: str) -> str:
    text = nfc(text).casefold()
    kept = {m.start() for m in _KEEP.finditer(text)}
    text = "".join(" " if (i not in kept and _DROP.match(c)) else c for i, c in enumerate(text))
    return " ".join(text.split())


def _per_word(text: str, fn) -> str:
    return _LETTER.sub(lambda m: fn(m.group(0)), text)


def normalize(text, level: str = "basic") -> str:
    """Normalise ``text`` up to ``level`` (one of LEVELS)."""
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; use one of {LEVELS}")
    text = "" if text is None else str(text)
    if level == "raw":
        return text
    if level == "nfc":
        return nfc(text)
    text = _basic(text)
    if level == "basic":
        return text
    text = _per_word(text, canonical_tone)
    if level == "tone":
        return text
    text = _per_word(text, merge_iy)
    if level == "iy":
        return text
    text = canonical_numbers(text)
    value = words_to_int(text)
    return str(value) if value is not None else text


def fold(text) -> str:
    """Every diacritic removed and đ -> d, on top of the "number" level. A diagnostic, never a score."""
    text = normalize(text, "number")
    d = unicodedata.normalize("NFD", text.replace("đ", "d"))
    return nfc("".join(c for c in d if not unicodedata.combining(c)))


# --- language fidelity --------------------------------------------------------------------------

SCRIPTS = {
    "han": re.compile(r"[㐀-䶿一-鿿豈-﫿]"),
    "kana": re.compile(r"[぀-ヿ]"),
    "hangul": re.compile(r"[가-힯ᄀ-ᇿ]"),
    "thai": re.compile(r"[฀-๿]"),
    "cyrillic": re.compile(r"[Ѐ-ӿ]"),
    "replacement": re.compile("�"),
}


def script_leaks(text) -> list[str]:
    """Non-Latin scripts found in ``text``: Chinese characters in a Vietnamese answer, say."""
    text = text or ""
    return [name for name, rx in SCRIPTS.items() if rx.search(text)]


def word_tokens(text) -> list[str]:
    return _LETTER.findall(nfc(text or "").lower())


def _has_vi_mark(word: str) -> bool:
    return any(c in _VI_ONLY or c in _TONE_CHARS for c in unicodedata.normalize("NFD", word)) or "đ" in word


# English words that carry grammar, not names: their presence means the model switched language.
# Names, brands and signs read from an image ("Honda", "Superstore", "TP.HCM") are not counted.
EN_FUNCTION = frozenset(
    """the and of is are was were be been being with for from this that these those there
    here it its they them their which who whom what where when why how not but or if then than also into
    about after before because while during without between each every some any all both image picture
    photo shows showing shown answer""".split()
)


def answer_language(text, context: str = "") -> str:
    """ "vi", "en", "mixed", "other" (another script) or "short" (too little text to tell).

    "en": no Vietnamese word at all, or English grammar words with no Vietnamese mark. "mixed":
    Vietnamese with English grammar words ("Xe này is màu đỏ", "The answer is Hòa Bình"). Foreign
    names alone ("Cửa hàng Honda", "TP.HCM") stay "vi": scene text is full of them. Words that also
    appear in ``context`` (the question and the references) never count against the answer.
    """
    if script_leaks(text):
        return "other"
    words = word_tokens(text)
    if not words:
        return "short"
    seen = set(word_tokens(context))
    marked = any(_has_vi_mark(w) for w in words)
    vi = sum(is_syllable(w) for w in words)
    grammar = sum(w in EN_FUNCTION and w not in seen for w in words)
    if vi == 0:
        return "en" if len(words) >= 2 else "short"
    if not marked:
        return "en" if grammar else "short"  # "red car" / "ba xe" can't be told apart
    if grammar >= 2 or (grammar and grammar / len(words) > 0.1):
        return "mixed"
    return "vi"


_ABBREVIATIONS = frozenset(
    """tp hcm tnhh mtv tm dv kp tt km kg mg ml cm mm www vn com net org vnd usd ok
    wifi atm sms gps tv mc qr""".split()
)


def untranslated_words(text, context: str = "") -> list[str]:
    """Lowercase foreign words in running text that the question and references don't contain.

    A rough signal of English words left untranslated ("một chiếc bicycle", "xe vehicles"); names
    read from the image are usually capitalised and so left out. Read it on prose answers (camera
    scenes, video descriptions), not on scene text.
    """
    seen = set(word_tokens(context))
    out = []
    for m in _LETTER.finditer(nfc(text or "")):
        w = m.group(0)
        low = w.lower()
        if w == low and len(low) >= 3 and low not in seen and low not in _ABBREVIATIONS and not is_syllable(low):
            out.append(low)
    return out


def foreign_word_share(text) -> float:
    """Share of word tokens that are not well-formed Vietnamese syllables (English words, junk)."""
    words = word_tokens(text)
    if not words:
        return 0.0
    return sum(not is_syllable(w) for w in words) / len(words)
