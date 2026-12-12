"""Answer metrics: exact match, token F1, ANLS, containment, BLEU, choice and yes/no parsing.

Every text metric takes a ``level`` from ``vieval.text.LEVELS``; ``ladder`` scores one answer at
every level, so a report can show what each Vietnamese normalisation is worth. Standard library only.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .text import LEVELS, fold, nfc, normalize


def _refs(refs) -> list[str]:
    """The usable references: a reference that is empty after basic normalisation ("?") is dropped."""
    if refs is None:
        return []
    if isinstance(refs, str):
        refs = [refs]
    return [str(r) for r in refs if r is not None and normalize(str(r), "basic")]


# --- string metrics -------------------------------------------------------------------------------


def exact(pred, refs, level="basic") -> float:
    p = normalize(pred, level)
    return float(any(p == normalize(r, level) for r in _refs(refs)))


def _f1(p_tokens: list[str], r_tokens: list[str]) -> float:
    if not p_tokens or not r_tokens:
        return float(p_tokens == r_tokens)
    common = Counter(p_tokens) & Counter(r_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p_tokens), same / len(r_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(pred, refs, level="basic") -> float:
    """SQuAD-style token F1 on whitespace tokens. Vietnamese tokens are syllables."""
    p = normalize(pred, level).split()
    return max((_f1(p, normalize(r, level).split()) for r in _refs(refs)), default=0.0)


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred, refs, level="basic", tau=0.5) -> float:
    """Average Normalized Levenshtein Similarity for one answer (DocVQA / InfographicVQA)."""
    p = normalize(pred, level)
    best = 0.0
    for r in _refs(refs):
        r = normalize(r, level)
        if not p and not r:
            return 1.0
        nl = levenshtein(p, r) / max(len(p), len(r), 1)
        best = max(best, 1 - nl if nl < tau else 0.0)
    return best


def contains(pred, refs, level="basic") -> float:
    """1 when a reference appears in the answer as whole tokens ("biển số là 29a-123.45" ⊇ "29a-123.45")."""
    p = f" {normalize(pred, level)} "
    return float(any(r and f" {r} " in p for r in (normalize(x, level) for x in _refs(refs))))


def ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def bleu(preds, refs_list, level="basic", max_n=4, weights=None) -> float:
    """Corpus BLEU (Papineni et al.) on whitespace tokens, without smoothing, in [0, 1]."""
    weights = weights or [1 / max_n] * max_n
    match, total = [0] * max_n, [0] * max_n
    hyp_len = ref_len = 0
    for pred, refs in zip(preds, refs_list, strict=True):
        p = normalize(pred, level).split()
        rs = [normalize(r, level).split() for r in _refs(refs)] or [[]]
        hyp_len += len(p)
        ref_len += min((abs(len(r) - len(p)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            pc = ngrams(p, n)
            best: Counter[tuple[str, ...]] = Counter()
            for r in rs:
                best |= ngrams(r, n)
            match[n - 1] += sum(min(c, best[g]) for g, c in pc.items())
            total[n - 1] += max(len(p) - n + 1, 0)
    if hyp_len == 0 or any(m == 0 for m, w in zip(match, weights, strict=True) if w):
        return 0.0
    log_p = sum(w * math.log(m / t) for m, t, w in zip(match, total, weights, strict=True) if w)
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return bp * math.exp(log_p)


def substring(pred, refs, level="basic") -> float:
    """1 when a reference appears anywhere in the answer (MTVQA's rule, without token boundaries)."""
    p = normalize(pred, level)
    return float(any(r and r in p for r in (normalize(x, level) for x in _refs(refs))))


STRING_METRICS = {"exact": exact, "f1": token_f1, "anls": anls, "contains": contains, "substring": substring}


# --- official scorers reproduced as written, so numbers compare with published ones ---------------


def mtvqa_acc(pred, refs) -> float:
    """MTVQA's scripts/acc.py: the stripped, lowercased reference must be a substring of the answer,
    lowercased with every '.' removed. The reference keeps its dots, so a Vietnamese number such
    as "50.000" never matches, whatever the model says."""
    if pred is None:
        return 0.0
    p = str(pred).lower().replace(".", "")
    return float(any(str(r).strip().lower() in p for r in _refs(refs)))


def _lcs(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def indel_ratio(a: str, b: str) -> float:
    """python-Levenshtein's ``ratio``: 1 - indel distance / (len a + len b) = 2 LCS / (len a + len b)."""
    if not a and not b:
        return 1.0
    return 2 * _lcs(a, b) / (len(a) + len(b))


def viinfographic_anls(pred, refs) -> float:
    """ViInfographicVQA's src/common/metrics.py as written: the answer is lowercased, stripped, loses
    quotes and a trailing "."; the score is Levenshtein.ratio (an indel ratio, not the edit distance
    of the paper's ANLS), kept when it reaches 0.5."""
    if pred is None:
        return 0.0
    p = str(pred).lower().strip().rstrip(".").replace('"', "").rstrip(">").lstrip("<")
    p = p.replace('"', "").rstrip(".").lower()
    best = 0.0
    for g in _refs(refs):
        score = indel_ratio(p, g.lower())
        best = max(best, score if score >= 0.5 else 0.0)
    return best


def braces_letter(text) -> str | None:
    """The last {X} in an answer: VMMU's official answer format."""
    if text is None:
        return None
    found = re.findall(r"\{\s*([A-Za-z0-9])\s*\}", str(text))
    return found[-1].upper() if found else None


OFFICIAL = {"mtvqa_acc": mtvqa_acc, "viinfographic_anls": viinfographic_anls}
OFFICIAL_CHOICE = {"braces_letter": braces_letter}


def ladder(pred, refs, metric="exact") -> dict[str, float]:
    """The metric at every normalisation level, plus ``fold`` (diacritics stripped, diagnostic).

    Each rung accepts what any rung below it accepted (a running maximum), so a rung never costs
    points: "hai" in "câu trả lời là hai" still contains the reference "hai" after the number rung
    turns a bare "hai" into "2".
    """
    fn = STRING_METRICS[metric]
    out, best = {}, 0.0
    for level in LEVELS:
        best = max(best, fn(pred, refs, level))
        out[level] = best
    out["fold"] = max(best, fn(fold(pred), [fold(r) for r in _refs(refs)], "raw"))
    return out


# --- choices --------------------------------------------------------------------------------------

# Markdown emphasis may close before the colon or after it ("**Đáp án đúng**: B", "**Đáp án đúng:** B"), and
# open after "phương án" / "option" ("Đáp án: phương án **B**").
# Each run of spaces and emphasis follows a word or mark it cannot take ("là", the colon, "phương án", a quote),
# so a long run reads in one pass: two adjacent runs that could share it backtrack polynomially (1,600 spaces, 26 s).
_LABEL = (
    r"(?i:đáp\s*án|câu\s*trả\s*lời|trả\s*lời|kết\s*luận|chọn|answer)"
    r"(?:\s*(?i:đúng|cuối\s*cùng|correct|final))?[\s*_]*(?:(?i:là|is)[\s*_]*)?(?:[:：][\s*_]*)?"
    r"(?:(?i:phương\s*án|lựa\s*chọn|option)[\s*_]*)?(?:[\"'“(\[][\"'“(\[*_]*)?"
)


def choice_letter(text, letters="ABCD", options: dict | None = None) -> str | None:
    """The option letter in an answer, or None when the answer doesn't name one clearly.

    In order: the last {X}; the last letter after a label ("Đáp án: B", "Tôi chọn phương án C",
    "Answer: D"); an answer that is only the letter ("B", "(B)", "b."); a leading "B)" or "B."
    followed by the option; the one option whose text the answer gives; a short answer (three
    words or fewer) holding one standalone letter. A long answer without a label is not guessed
    ("Phương án C sai, ..." names C without choosing it).
    """
    if text is None:
        return None
    s = nfc(str(text)).strip()
    if not s:
        return None
    up = "".join(sorted(set(letters.upper())))
    L, low = re.escape(up), re.escape(up.lower())
    braced = re.findall(rf"\{{\s*([{L}])\s*\}}", s)
    if braced:
        return braced[-1]
    labels = re.findall(rf"{_LABEL}([{L}]|[{low}](?=[\s*_\"'”]*(?:$|[).:,\]])))(?![^\W\d_])", s)
    if labels:
        return labels[-1].upper()
    m = re.fullmatch(rf"[\s*_\"'“(\[]*([{L}{low}])[\s).:\]*_\"'”]*", s)
    if m:
        return m.group(1).upper()
    m = re.match(rf"^[\s*_\"'“(\[]*([{L}])[).:]\s", s)
    if m:
        return m.group(1)
    if options:
        target = normalize(s, "number")
        hits = [k for k, v in options.items() if normalize(v, "number") == target]
        if len(hits) == 1:
            return hits[0].upper()
        hits = [
            k for k, v in options.items() if normalize(v, "number") and f" {normalize(v, 'number')} " in f" {target} "
        ]
        if len(hits) == 1:
            return hits[0].upper()
    if len(s.split()) <= 3:
        alone = re.findall(rf"(?<![^\W\d_])([{L}])(?![^\W\d_])", s)
        if len(set(alone)) == 1:
            return alone[-1]
    return None


# --- yes / no -------------------------------------------------------------------------------------

# "có thể / có lẽ / có vẻ / có phải" hedge or ask; "không thể / không rõ / không biết / không chắc"
# decline to answer. Neither is a verdict. Negated verdicts are read as one phrase, so
# "Điều này không đúng" is a no, not the "đúng" at its end.
_HEDGE = r"(?!\s+(?:thể|lẽ|vẻ|phải)(?!\w))"
_DECLINE = r"(?!\s+(?:thể|rõ|biết|chắc|xác\s+định)(?!\w))"
_VERDICT = (
    rf"((?:không|chưa)\s+(?:đúng|phải|có|chính\s+xác)|có{_HEDGE}|đúng|vâng|phải|sai|"
    rf"không{_DECLINE})"
)
_VI_LEAD = re.compile(rf"^[\W_]*{_VERDICT}(?!\w)")
_VI_LABEL = re.compile(  # "**Câu trả lời**: Không": the bold closes before the colon; runs as in _LABEL
    rf"(?:câu trả lời|trả lời|đáp án|kết luận)[\s*_]*(?:là[\s*_]*)?(?:[:：][\s*_]*)?(?:[\"'“”][\s*_\"'“”]*)?"
    rf"{_VERDICT}(?!\w)"
)
_VI_TOKEN = re.compile(rf"(?<!\w){_VERDICT}(?!\w)")
_YES = {"có", "đúng", "vâng", "phải"}
_UNSURE = re.compile(r"(?<!\w)(?:có\s+(?:thể|lẽ|vẻ)|không\s+(?:thể|rõ|biết|chắc|xác\s+định))(?!\w)")


def _verdict(token: str) -> str:
    return "yes" if re.sub(r"\s+", " ", token) in _YES else "no"


def yes_no(text) -> str | None:
    """ "yes", "no" or None from a Vietnamese or English answer.

    In order: a leading Có / Đúng / Vâng / Phải or Không / Sai / Không có / Không phải; a leading
    yes / no; the verdict after a label ("Câu trả lời: Sai"); the last verdict word in Vietnamese
    text; the last yes / no in English text. Hedges ("có thể", "có lẽ", "có vẻ") are never a yes.
    """
    if text is None or not str(text).strip():
        return None
    s = nfc(str(text)).strip().lower()
    m = _VI_LEAD.match(s)
    if m:
        return _verdict(m.group(1))
    m = re.match(r"^[\W_]*(yes|no)\b", s)
    if m:
        return m.group(1)
    labels = _VI_LABEL.findall(s)
    if labels:
        return _verdict(labels[-1])
    if _UNSURE.search(s):
        return None  # "Có thể có, nhưng không rõ": the model didn't decide
    tokens = _VI_TOKEN.findall(s)
    if tokens:
        return _verdict(tokens[-1])
    found = re.findall(r"\b(yes|no)\b", s)
    return found[-1] if found else None
