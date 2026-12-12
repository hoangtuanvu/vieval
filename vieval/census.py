"""How a benchmark's references are spelled, and what that costs a model under exact match.

Vietnamese allows two tone placements (hòa / hoà) and two i/y spellings (kỹ / kĩ). A reference set
typed by many annotators mixes them. A model that writes one convention consistently then loses
every item whose references use only the other one, however right it is: a ceiling the official
scorer imposes before the model answers anything. ``census`` measures that ceiling from the data
alone, and the clashes where a question and its own answer spell the same word differently.
"""

from __future__ import annotations

from typing import Any

from .data import Benchmark
from .text import canonical_tone, is_syllable, iy_variant, merge_iy, nfc, tone_style, word_tokens


def _spellings(text: str):
    """(tone key, iy key, word) for every word that has a tone-placement or i/y alternative."""
    for w in word_tokens(text):
        if tone_style(w):
            yield "tone", canonical_tone(w), w
        if iy_variant(w):
            yield "iy", merge_iy(canonical_tone(w)), canonical_tone(w)


def census(bench: Benchmark, split: str | None = None, examples: int = 5) -> dict:
    """Spelling variation in a benchmark's references, measured per word, and its cost.

    A word *alternates* when the references themselves spell it both ways (``hòa`` in some items,
    ``hoà`` in others). The ceiling counts the items that use a word's minority spelling and no
    majority spelling: even a model that picks, for every word, the spelling the references use
    most often loses those items under exact match. Words spelled one way throughout never count,
    so native words that only take i ("đi", "mì") don't inflate it.
    """
    items = bench.items(split)
    text_items = [it for it in items if it.get("task", "short") in ("short", "open")]
    n_answers = 0
    non_nfc: list[str] = []
    variants: dict[str, dict[str, dict[str, set[str]]]] = {"tone": {}, "iy": {}}  # kind -> key -> spelling -> ids
    clash = []
    words = invalid = 0
    for it in text_items:
        refs = [str(a) for a in it.get("answers") or [] if str(a).strip()]
        n_answers += len(refs)
        if any(r != nfc(r) for r in refs):
            non_nfc.append(it["id"])
        for r in refs:
            for kind, key, spelling in _spellings(r):
                variants[kind].setdefault(key, {}).setdefault(spelling, set()).add(it["id"])
            for w in word_tokens(r):
                words += 1
                invalid += not is_syllable(w)
        q_words = {canonical_tone(merge_iy(w)): w for w in word_tokens(it.get("question", ""))}
        hit = next(
            (
                {"id": it["id"], "question_word": q_words[k], "answer_word": w}
                for r in refs
                for w in word_tokens(r)
                if (k := canonical_tone(merge_iy(w))) in q_words and q_words[k] != w
            ),
            None,
        )
        if hit:
            clash.append(hit)
    n = len(text_items)
    out: dict[str, Any] = {
        "benchmark": bench.name,
        "split": split or bench.default_split(),
        "text_items": n,
        "answers": n_answers,
        "non_nfc_items": len(non_nfc),
        "question_answer_clash": len(clash),
        "invalid_syllable_share": invalid / words if words else None,
    }
    lost_all: set[str] = set()
    for kind in ("tone", "iy"):
        alternating = {k: v for k, v in variants[kind].items() if len(v) > 1}
        lost: set[str] = set()
        rows = []
        for spellings in alternating.values():
            majority = max(spellings, key=lambda s: (len(spellings[s]), s))
            for spelling, ids in spellings.items():
                if spelling != majority:
                    lost |= ids - spellings[majority]
            rows.append(
                (
                    sum(len(i) for i in spellings.values()),
                    {sp: len(ids) for sp, ids in sorted(spellings.items(), key=lambda x: -len(x[1]))},
                )
            )
        lost_all |= lost
        rows.sort(key=lambda r: -r[0])
        out[kind] = {
            "words_with_both_spellings": len(alternating),
            "items_using_such_a_word": len(set().union(*[i for v in alternating.values() for i in v.values()]))
            if alternating
            else 0,
            "items_lost": len(lost),
            "top_words": [r[1] for r in rows[:examples]],
        }
    out["ceiling_loss"] = {
        "tone": out["tone"]["items_lost"] / n if n else None,
        "iy": out["iy"]["items_lost"] / n if n else None,
        "nfc": len(non_nfc) / n if n else None,
        "any_spelling": len(lost_all) / n if n else None,
    }
    out["examples"] = {"clash": clash[:examples], "non_nfc": non_nfc[:examples]}
    return out
