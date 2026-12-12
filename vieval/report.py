"""Read runs out: the scoreboard, run-against-run tests, where the points go, language fidelity,
health, a native reviewer's sheet and a progress card for a team's tracking doc. Standard library only.
"""

from __future__ import annotations

import csv
import html
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from .data import load_benchmark
from .fsio import read_json
from .stats import detectable, mcnemar_p, paired, verdict, verdict_words
from .text import LEVELS


@dataclass
class Run:
    path: Path
    metrics: dict
    scores: list[dict]
    meta: dict = field(default_factory=dict)  # run.json: how the answers were generated

    @property
    def label(self) -> str:
        return self.path.name

    def bench(self, name: str) -> dict | None:
        return next((b for b in self.metrics["benchmarks"] if b["benchmark"] == name), None)

    def item_scores(self, name: str, key: str = "fair") -> dict[str, float]:
        """Scored, answered items only: an item without a reference has no score to compare, and an
        item whose call failed has no answer (an older scores.jsonl scored those 0)."""
        return {
            r["id"]: r[key]
            for r in self.scores
            if r["benchmark"] == name and r.get(key) is not None and r.get("answered", True)
        }

    def with_reference(self, name: str) -> set:
        return {r["id"] for r in self.scores if r["benchmark"] == name and r.get("scored", True)}

    @property
    def incomplete(self) -> bool:
        return self.metrics.get("status") == "incomplete" or any(
            isinstance(b, dict) and (b.get("errors") or b.get("missing")) for b in self.metrics.get("benchmarks") or []
        )


def load_run(path) -> Run:
    p = Path(path)
    metrics = read_json(p / "metrics.json")
    scores = [
        json.loads(line) for line in (p / "scores.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    meta = read_json(p / "run.json") if (p / "run.json").is_file() else {}
    return Run(path=p, metrics=metrics, scores=scores, meta=meta if isinstance(meta, dict) else {})


# --- how two runs' answers were generated --------------------------------------------------------

# The generation settings a paired comparison assumes the two runs share (run.json's ``generation``).
SETTINGS = (
    ("so_style", "structured outputs (--so-style)"),
    ("thinking", "thinking"),
    ("lang", "prompt language"),
    ("system", "system prompt"),
    ("temperature", "temperature"),
    ("extra_body", "extra body"),
)
NOT_ALIKE = "not generated alike"


def _generation(meta: dict) -> dict:
    """A run.json's generation settings; an older run.json recorded a few of them at the top level."""
    gen = meta.get("generation") if isinstance(meta, dict) else None
    if isinstance(gen, dict):
        return gen
    return {k: meta[k] for k in ("lang", "so_style", "thinking", "temperature") if isinstance(meta, dict) and k in meta}


def _setting(key: str, value) -> str:
    """A setting as a line shows it; run.json is read from disk, so any JSON type is shown, never trusted."""
    if key == "thinking" and (value is None or isinstance(value, bool)):
        return {None: "not sent", True: "on", False: "off"}[value]
    if key == "system":
        if not value:
            return "none"
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        return repr(text if len(text) <= 40 else text[:40] + "…")
    if key == "extra_body":
        return json.dumps(value or {}, ensure_ascii=False, sort_keys=True, default=str)[:80]
    return str(value)[:80]


def _same(key: str, x, y) -> bool:
    """Whether two runs share a setting; no system prompt and an empty one, no extra body and {}, are alike."""
    if key == "system":
        return (x or None) == (y or None)
    if key == "extra_body":
        return (x or {}) == (y or {})
    return x == y


def setting_differences(a: Run, b: Run) -> list[str]:
    """How the answers of two runs were generated differently, one line each, from their run.json: the
    structured-output style, the thinking switch, the prompt language, the system prompt, temperature,
    extra body fields, and the max tokens and prompt templates of the benchmarks they share. A paired change
    between such runs may come from the settings rather than the model. Only what both recorded is compared."""
    ga, gb = _generation(a.meta), _generation(b.meta)
    out = [
        f"{label}: {_setting(key, ga[key])} in {a.label}, {_setting(key, gb[key])} in {b.label}"
        for key, label in SETTINGS
        if key in ga and key in gb and not _same(key, ga[key], gb[key])
    ]

    def entries(meta: dict) -> dict:
        listed = meta.get("benchmarks")
        if not isinstance(listed, list):
            return {}
        return {e["name"]: e for e in listed if isinstance(e, dict) and isinstance(e.get("name"), str)}

    ea, eb = entries(a.meta), entries(b.meta)
    for name in sorted(set(ea) & set(eb), key=str):
        ta, tb = ea[name].get("max_tokens"), eb[name].get("max_tokens")
        if isinstance(ta, dict) and isinstance(tb, dict) and ta != tb:
            tasks = sorted(k for k in set(ta) | set(tb) if ta.get(k) != tb.get(k))
            out.append(f"{name}: max tokens " + ", ".join(f"{k} {ta.get(k)} vs {tb.get(k)}" for k in tasks))
        pa, pb = ea[name].get("prompt_sha256"), eb[name].get("prompt_sha256")
        if pa and pb and pa != pb:
            out.append(f"{name}: other prompt templates (the card's prompts changed between the runs)")
    return out


def not_alike_note(a: Run, b: Run) -> str | None:
    """One sentence when two runs were not generated alike (``setting_differences``), else None."""
    diffs = setting_differences(a, b)
    if not diffs:
        return None
    return (
        f"{b.label} and {a.label} were {NOT_ALIKE}, so a change between them may come from the settings, not the "
        f"model: {'; '.join(diffs)}."
    )


def pct(x, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{100 * x:.{digits}f}"


def signed(x, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{100 * x:+.{digits}f}"


UNSCORED = "unscored (references withheld)"
NOT_PAIRED = "not compared: no item both runs answered"


def is_unscored(b: dict) -> bool:
    """A benchmark result with no scored item: its references are withheld."""
    return b.get("references") == "withheld" or bool(b.get("items") and b.get("scored_items") == 0)


def unpaired(a: dict, b: dict) -> str:
    """Why two runs' results for one benchmark pair no item: its references are withheld, or no item has an
    answer in both runs (every call of one failed, or they asked other splits)."""
    return UNSCORED if is_unscored(a) or is_unscored(b) else NOT_PAIRED


def measures(b: dict) -> str:
    """What needs no reference: answered, closed answers readable and in the requested form, the
    language of text answers, cut answers, latency."""
    f, lg, lat = b.get("format") or {}, b.get("language") or {}, b.get("latency") or {}
    parts = [f"answered {b.get('answered', 0)}/{b.get('items', 0)}"]
    if f.get("closed_answered"):
        parts.append(f"closed answers parsed {pct(f.get('parsed'))}%, valid format {pct(f.get('valid'))}%")
    if lg.get("as_asked_checked"):
        parts.append(f"text answers in the asked language {pct(lg.get('as_asked'))}%")
    if f.get("cut_by_max_tokens"):
        parts.append(f"{f['cut_by_max_tokens']} cut at max_tokens")
    if lat.get("p50_s") is not None:
        parts.append(f"p50 {lat['p50_s']:.2f} s")
    return ", ".join(parts)


def bench_names(runs: list[Run]) -> list[str]:
    names: list[str] = []
    for r in runs:
        for b in r.metrics["benchmarks"]:
            if b["benchmark"] not in names:
                names.append(b["benchmark"])
    return names


def incomplete_note(run: Run) -> str | None:
    """One line for a run some of whose items have no answer, else None."""
    if not run.incomplete:
        return None
    m = run.metrics
    bs = [b for b in m.get("benchmarks") or [] if isinstance(b, dict)]

    def count(value) -> int:  # a hand-edited or foreign metrics.json may hold "1", 2.5 or null: counted as 0
        return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0

    def total(key: str) -> int:
        return count(m[key]) if key in m else sum(count(b.get(key)) for b in bs)

    items, errors, missing = total("items"), total("errors"), total("missing")
    return (
        f"Incomplete: {run.label}: {errors + missing} of {items} items have no answer ({errors} failed calls, "
        f"{missing} not asked). Its scores cover the answered items only; run it again to ask the rest."
    )


def id_order(item_id) -> tuple:
    """A sort key for item ids, which may mix numbers and text in one split (1, 2, "2b"): numbers first, in
    their order, then the rest as text. Ids all of one kind keep their natural order, so pairings never move."""
    number = isinstance(item_id, (int, float)) and not isinstance(item_id, bool)
    return (not number, item_id if number else str(item_id))


def compare(a: Run, b: Run) -> list[dict]:
    """B against A on the items both runs scored and answered, benchmark by benchmark (fair
    scores). ``dropped`` counts the items both runs have a reference for that one run or both did
    not answer (a failed call): they are left out of the pairing."""
    out = []
    for name in bench_names([a, b]):
        sa, sb = a.item_scores(name), b.item_scores(name)
        ids = sorted(set(sa) & set(sb), key=id_order)
        dropped = len((a.with_reference(name) & b.with_reference(name)) - set(ids))
        if not ids:
            continue
        xa, xb = [sa[i] for i in ids], [sb[i] for i in ids]
        res = paired(xa, xb)
        binary = all(v in (0.0, 1.0) for v in xa + xb)
        disc = sum((x >= 0.5) != (y >= 0.5) for x, y in zip(xa, xb, strict=True)) / len(ids)
        res.update(
            {
                "benchmark": name,
                "items": len(ids),
                "dropped": dropped,
                "verdict": verdict(res),
                "mcnemar_p": mcnemar_p(xa, xb) if binary else None,
                "discordant": disc,
                "detectable": detectable(len(ids), max(disc, 0.05)),
            }
        )
        out.append(res)
    return out


# --- tables -------------------------------------------------------------------------------------


def md_text(value) -> str:
    """Text as Markdown must carry a name (a benchmark title, a model, a run folder, a meta value): on one line,
    since a line break ends a table row or a list item; with "|" escaped, which would end a table cell and put the
    numbers after it under the wrong headers; and with "<" escaped, so it never opens raw HTML in a renderer that
    passes HTML through (pandoc, many site generators)."""
    return " ".join(str(value).splitlines()).replace("|", "\\|").replace("<", "\\<")


def _md(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(md_text(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(md_text(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _html_table(header: list[str], rows: list[list]) -> str:
    th = "".join(f"<th>{html.escape(h)}</th>" for h in header)
    trs = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="t"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def meta_fields(runs: list[Run]) -> list[str]:
    """The meta fields the runs' scored items carry: what ``--by`` can break scores down by."""
    return sorted({k for r in runs for s in r.scores for k in (s.get("meta") or {})})


def slices(runs: list[Run], key: str) -> tuple[list[str], list[list]]:
    """Fair scores per value of an item's ``meta`` field (camera, event type...), run by run."""
    values: dict[tuple[str, str], dict[int, list[float]]] = {}
    for k, r in enumerate(runs):  # by position: two runs' folders may share a name (a/final, b/final)
        for s in r.scores:
            v = (s.get("meta") or {}).get(key)
            if v is None:
                continue
            values.setdefault((s["benchmark"], str(v)), {}).setdefault(k, []).append(s["fair"])
    rows: list[list] = []
    for (bench, v), by_run in sorted(values.items()):
        n = max(len(x) for x in by_run.values())
        cells = []
        for k in range(len(runs)):
            got = by_run.get(k) or []
            scored = [x for x in got if x is not None]  # items without a reference have no score
            cells.append(pct(sum(scored) / len(scored)) if scored else "unscored" if got else "–")
        rows.append([bench, v, n] + cells)
    return ["Benchmark", key, "Items"] + [r.label for r in runs], rows


def sections(runs: list[Run], slice_by: str | None = None) -> list[tuple[str, str, list[str], list[list[str]]]]:
    """(title, note, header, rows) for every section of the readout."""
    names = bench_names(runs)
    out = []
    header = ["Benchmark", "Metric"] + [r.label for r in runs]
    rows = []
    for name in names:
        first = next(b for b in (r.bench(name) for r in runs) if b)
        row = [first["title"], f"{first['primary']['metric']} (n={first['items']})"]
        for r in runs:
            b = r.bench(name)
            if not b:
                row.append("–")
                continue
            p = b["primary"]
            if is_unscored(b):
                row.append(f"{UNSCORED}: {measures(b)}")
                continue
            cell = (
                f"{pct(p['fair'])} [{pct(p['fair_low'], 0)}–{pct(p['fair_high'], 0)}] (official {pct(p['official'])})"
            )
            if b.get("unscored_items"):
                cell += f" on {b['scored_items']} scored items; {b['unscored_items']} have no reference"
            if b.get("errors") or b.get("missing"):
                cell += f"; INCOMPLETE: {b['answered']}/{b['items']} answered, the rest left out"
            row.append(cell)
        rows.append(row)
    out.append(
        (
            "Scoreboard",
            "Fair score with its 95% interval, then the benchmark's official scoring. "
            "Fair = the official metric after the Vietnamese normalisations below. A benchmark whose "
            "references are withheld has no score: what it shows needs none.",
            header,
            rows,
        )
    )
    rows = []
    for r in runs:
        for name in names:
            b = r.bench(name)
            if not b or not b.get("unscored_items"):
                continue
            f, lg, lat = b["format"], b["language"], b["latency"]
            rows.append(
                [
                    r.label,
                    b["title"],
                    b["unscored_items"],
                    f"{b['answered']}/{b['items']}",
                    pct(f.get("parsed")),
                    pct(f.get("valid")),
                    pct(lg.get("as_asked")),
                    f["cut_by_max_tokens"],
                    "–" if lat["p50_s"] is None else f"{lat['p50_s']:.2f}",
                ]
            )
    if rows:
        out.append(
            (
                "Answers without a reference",
                "Items whose references are withheld are answered and measured, not scored: whether "
                "closed answers can be read (parsed) and have exactly the requested form (valid: Có/Không, "
                'a letter, a {"start", "end"} span), whether text answers are in the language asked, '
                "cut answers and latency. A native reader judges them on the review page or sheet.",
                [
                    "Run",
                    "Benchmark",
                    "Without reference",
                    "Answered",
                    "Closed parsed %",
                    "Closed valid %",
                    "In the asked language %",
                    "Cut",
                    "p50 s",
                ],
                rows,
            )
        )
    if len(runs) >= 2:
        base = runs[0]
        rows = []
        for other in runs[1:]:
            done = set()
            for c in compare(base, other):
                done.add(c["benchmark"])
                paired_n = f"{c['items']}" + (
                    f" ({c['dropped']} without an answer left out)" if c.get("dropped") else ""
                )
                rows.append(
                    [
                        c["benchmark"],
                        f"{other.label} − {base.label}",
                        paired_n,
                        signed(c["diff"]),
                        f"[{signed(c['low'])}, {signed(c['high'])}]",
                        f"{c['p']:.3f}",
                        verdict_words(c["verdict"]),
                        pct(c["detectable"]),
                    ]
                )
            for name in names:
                ba, bb = base.bench(name), other.bench(name)
                if name not in done and ba and bb:
                    rows.append([name, f"{other.label} − {base.label}", "–", "–", "–", "–", unpaired(ba, bb), "–"])
        out.append(
            (
                "Run against run",
                "Paired on the same items (bootstrap): items one run or both did not answer (a failed call) are "
                "left out, and Paired says how many. 'Detectable' is the smallest change this many items "
                "would show 80% of the time, given how often the two runs disagree.",
                ["Benchmark", "Change", "Paired", "Points", "95% interval", "p", "Verdict", "Detectable (points)"],
                rows,
            )
        )
    rows = []
    for r in runs:
        for name in names:
            b = r.bench(name)
            if not b or not b.get("ladders"):
                continue
            metric = b["primary"]["metric"] if b["primary"]["metric"] in b["ladders"] else next(iter(b["ladders"]))
            lad = b["ladders"][metric]
            steps = [pct(lad["raw"])] + [
                signed(lad[lvl] - lad[prev]) for prev, lvl in zip(LEVELS, LEVELS[1:], strict=False)
            ]
            rows.append(
                [r.label, b["title"], metric] + steps + [pct(lad["number"]), signed(lad["fold"] - lad["number"])]
            )
    if rows:
        out.append(
            (
                "Where the points go",
                "The text items' metric at each rung: the exact string, then what each Vietnamese "
                "normalisation adds. The last column counts answers right except for their diacritics: "
                "a fluency problem, not scored.",
                [
                    "Run",
                    "Benchmark",
                    "Metric",
                    "raw",
                    "+NFC",
                    "+basic",
                    "+tone",
                    "+i/y",
                    "+number",
                    "fair",
                    "+diacritics only",
                ],
                rows,
            )
        )
    rows = []
    for r in runs:
        for name in names:
            b = r.bench(name)
            if not b or not b["language"]["checked"]:
                continue
            lg = b["language"]
            rows.append(
                [
                    r.label,
                    b["title"],
                    lg["checked"],
                    pct(lg["vi"]),
                    pct(lg["mixed"]),
                    pct(lg["en"]),
                    pct(lg["other_script"]),
                    pct(lg["foreign_word_share"]),
                ]
            )
    if rows:
        out.append(
            (
                "Language fidelity",
                "Answers to items whose reference is Vietnamese text (or, without a reference, whose question is "
                "Vietnamese). Mixed = Vietnamese with English grammar "
                "words (names and signs read from the image don't count); other script = Chinese, Japanese, "
                "Korean, Thai or Cyrillic characters. Untranslated words = lowercase foreign words the question "
                "and references don't contain: meaningful on prose answers, rough on scene text.",
                [
                    "Run",
                    "Benchmark",
                    "Checked",
                    "Vietnamese %",
                    "Mixed %",
                    "English %",
                    "Other script %",
                    "Untranslated words %",
                ],
                rows,
            )
        )
    rows = []
    for r in runs:
        for name in names:
            b = r.bench(name)
            if not b:
                continue
            f, lat = b["format"], b["latency"]
            rows.append(
                [
                    r.label,
                    b["title"],
                    b["items"],
                    b["answered"],
                    b["errors"],
                    b["missing"],
                    f["unparsed"],
                    f["not_compliant"],
                    f["cut_by_max_tokens"],
                    "–" if lat["p50_s"] is None else f"{lat['p50_s']:.2f}",
                    "–" if lat["p95_s"] is None else f"{lat['p95_s']:.2f}",
                    lat["output_tokens_median"] or "–",
                ]
            )
    out.append(
        (
            "Run health",
            "Failed calls, answers the scorer could not read, ignored constraints, cut answers, latency.",
            [
                "Run",
                "Benchmark",
                "Items",
                "Answered",
                "Errors",
                "Missing",
                "Unparsed",
                "Not compliant",
                "Cut",
                "p50 s",
                "p95 s",
                "Output tokens",
            ],
            rows,
        )
    )
    rows = []
    for r in runs:
        for name in names:
            b = r.bench(name)
            if not b:
                continue
            for task, t in b["by_task"].items():
                rows.append(
                    [
                        r.label,
                        b["title"],
                        task,
                        t["n"],
                        t.get("scored", t["n"]),
                        pct(t["official"]),
                        pct(t["fair"]),
                        pct(t["parsed"]),
                        pct(t.get("valid")),
                    ]
                )
    out.append(
        (
            "By task",
            "Parsed: a scorer can read the answer; valid: it has exactly the requested form.",
            ["Run", "Benchmark", "Task", "Items", "Scored", "Official %", "Fair %", "Parsed %", "Valid %"],
            rows,
        )
    )
    if slice_by:
        header, rows = slices(runs, slice_by)
        if rows:
            note = (
                f"Fair score per value of the items' meta field '{slice_by}'. "
                "Small slices have wide intervals: read them as pointers, not verdicts."
            )
        else:
            note = no_such_field(runs, slice_by)
        out.append((f"By {slice_by}", note, header, rows))
    return out


def no_such_field(runs: list[Run], key: str) -> str:
    """The line ``--by`` gets for a meta field no item has."""
    fields = meta_fields(runs)
    have = f"the fields they have: {', '.join(fields)}" if fields else "their items carry no meta fields"
    return f"No item of these runs has a meta field '{key}' ({have})."


def render(
    runs: list[Run], fmt: str = "md", title: str = "Vietnamese VLM evaluation", slice_by: str | None = None
) -> str:
    secs = sections(runs, slice_by)
    meta = [
        f"{r.label}: {r.metrics.get('model')} · {r.metrics.get('lang')} · "
        f"{'INCOMPLETE' if r.incomplete else 'finished ' + (r.metrics.get('finished') or '–')}"
        for r in runs
    ]
    warnings = [w for w in (incomplete_note(r) for r in runs) if w]
    warnings += [w for w in (not_alike_note(runs[0], other) for other in runs[1:]) if w]
    warnings += [
        f"Benchmark files changed since {r.label} answered: {'; '.join(r.metrics['provenance']['changed'])}"
        for r in runs
        if (r.metrics.get("provenance") or {}).get("changed")
    ]
    if fmt == "md":
        parts = [f"# {md_text(title)}", ""] + [f"> **{md_text(w)}**" for w in warnings] + ([""] if warnings else [])
        parts += [*[f"- {md_text(m)}" for m in meta], ""]
        for name, note, header, rows in secs:
            parts += [f"## {name}", ""] + ([note, ""] if note else []) + [_md(header, rows), ""]
        return "\n".join(parts)
    body = [f"<h1>{html.escape(title)}</h1>"] + [f'<p class="warn"><b>{html.escape(w)}</b></p>' for w in warnings]
    body += ["<ul>" + "".join(f"<li>{html.escape(m)}</li>" for m in meta) + "</ul>"]
    for name, note, header, rows in secs:
        body += (
            [f"<h2>{html.escape(name)}</h2>"]
            + ([f"<p>{html.escape(note)}</p>"] if note else [])
            + [_html_table(header, rows)]
        )
    style = (
        "body{font:15px/1.5 system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 16px;color:#1d1d1f;"
        "background:#fff}h1{font-size:28px}h2{font-size:20px;margin-top:2rem}.t{overflow-x:auto}"
        "table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:4px 10px;"
        "border-bottom:1px solid #ddd;text-align:left;white-space:nowrap}th{background:#f4f4f4}"
        "p{color:#555;max-width:70ch}p.warn{color:inherit;border-left:4px solid #c00;padding:6px 12px;"
        "background:#fff4f4}@media(prefers-color-scheme:dark){body{background:#111;color:#eee}"
        "th{background:#222}th,td{border-color:#333}p{color:#aaa}p.warn{background:#2a1515}}"
    )
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        f'content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>'
        f"<style>{style}</style><body>{''.join(body)}</body></html>"
    )


# --- the native reviewer's sheet ---------------------------------------------------------------


def review_why(s: dict) -> tuple[int, str]:
    """Why an answer is worth a native reader's time, as (rank, reason); lower ranks first.

    Official and fair disagree; right except for diacritics; mixed or foreign-language answers;
    answers without a reference, which only a reader can judge (those not in the requested form
    first); wrong answers; then right ones (to check the scorer's yes as well as its no). The
    reviewer's sheet and the web reviewer both order answers by it. An item without an answer
    (a failed call) comes last: there is nothing to read.
    """
    if s.get("answered") is False:
        return 7, "no answer"
    scored = s.get("scored", True) and s.get("fair") is not None
    if scored and s["official"] != s["fair"]:
        return 0, "official and fair disagree"
    if s.get("diacritic_only"):
        return 1, "right except for diacritics"
    if s.get("lang_answer") in ("mixed", "en", "other") and s.get("lang_ref") == "vi":
        return 2, f"answer language: {s['lang_answer']}"
    if not scored:
        if s.get("valid") is False or s.get("parsed") is False:
            return 3, "no reference; not in the requested form"
        return 4, "no reference: a reader judges it"
    if s["fair"] < 1:
        return 5, "scored wrong"
    return 6, "scored right"


def review_sheet(run: Run, out_path, n: int = 30, bench_paths: dict[str, str] | None = None) -> int:
    """Up to ``n`` answers per benchmark for a native speaker, the informative ones first.

    Order: official and fair disagree; right except for diacritics; mixed or foreign-language
    answers; wrong answers; then right ones (to check the scorer's yes as well as its no).
    """
    meta = read_json(run.path / "run.json")
    preds = {}
    for line in (run.path / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
            preds[(r["benchmark"], r["id"])] = r
        except (json.JSONDecodeError, KeyError):
            continue
    rows = []
    for b in meta["benchmarks"]:
        bench = load_benchmark((bench_paths or {}).get(b["name"]) or b["path"])
        items = {it["id"]: it for it in bench.items(b["split"], limit=b.get("limit"), seed=b.get("seed", 2026))}
        scored = [s for s in run.scores if s["benchmark"] == b["name"] and s.get("answered")]
        why = review_why

        for s in sorted(scored, key=lambda s: (why(s)[0], id_order(s["id"])))[:n]:
            it = items.get(s["id"], {})
            media = it.get("image") or it.get("video") or ""
            rows.append(
                {
                    "id": s["id"],
                    "benchmark": s["benchmark"],
                    "task": s["task"],
                    "question": it.get("question", ""),
                    "media": media if isinstance(media, str) else ";".join(media),
                    "reference": " | ".join(map(str, it.get("answers") or [])),
                    "answer": (preds.get((s["benchmark"], s["id"])) or {}).get("prediction", ""),
                    "auto_fair": "" if s.get("fair") is None else s["fair"],
                    "auto_lang": s.get("lang_answer", ""),
                    "why": why(s)[1],
                    "verdict": "",
                    "note": "",
                }
            )
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["id"])
        w.writeheader()
        w.writerows({k: safe_cell(v) for k, v in row.items()} for row in rows)
    return len(rows)


FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def safe_cell(value):
    """A spreadsheet cell that never starts a formula: text beginning with = + - @, a tab or a carriage
    return gets a leading apostrophe, which a spreadsheet shows as text (OWASP's advice on CSV
    injection). A model's answer or a question could otherwise run as a formula when the native
    reader opens the sheet. Numbers stay numbers."""
    if isinstance(value, str) and value.startswith(FORMULA_STARTS):
        return "'" + value
    return value


# --- a progress card ----------------------------------------------------------------------------


def progress_card(runs: list[Run]) -> str:
    """A short Markdown block for a team's tracking doc: the latest run against the one before."""
    latest = runs[-1]
    lines = [
        f"**Evaluation: {md_text(latest.label)}** ({md_text(latest.metrics.get('model'))}, "
        f"{md_text(latest.metrics.get('lang'))}, finished {latest.metrics.get('finished') or '–'})",
        "",
    ]
    note = incomplete_note(latest)
    if note:
        lines += [f"**{md_text(note)}**", ""]
    previous = runs[-2] if len(runs) >= 2 else None
    changes = {c["benchmark"]: c for c in compare(previous, latest)} if previous else {}
    diffs = setting_differences(previous, latest) if previous else []
    if diffs:
        listed = md_text("; ".join(diffs))
        lines += [f"**Not generated alike** (a change may come from these, not the model): {listed}.", ""]
    lines += ["| Benchmark | Fair | Official | Change | Verdict |", "|---|---|---|---|---|"]
    notes = []
    for b in latest.metrics["benchmarks"]:
        p = b["primary"]
        c = changes.get(b["benchmark"])
        if is_unscored(b):
            lines.append(f"| {md_text(b['title'])} | unscored | – | – | references withheld |")
            notes.append(f"{b['title']}: {UNSCORED}: {measures(b)}.")
            continue
        title = b["title"] + (f" ({b['scored_items']} of {b['items']} scored)" if b.get("unscored_items") else "")
        before = previous.bench(b["benchmark"]) if previous else None
        why = verdict_words(c["verdict"]) if c else unpaired(before, b) if before else "first run"
        lines.append(
            f"| {md_text(title)} | {pct(p['fair'])} | {pct(p['official'])} | {signed(c['diff']) if c else '–'} | {why} |"
        )
    for b in latest.metrics["benchmarks"]:
        if is_unscored(b):
            continue
        lad = b.get("ladders", {}).get(b["primary"]["metric"])
        if lad and lad["number"] - lad["basic"] >= 0.01:
            notes.append(
                f"{b['title']}: Vietnamese normalisation adds {signed(lad['number'] - lad['basic'])} points "
                f"over basic exact match."
            )
        if lad and lad["fold"] - lad["number"] >= 0.01:
            notes.append(
                f"{b['title']}: {signed(lad['fold'] - lad['number'])} points of answers are right except for "
                f"their diacritics (fluency)."
            )
        lg = b.get("language", {})
        if lg.get("checked") and (lg.get("vi") or 0) < 0.95:
            notes.append(f"{b['title']}: {pct(lg.get('vi'))}% of answers expected in Vietnamese are in Vietnamese.")
        if b["format"]["unparsed"] or b["errors"]:
            notes.append(f"{b['title']}: {b['format']['unparsed']} unparsed answers, {b['errors']} failed calls.")
    if notes:
        lines += ["", "**What to look at**", ""] + [f"- {md_text(x)}" for x in notes[:6]]
    return "\n".join(lines) + "\n"
