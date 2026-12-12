"""The benchmark format: one folder per benchmark, the same for public sets and your own data.

    bench/<name>/
      benchmark.json      the card: what it is, where it came from, how it is scored
      <split>.jsonl       one item per line
      media/...           images and videos, referenced by path relative to the folder

An item:

    {"id": "mybench/test/0001",
     "task": "short",                      # short | choice | yes_no | open | temporal
     "question": "Biển số của xe màu trắng là gì?",
     "lang": "vi",
     "image": "media/0001.jpg",            # or a list of images, or null
     "video": null,                        # or "media/clip.mp4"
     "answers": ["29A-123.45"],            # every accepted answer; for choice items, the letter
     "choices": null,                      # {"A": "...", "B": "..."} for choice items
     "meta": {}}                           # kept with the results, never scored

Optional item fields: ``question_<lang>`` (the same question in another language, e.g.
``question_en``: a run in that language asks it). Optional card fields: ``media_root`` (where
media paths resolve, for video collections kept elsewhere), ``prompts`` (templates per language
and task; "{question}" sends a question that carries its own answer instruction as it is) and
``references``:

    "complete"   every item has a reference (the default)
    "partial"    some items have none: those are answered and measured, not scored
    "withheld"   no item has one (a test set whose answers are kept back): the benchmark is
                 unscored; a run still measures what needs no reference (answered, format,
                 language, latency, cut answers) and a native reader judges the answers

Your own test set (camera footage, say) is the same folder: write the JSONL and a card, then
``python -m vieval check bench/<name>``. No code, no registration. Standard library only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .fsio import FORMAT, FormatError, atomic_write_json, check_format
from .metrics import STRING_METRICS, yes_no

TASKS = ("short", "choice", "yes_no", "open", "temporal")
CLOSED = ("choice", "yes_no", "temporal")  # answers with a form: a letter, a yes/no word, a time span
REFERENCES = ("complete", "partial", "withheld")
AS_GIVEN = "{question}"  # a template that sends the question as it is
CARD = "benchmark.json"

PROMPTS = {
    "vi": {
        "short": "{question}\nHãy trả lời ngắn gọn bằng một từ hoặc một cụm từ.",
        "choice": "{question}\n{options}\nHãy trả lời bằng chữ cái của phương án đúng.",
        "yes_no": '{question}\nHãy trả lời "Có" hoặc "Không".',
        "open": "{question}\nHãy trả lời bằng tiếng Việt.",
        "temporal": '{question}\nHãy trả về khoảng thời gian dưới dạng {{"start": "MM:SS.s", "end": "MM:SS.s"}}.',
    },
    "en": {
        "short": "{question}\nAnswer the question using a single word or phrase.",
        "choice": "{question}\n{options}\nAnswer with the option's letter from the given choices directly.",
        "yes_no": "{question}\nAnswer yes or no.",
        "open": "{question}",
        "temporal": '{question}\nReturn the time span as {{"start": "MM:SS.s", "end": "MM:SS.s"}}.',
    },
}
MAX_TOKENS = {"short": 64, "choice": 16, "yes_no": 16, "open": 512, "temporal": 64}
YES_NO = {"vi": ["Có", "Không"], "en": ["Yes", "No"]}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:  # a byte-order mark (Notepad, Excel) is read past
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def options_text(choices: dict | None) -> str:
    return "\n".join(f"{k}. {v}" for k, v in sorted((choices or {}).items()))


def subset_order(item_id: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}:{item_id}".encode(), usedforsecurity=False).hexdigest()


@dataclass
class Benchmark:
    root: Path
    card: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.card.get("name") or self.root.name

    @property
    def title(self) -> str:
        return self.card.get("title") or self.name

    @property
    def metrics(self) -> list[str]:
        return list(self.card.get("metrics") or ["exact", "f1"])

    @property
    def primary(self) -> str:
        return self.card.get("primary") or self.metrics[0]

    def splits(self) -> list[str]:
        if self.card.get("splits"):
            return list(self.card["splits"])
        return sorted(p.stem for p in self.root.glob("*.jsonl"))

    def split_file(self, split: str) -> Path:
        """The file of ``split``: the card's ``file`` for it, else ``<split>.jsonl``, inside the benchmark's folder.
        One the card places outside it (by "..", an absolute path or a link) is refused (CardError), as a media
        path outside the media folder is: a benchmark is its folder, as `pack` carries it and the page serves it."""
        info = (self.card.get("splits") or {}).get(split) or {}
        path = self.root / info.get("file", f"{split}.jsonl")
        root, where = self.root.resolve(), path.resolve()
        if where != root and root not in where.parents:
            raise CardError(
                f"{self.root / CARD}: the split {split} is {info.get('file')!r}, outside the benchmark folder: "
                f"move the file into {self.root}"
            )
        return path

    def items(self, split: str | None = None, limit: int | None = None, seed: int = 2026) -> list[dict]:
        """The split's items; with ``limit``, the same seeded subset every time (stable across runs)."""
        split = split or self.default_split()
        rows = read_jsonl(self.split_file(split))
        for r in rows:
            r.setdefault("lang", self.card.get("lang", "vi"))
            r.setdefault("benchmark", self.name)
        if limit and limit < len(rows):
            rows = sorted(rows, key=lambda r: subset_order(str(r["id"]), seed))[:limit]
            rows.sort(key=lambda r: str(r["id"]))
        return rows

    def default_split(self) -> str:
        splits = self.splits()
        for preferred in ("test", "dev", "val", "validation"):
            if preferred in splits:
                return preferred
        if not splits:
            raise FileNotFoundError(f"{self.root}: no split file (*.jsonl)")
        return splits[0]

    def media_root(self) -> Path:
        """Where media paths resolve: the folder itself, or the card's ``media_root`` for media too big
        to copy (a video collection kept once on shared storage)."""
        mr = self.card.get("media_root")
        return (self.root / mr).resolve() if mr else self.root.resolve()

    def media_path(self, rel: str) -> Path:
        base = self.media_root()
        p = (base / rel).resolve()
        if base not in p.parents:
            raise ValueError(f"media path leaves the media folder: {rel}")
        return p

    @property
    def references(self) -> str:
        """ "complete", "partial" (items without a reference are not scored) or "withheld" (none is)."""
        return self.card.get("references") or "complete"

    def template(self, task: str, lang: str) -> str:
        custom = ((self.card.get("prompts") or {}).get(lang) or {}).get(task)
        return custom or PROMPTS.get(lang, PROMPTS["en"])[task]

    def question(self, item: dict, lang: str | None = None) -> str:
        """The question in ``lang``: the item's ``question_<lang>`` when it has one, else ``question``."""
        alt = item.get(f"question_{lang}") if lang else None
        return alt if isinstance(alt, str) and alt.strip() else str(item.get("question", ""))

    def ask_lang(self, item: dict, lang: str | None = None) -> str:
        """The language an item is put to the model in, in a run in ``lang``.

        Usually the run's: its template wraps the item's question. Where the template sends the
        question as it is (questions that carry their own answer instruction, as TAR's do), the
        model reads only the question, so an item with no text in the run's language (no
        ``question_<lang>``, another ``lang``) is asked in its own language, constraints included.
        """
        own = item.get("lang") or self.card.get("lang") or "vi"
        lang = lang or own
        if lang == own or isinstance(item.get(f"question_{lang}"), str):
            return lang
        return own if self.template(item.get("task", "short"), lang).strip() == AS_GIVEN else lang

    def prompt(self, item: dict, lang: str | None = None) -> str:
        lang = self.ask_lang(item, lang)
        return self.template(item.get("task", "short"), lang).format(
            question=self.question(item, lang), options=options_text(item.get("choices"))
        )

    def max_tokens(self, item: dict) -> int:
        task = item.get("task", "short")
        return int((self.card.get("max_tokens") or {}).get(task, MAX_TOKENS[task]))


class CardError(FormatError):
    """A card this vieval cannot read: a folder or a file this user may not read, not JSON, or not a JSON object.
    Like a card from a newer vieval, every command says so in one line (exit 2), never with a traceback."""


def load_benchmark(path) -> Benchmark:
    root = Path(path)
    card_path = root / CARD
    if not card_path.exists():
        return Benchmark(root=root, card={})
    try:
        card = json.loads(card_path.read_text(encoding="utf-8-sig"))  # a byte-order mark is read past
    except OSError as e:  # a folder of that name, or a file this user may not read
        raise CardError(f"{card_path}: cannot be read as a benchmark card ({e.strerror or e})") from None
    except (ValueError, RecursionError) as e:  # not JSON, or not UTF-8 text
        at = f", line {e.lineno} column {e.colno}" if isinstance(e, json.JSONDecodeError) else ""
        raise CardError(f"{card_path}: not a benchmark card (not JSON: {getattr(e, 'msg', e)}{at})") from None
    if not isinstance(card, dict):
        raise CardError(f"{card_path}: not a benchmark card (a JSON object is expected, not a {type(card).__name__})")
    return Benchmark(root=root, card=check_format(card, card_path))


METRICS = ("exact", "f1", "anls", "contains", "substring", "bleu", "accuracy", "iou")


def _split_lines(path: Path):
    """(line number, item, why not) for each non-blank line of a split file: the item when the line is a
    JSON object, else why it is not one, so a damaged line is reported rather than raised."""
    with open(path, encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except (ValueError, RecursionError) as e:
                yield n, None, f"not JSON ({getattr(e, 'msg', 'nested too deep')}, column {getattr(e, 'colno', '?')})"
                continue
            if isinstance(item, dict):
                yield n, item, None
            else:
                yield n, None, f"not an item (a JSON object): {line.strip()[:40]}"


def _card_problems(bench: Benchmark) -> list[str]:
    """What in the card a run cannot use: an unknown metric or references mode, a template that does not
    format, a max_tokens that is not a whole number."""
    card, out = bench.card, []
    if card.get("metrics") is not None and not isinstance(card["metrics"], list):
        out.append('metrics in the card must be a list, e.g. ["exact", "f1"]')
    else:
        out += [f"unknown metric {m!r} in the card" for m in bench.metrics if m not in METRICS]
        primary = card.get("primary")
        if primary is not None and primary not in bench.metrics:
            # The scorer computes the card's metrics only: the scores would carry this name, another's numbers.
            out.append(f"primary {primary!r} is not one of the card's metrics {bench.metrics}")
    if bench.references not in REFERENCES:
        out.append(f"references {bench.references!r} in the card is not one of {REFERENCES}")
    if card.get("media_root") is not None and not isinstance(card["media_root"], str):
        out.append("media_root in the card must be a path")
    prompts = card.get("prompts")
    if prompts is not None and not (isinstance(prompts, dict) and all(isinstance(v, dict) for v in prompts.values())):
        out.append("prompts in the card must be an object of language: {task: template}")
    elif prompts:
        for lang, templates in prompts.items():
            for task, template in templates.items():
                if not isinstance(template, str):
                    out.append(f"prompts: the {lang} template for {task} is not text")
                    continue
                try:
                    sent = template.format(question="QUESTION-7d1e", options="A. ?")
                except (KeyError, IndexError, ValueError, AttributeError, TypeError) as e:
                    out.append(
                        f"prompts: the {lang} template for {task} does not format ({type(e).__name__}: {e}); "
                        "write a literal brace as {{ or }}"
                    )
                    continue
                if template and "QUESTION-7d1e" not in sent:  # an empty template means vieval's own
                    out.append(f"prompts: the {lang} template for {task} never sends the question ({{question}})")
    max_tokens = card.get("max_tokens")
    if max_tokens is not None and not isinstance(max_tokens, dict):
        out.append("max_tokens in the card must be an object of task: tokens")
    elif max_tokens:
        for task, value in max_tokens.items():
            try:
                whole = int(value) >= 1
            except (TypeError, ValueError, OverflowError):
                whole = False
            if not whole:
                out.append(f"max_tokens for {task} must be a whole number of 1 or more, not {value!r}")
    return out


def _paths(value) -> list[str] | None:
    """An item's image field as a list of paths, or None when it is neither a path nor a list of paths."""
    if value in (None, ""):
        return []
    paths = [value] if isinstance(value, str) else value
    return paths if isinstance(paths, list) and all(isinstance(p, str) and p for p in paths) else None


def check(path, deep: bool = True) -> list[str]:
    """Problems that would spoil a run: missing media, unknown tasks, empty answers, bad letters, and the lines
    and fields a run cannot read. Each is one line: a damaged file is reported, never raised."""
    bench = load_benchmark(path)
    problems: list[str] = []
    if not (bench.root / CARD).exists():
        problems.append(f"{CARD} is missing (write one; see `python -m vieval new`)")
    problems += _card_problems(bench)
    splits = bench.card.get("splits")
    if splits is not None and not (
        isinstance(splits, dict)
        and all(isinstance(v, dict) and isinstance(v.get("file", ""), str) for v in splits.values())
    ):
        # Which files hold the items is unknown until the card says it right.
        return problems + ['splits in the card must be an object of split: {"file", "items", "sha256"}']
    from .score import iou  # the scorer's own reading of a span (score imports this module: not at the top)

    media_root_ok = isinstance(bench.card.get("media_root"), (str, type(None)))
    refs_mode = bench.references
    text_scored = 0  # short and open items a run scores with the card's text metrics
    missing: dict[str, list[str]] = {}  # one line per missing file, not one per item using it
    refused: dict[str, list[str]] = {}  # one line per reason the file system gives, not one per item
    for split in bench.splits():
        try:
            path_ = bench.split_file(split)
        except CardError as e:  # a split the card places outside the folder: never read
            problems.append(str(e))
            continue
        info = (bench.card.get("splits") or {}).get(split) or {}
        seen = set()
        try:
            if not path_.is_file():  # a card's "file" may name a folder: "" names the benchmark's own
                what = "a folder, not a split file" if path_.is_dir() else "not a file" if path_.exists() else "missing"
                problems.append(f"{split}: {path_.name} is {what}")
                continue
            if deep and info.get("sha256") and sha256(path_) != info["sha256"]:
                problems.append(f"{split}: {path_.name} does not match its checksum in the card")
            lines = list(_split_lines(path_))
        except UnicodeDecodeError:
            problems.append(f"{split}: {path_.name} is not UTF-8 text")
            continue
        except OSError as e:  # a file this user may not read, a name too long for the file system
            problems.append(f"{split}: {path_.name} cannot be read ({e.strerror or e})")
            continue
        if not lines:  # a run would ask nothing and report a score of no items
            problems.append(f"{split}: {path_.name} holds no items")
            continue
        count = info.get("items")  # the count the web page shows
        if isinstance(count, int) and not isinstance(count, bool) and count != len(lines):
            problems.append(f"{split}: the card says {count} items, {path_.name} has {len(lines)}")
        for n, item, why_not in lines:
            if item is None:
                problems.append(f"{split}:{n}: {why_not}")
                continue
            where = f"{split}:{n} ({item.get('id', '?')})"
            iid = item.get("id")
            if iid is None or iid == "":
                problems.append(f"{where}: no id (every item needs one, unique in its split)")
            elif not isinstance(iid, (str, int, float)) or isinstance(iid, bool):
                problems.append(f"{where}: id must be text or a number")
            elif iid in seen:
                problems.append(f"{where}: duplicate id")
            else:
                seen.add(iid)
            task = item.get("task")
            if task not in TASKS:
                problems.append(f"{where}: task {task!r} is not one of {TASKS}")
            question = item.get("question")
            if question is not None and not isinstance(question, str):  # a run would ask str() of it
                problems.append(f"{where}: question is not text: {str(question)[:40]!r}")
            elif not (question or "").strip():
                problems.append(f"{where}: empty question")
            raw = item.get("answers")
            if raw is not None and not isinstance(raw, list):
                problems.append(f"{where}: answers must be a list")
            answers: list = raw if isinstance(raw, list) else []
            odd = [a for a in answers if a is None or isinstance(a, (bool, list, dict))]
            if odd:  # the scorer reads str() of each: null is the reference "None"
                problems.append(f"{where}: answer {odd[0]!r} is not text (it would be scored as {str(odd[0])!r})")
            refs = [str(a) for a in answers if str(a).strip()]  # what the scorer compares with
            has_ref = bool(refs)
            if has_ref and refs_mode != "withheld":
                if task == "yes_no" and yes_no(refs[0]) is None:
                    problems.append(f"{where}: reference {refs[0]!r} reads as neither yes nor no (Có/Không, Yes/No)")
                if task == "temporal" and iou(refs[0], refs[0]) is None:
                    problems.append(
                        f'{where}: reference {refs[0]!r} is not a time span ({{"start": "MM:SS.s", "end": "MM:SS.s"}})'
                    )
                if task in ("short", "open"):
                    text_scored += 1
            if not has_ref and refs_mode == "complete":
                problems.append(
                    f'{where}: no reference answer (a card whose references are withheld says "references": "withheld")'
                )
            if has_ref and refs_mode == "withheld":
                problems.append(f"{where}: the card says references are withheld, but the item has one")
            for key, value in item.items():
                if key.startswith("question_") and not (isinstance(value, str) and value.strip()):
                    problems.append(f"{where}: {key} is empty or not text")
            if task == "choice":
                choices = item.get("choices") or {}
                if not choices:
                    problems.append(f"{where}: a choice item without choices")
                elif not isinstance(choices, dict):
                    problems.append(f'{where}: choices must be an object of letter: option, e.g. {{"A": "..."}}')
                elif has_ref and refs[0].strip().upper() not in {k.upper() for k in choices}:
                    problems.append(f"{where}: answer {refs[0]!r} is not one of the choice letters")
            if item.get("meta") is not None and not isinstance(item["meta"], dict):
                problems.append(f"{where}: meta must be an object of field: value")
            media = _paths(item.get("image"))
            if media is None:
                problems.append(f"{where}: image must be a path or a list of paths")
                media = []
            video = item.get("video")
            if isinstance(video, str) and video:
                media.append(video)
            elif video not in (None, ""):
                problems.append(f"{where}: video must be a path")
            for rel in media if media_root_ok else []:
                try:
                    if deep:  # stat, not exists(): Python 3.14's says False to a folder this user may not search
                        bench.media_path(rel).stat()
                except (FileNotFoundError, NotADirectoryError):
                    missing.setdefault(rel, []).append(where)
                except ValueError as e:
                    problems.append(f"{where}: {e}")
                except (OSError, RuntimeError) as e:  # a name too long, a folder this user may not search, a link loop
                    why = (e.strerror if isinstance(e, OSError) else None) or str(e)
                    refused.setdefault(why, []).append(f"{where}: cannot read media {rel}")
    for why, items in refused.items():
        more = f" (and {len(items) - 1} more items)" if len(items) > 1 else ""
        problems.append(f"{items[0]}: {why}{more}")
    for rel, wheres in missing.items():
        more = f" (and {len(wheres) - 1} more items)" if len(wheres) > 1 else ""
        problems.append(f"{wheres[0]}: missing media {rel}{more}")
    # The scorer skips a metric it does not know (the items then score 0) and stops at a list or an object among
    # them, which is reported above as an unknown metric.
    metrics_named = isinstance(bench.card.get("metrics"), (list, type(None))) and not any(
        isinstance(m, (list, dict)) for m in bench.metrics
    )
    if text_scored and metrics_named and not any(m in STRING_METRICS for m in bench.metrics):
        problems.append(
            f"no text metric among the card's metrics {bench.metrics}: its {text_scored} short and open items would "
            f"all score 0, right or wrong (add one of {', '.join(STRING_METRICS)})"
        )
    return problems


def write_benchmark(root, card: dict, splits: dict[str, list[dict]]) -> Benchmark:
    """Write the split files and the card, with item counts and checksums filled in."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    card = {"format": FORMAT, **{k: v for k, v in card.items() if k != "format"}}
    card["splits"] = {}
    for split, rows in splits.items():
        path = root / f"{split}.jsonl"
        write_jsonl(path, rows)
        card["splits"][split] = {"file": path.name, "items": len(rows), "sha256": sha256(path)}
    atomic_write_json(root / CARD, card)
    return Benchmark(root=root, card=card)


SCAFFOLD_CARD: dict[str, Any] = {
    "name": "my-camera-set",
    "title": "My camera test set",
    "source": "internal footage, labelled by <team>",
    "licence": "internal",
    "lang": "vi",
    "metrics": ["exact", "f1", "contains"],
    "primary": "exact",
    "official": "No official scorer: exact match and token F1 after Vietnamese normalisation.",
}
SCAFFOLD_ITEMS: list[dict[str, Any]] = [
    {
        "id": "my-camera-set/test/0001",
        "task": "yes_no",
        "question": "Có người đi xe máy trên vỉa hè không?",
        "image": "media/0001.jpg",
        "answers": ["Có"],
        "meta": {"camera": "cam-01", "event": "sidewalk"},
    },
    {
        "id": "my-camera-set/test/0002",
        "task": "choice",
        "question": "Phương tiện nào đi ngược chiều?",
        "choices": {"A": "Xe tải trắng", "B": "Xe máy đỏ", "C": "Xe buýt xanh", "D": "Không có"},
        "image": "media/0002.jpg",
        "answers": ["B"],
        "meta": {"camera": "cam-07", "event": "wrong_way"},
    },
    {
        "id": "my-camera-set/test/0003",
        "task": "short",
        "question": "Có bao nhiêu xe máy dừng trước vạch?",
        "image": "media/0003.jpg",
        "answers": ["3", "ba"],
        "meta": {"camera": "cam-02", "event": "count"},
    },
    {
        "id": "my-camera-set/test/0004",
        "task": "open",
        "question": "Mô tả điều bất thường trong đoạn video.",
        "video": "media/0004.mp4",
        "answers": ["Một xe máy chạy ngược chiều rồi va vào xe tải."],
        "meta": {"camera": "cam-07", "event": "collision"},
    },
]
