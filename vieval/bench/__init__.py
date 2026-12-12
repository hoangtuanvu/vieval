"""Public Vietnamese benchmarks: download on a connected machine, convert to the benchmark format.

    pip install "./vieval-<version>-py3-none-any.whl[prepare]"   # the wheel, with datasets, pillow, huggingface_hub
    python -m vieval prepare <name> --out bench   # at the dataset commit the CATALOGUE pins
    python -m vieval pack --bench bench/<name> --out vieval-bundle.tar.gz

Each entry in CATALOGUE maps one Hugging Face dataset's fields onto the item format; most need no
code. Images are written as the dataset's original bytes, never re-encoded. Every card records
the source, the licence, the split and the official metric, so a number can be traced.

Third-party imports happen inside functions only: the evaluation side stays standard library.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ..data import Benchmark, write_benchmark

_MAGIC = {b"\xff\xd8\xff": ".jpg", b"\x89PNG": ".png", b"GIF8": ".gif", b"RIFF": ".webp", b"BM": ".bmp"}


def _ext(data: bytes) -> str:
    for magic, ext in _MAGIC.items():
        if data.startswith(magic):
            return ext
    return ".jpg"


class UnsafeRow(ValueError):
    """A dataset row that names a local file outside the Hugging Face caches: refused, never read."""


def hf_caches() -> list[Path]:
    """The folders a Hugging Face download writes to: the datasets cache and the hub cache (HF_HOME,
    HF_DATASETS_CACHE, HF_HUB_CACHE decide where), symlinks resolved. A setting that is empty, the root, the
    home folder or above it is no cache: every file would be inside it."""
    found = []
    try:
        from datasets import config as datasets_config

        found.append(datasets_config.HF_DATASETS_CACHE)
    except (ImportError, AttributeError):
        pass
    try:
        from huggingface_hub import constants as hub_constants

        found.append(hub_constants.HF_HUB_CACHE)
    except (ImportError, AttributeError):
        pass
    home = Path.home().resolve()
    roots = []
    for value in found:
        if not value or not str(value).strip():
            continue  # Path("") is the current folder
        root = Path(str(value)).expanduser().resolve()
        if root == home or root in home.parents or root == Path(root.anchor):
            continue
        roots.append(root)
    return roots


def _cached_file(path, caches) -> Path:
    """``path`` resolved, if it is a file inside one of ``caches`` (a callable: they are looked up only when
    a row needs them); else UnsafeRow. A dataset's row is data from elsewhere: a path in it may name any file
    on this machine (a key, a password file), and its bytes would land in the benchmark's media. A relative
    path (resolved against whatever folder prepare runs in) is never read."""
    shown = repr(str(path))[:200]  # the row's own text: control characters escaped
    try:
        given = Path(path)
        resolved = given.expanduser().resolve() if given.is_absolute() else None
        inside = resolved is not None and resolved.is_file()
    except (OSError, ValueError):  # a NUL in the path, a name too long
        resolved, inside = None, False
    roots = caches()
    if not inside or not any(root in resolved.parents for root in roots):  # type: ignore[union-attr]
        where = ", ".join(str(r) for r in roots) or "none found"
        raise UnsafeRow(
            f"a row of the dataset names the local file {shown} for its image: outside the Hugging Face caches the "
            f"download used ({where}), or not a file there. Refused, nothing read: prepare from the Hub's own files"
        )
    return resolved  # type: ignore[return-value]


def _image_bytes(value, caches=hf_caches) -> bytes | None:
    """The original bytes of a datasets Image value read with decode=False, or of a PIL image. A value with
    a path and no bytes is read only from inside the Hugging Face caches (``_cached_file``)."""
    if value is None:
        return None
    if isinstance(value, dict):
        if value.get("bytes"):
            return value["bytes"]
        if value.get("path"):
            return _cached_file(value["path"], caches).read_bytes()
        return None
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    import io  # a decoded PIL image: write it losslessly

    buf = io.BytesIO()
    value.save(buf, format="PNG")
    return buf.getvalue()


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None and str(v).strip()]
    return [str(value)] if str(value).strip() else []


def _get(row: dict, path):
    """A field by dotted path ("answers.text"), a callable's result, or None."""
    if callable(path):
        return path(row)
    if not path:
        return None
    value: Any = row
    for key in path.split("."):
        if isinstance(value, dict):
            value = value.get(key)
        else:
            return None
    return value


def _safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)[:120]


def _file_name(stem: str, ext: str, ident: str, taken: set[str]) -> str:
    """``stem + ext`` (a key made safe), unless another image took that name: two keys can read alike once made
    safe ("cam/1" and "cam_1", "x y.jpg" and "x_y.jpg") or cut at 120 characters, and one name for two pictures
    gives an item another's. The second then gets a hash of its own key before the extension."""
    name = stem + ext
    if name in taken:
        name = f"{stem[:100]}-{hashlib.sha1(ident.encode(), usedforsecurity=False).hexdigest()[:12]}{ext}"
    taken.add(name)
    return name


CARD_KEYS = (
    "name",
    "title",
    "source",
    "licence",
    "citation",
    "lang",
    "metrics",
    "primary",
    "primary_by_task",
    "official",
    "official_level",
    "official_metric",
    "fair_level",
    "prompts",
    "max_tokens",
    "notes",
)


def _items_from_row(spec: dict, row: dict, split: str, raw_id, image_rel: str | None) -> list[dict]:
    """One dataset row -> one item, or several when the spec has ``expand`` (a row holding many QA)."""
    task = spec.get("task", "short")
    if spec.get("expand"):
        pairs = spec["expand"](row)
    else:
        pairs = [{"question": _get(row, spec["question"]), "answers": _get(row, spec["answers"])}]
    out = []
    for n, qa in enumerate(pairs):
        suffix = f"-{n}" if spec.get("expand") else ""
        item = {
            "id": f"{spec['name']}/{split}/{raw_id}{suffix}",
            "task": task,
            "question": str(qa.get("question") or "").strip(),
            "lang": spec.get("lang", "vi"),
            "image": image_rel,
            "answers": _as_list(qa.get("answers")),
            "meta": {},
        }
        if task == "choice":
            item["choices"] = spec["choices"](row)
            item["answers"] = [spec["answer_letter"](row)]
        for k in spec.get("meta", []):
            value = _get(row, k)
            item["meta"][k] = value if isinstance(value, (str, int, float, bool)) or value is None else str(value)
        if item["question"] and item["answers"]:
            out.append(item)
    return out


def _card(spec: dict, prepared_from: dict) -> dict:
    card = {k: spec[k] for k in CARD_KEYS if k in spec}
    card["prepared_from"] = prepared_from
    return card


def _revision(spec: dict) -> dict:
    """The dataset revision a spec pins (``"revision"``: a commit hash), as keyword arguments for the
    Hugging Face calls and the card's ``prepared_from``. Every CATALOGUE entry pins one; a spec of your own
    may leave it out, and then gets whatever the repository holds that day."""
    return {"revision": spec["revision"]} if spec.get("revision") else {}


def prepare_hf(root, spec: dict, split: str | None = None, limit: int | None = None, media: bool = True) -> Benchmark:
    """Convert one split of a Hugging Face (parquet) dataset with a field map (see CATALOGUE).

    ``limit`` keeps the first N rows of the split (after the filter). ``media=False`` writes the
    text only: enough for ``census`` and ``power``, not for a run.
    """
    from datasets import Image, load_dataset  # connected side only

    split = split or spec["split"]
    ds = load_dataset(spec["hf_id"], spec.get("config"), split=split, **spec.get("load_kwargs", {}), **_revision(spec))
    if spec.get("filter"):
        key, wanted = spec["filter"]
        wanted = wanted if isinstance(wanted, (list, tuple)) else [wanted]
        ds = ds.filter(lambda r: str(_get(r, key)) in wanted)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    image_col = spec.get("image") if isinstance(spec.get("image"), str) else None
    if image_col and image_col in ds.features:
        ds = ds.cast_column(image_col, Image(decode=False)) if media else ds.remove_columns([image_col])
    root = Path(root)
    (root / "media").mkdir(parents=True, exist_ok=True)
    seen: dict[str, str] = {}  # an image's key -> the file written for it: rows that share a picture share it
    taken: set[str] = set()  # the file names written
    items = []
    found: list[list[Path]] = []

    def caches() -> list[Path]:  # looked up once, and only when a row has a path and no bytes
        if not found:
            found.append(hf_caches())
        return found[0]

    for i, row in enumerate(ds):
        raw_id = _get(row, spec["id"]) if spec.get("id") else i
        image_rel = None
        data = _image_bytes(_get(row, spec.get("image")), caches) if media else None
        if data is not None:
            key = _get(row, spec["image_key"]) if spec.get("image_key") else None
            ident = str(key) if key is not None else f"{i:06d}"
            image_rel = seen.get(ident)
            if image_rel is None:
                image_rel = f"media/{_file_name(_safe_name(ident), _ext(data), ident, taken)}"
                (root / image_rel).write_bytes(data)
                seen[ident] = image_rel
        items += _items_from_row(spec, row, split, raw_id, image_rel)
    return write_benchmark(
        root,
        _card(
            spec,
            {
                "hf_id": spec["hf_id"],
                "config": spec.get("config"),
                "split": split,
                "limit": limit,
                "media": media,
                **_revision(spec),
            },
        ),
        {split: items},
    )


def prepare_coco_json(
    root, spec: dict, split: str | None = None, limit: int | None = None, media: bool = True
) -> Benchmark:
    """Convert a repo that ships {"images": ..., "annotations": ...} JSON plus a zip of images.

    ``images`` is a list of {id, filename} or a dict {id: filename}; ``annotations`` a list of
    {id, image_id, question, answers|answer} or a dict {id: {...}}. Only the images the kept
    items use are extracted from the zip, byte for byte.
    """
    import zipfile  # standard library, but only the connected side unzips

    from huggingface_hub import hf_hub_download

    split = split or spec["split"]
    doc = json.loads(
        Path(hf_hub_download(spec["hf_id"], spec["files"][split], repo_type="dataset", **_revision(spec))).read_text(
            encoding="utf-8"
        )
    )
    images = doc["images"]
    image_name = (
        {str(i["id"]): i["filename"] for i in images}
        if isinstance(images, list)
        else {str(k): v for k, v in images.items()}
    )
    anns = doc["annotations"]
    anns = [dict(v, id=k) for k, v in anns.items()] if isinstance(anns, dict) else anns
    if limit:
        anns = anns[:limit]
    root = Path(root)
    (root / "media").mkdir(parents=True, exist_ok=True)
    wanted = {image_name[str(a["image_id"])] for a in anns}
    rel_of: dict[str, str] = {}
    taken: set[str] = set()  # the file names written
    if media:
        with zipfile.ZipFile(
            hf_hub_download(spec["hf_id"], spec["images_zip"][split], repo_type="dataset", **_revision(spec))
        ) as z:
            by_base = {Path(n).name: n for n in z.namelist() if not n.endswith("/")}
            for fname in sorted(wanted):
                member = by_base.get(fname)
                if member is None:
                    continue
                rel = f"media/{_file_name(*os.path.splitext(_safe_name(fname)), fname, taken)}"
                (root / rel).write_bytes(z.read(member))
                rel_of[fname] = rel
    items = []
    for a in anns:
        row = {"question": a.get("question"), "answers": a.get("answers", a.get("answer")), "image_id": a["image_id"]}
        fname = image_name[str(a["image_id"])]
        items += _items_from_row(
            dict(spec, question="question", answers="answers"),
            row,
            split,
            a["id"],
            rel_of.get(fname) if media else None,
        )
    if media:
        items = [it for it in items if it["image"]]
    return write_benchmark(
        root,
        _card(
            spec,
            {
                "hf_id": spec["hf_id"],
                "file": spec["files"][split],
                "split": split,
                "limit": limit,
                "media": media,
                **_revision(spec),
            },
        ),
        {split: items},
    )


def _mtvqa_pairs(row: dict) -> list[dict]:
    # qa_pairs is a Python literal (single quotes), not JSON.
    return [{"question": qa.get("question"), "answers": qa.get("answer")} for qa in ast.literal_eval(row["qa_pairs"])]


def _vmmu_letters(row: dict) -> dict:
    gt = str(row["ground_truth"]).strip()
    letters = "1234" if gt.isdigit() else "ABCDEF"
    return {c: "" for c in letters}


# Each entry: where the data is, at which commit of the Hugging Face repository (``revision``: every public
# benchmark is pinned, and its card's ``prepared_from`` records the commit), how its fields map, and how it is
# scored. Sources: each dataset's card and paper (see the README's benchmark table). The pins are the commits
# the folders behind the 2026-12-09 reference runs were prepared from: each was its repository's head then,
# and still was on 2026-12-10 (huggingface_hub's list_repo_commits).
CATALOGUE: dict[str, dict] = {
    "mtvqa-vi": {
        "loader": "hf",
        "name": "mtvqa-vi",
        "title": "MTVQA, Vietnamese test subset",
        "hf_id": "ByteDance/MTVQA",
        "revision": "7cdca63ec6cd71cdd0b52f79fc3176bb9ce36a9c",  # the Hub's head since 2024-05-30
        "split": "test",
        "filter": ("lang", "VI"),
        "id": "id",
        "image": "image",
        "image_key": "id",
        "load_kwargs": {"data_files": {"test": "data/test-*.parquet"}},  # not the 3 GB train split
        "expand": _mtvqa_pairs,
        "task": "short",
        "lang": "vi",
        "metrics": ["substring", "exact", "f1", "anls"],
        "primary": "substring",
        "official_metric": "mtvqa_acc",
        "max_tokens": {"short": 128},
        "source": "https://huggingface.co/datasets/ByteDance/MTVQA",
        "licence": "CC-BY-NC-4.0",
        "official": "scripts/acc.py: 1 when the lowercased, stripped reference is a substring of the answer, "
        "lowercased with '.' removed. The reference keeps its dots, so '50.000' can never match.",
        "kind": "scene text, multilingual (vi subset)",
    },
    "viinfographicvqa": {
        "loader": "hf",
        "name": "viinfographicvqa",
        "title": "ViInfographicVQA (single image, test)",
        "hf_id": "VLAI-AIVN/ViInfographicVQA",
        "revision": "587be24db1adaeef8e090f0699522cd99af147f8",  # the head since 2025-10-17
        "split": "single_test",
        "id": "question_id",
        "image": "image",
        "load_kwargs": {"data_files": {"single_test": "data/single_test-*.parquet"}},  # not the 13 GB train
        "image_key": lambda r: (r.get("images_paths") or [r.get("question_id")])[0],
        "question": "question",
        "answers": "answer",
        "task": "short",
        "lang": "vi",
        "meta": ["image_type", "answer_source"],
        "metrics": ["anls", "exact", "f1", "substring"],
        "primary": "anls",
        "official_metric": "viinfographic_anls",
        "max_tokens": {"short": 96},
        "source": "https://huggingface.co/datasets/VLAI-AIVN/ViInfographicVQA (AAAI 2026)",
        "licence": "not stated on the dataset card",
        "official": "The paper defines ANLS (tau 0.5); the official code (src/common/metrics.py) scores "
        "Levenshtein.ratio, an indel ratio, after lowercasing and dropping quotes and a final '.' "
        "from the answer. Official = that code; fair = standard ANLS after Vietnamese normalisation.",
        "kind": "infographics and documents",
    },
    "vmmu": {
        "loader": "hf",
        "name": "vmmu",
        "title": "VMMU (ViExam), single-question exam images",
        "hf_id": "anvo25/vmmu",
        "revision": "9e2fce91c08df89871ec0ca66463d613a4bf122e",  # the head since 2026-09-28
        "split": "full_vqa",
        "id": "ID",
        "image": "image",
        "image_key": "ID",
        "load_kwargs": {"data_files": {"full_vqa": "data/full_vqa-*.parquet"}},
        "filter": ("multiple_question", "False"),
        "question": "vn_prompt",
        "answers": "ground_truth",
        "task": "choice",
        "choices": _vmmu_letters,
        "answer_letter": lambda r: str(r["ground_truth"]).strip(),
        "lang": "vi",
        "meta": ["subject"],
        "metrics": ["accuracy"],
        "primary": "accuracy",
        "official_metric": "braces_letter",
        "prompts": {"vi": {"choice": "{question}"}},
        "max_tokens": {"choice": 1024},
        "source": "https://huggingface.co/datasets/anvo25/vmmu",
        "licence": "MIT",
        "official": "Accuracy; the letter is read from {A}-style braces, as the prompt asks. Under a choice "
        "constraint (vieval's default, --so-style structured) the answer is the bare letter, which both readings "
        "take as it is; with --so-style none the model answers in its own words, read the official way.",
        "kind": "exam questions rendered as images",
    },
    "openvivqa-dev": {
        "loader": "coco_json",
        "name": "openvivqa-dev",
        "title": "OpenViVQA (dev; test answers withheld)",
        "hf_id": "uitnlp/OpenViVQA-dataset",
        "revision": "cc85c24c863afb05b5a52f68950f9ba6b69975cf",  # the head since 2023-12-13
        "split": "dev",
        "files": {"dev": "vlsp2023_dev_data.json"},
        "images_zip": {"dev": "dev-images.zip"},
        "task": "open",
        "lang": "vi",
        "metrics": ["f1", "bleu", "exact", "contains"],
        "primary": "f1",
        "max_tokens": {"open": 96},
        "source": "https://huggingface.co/datasets/uitnlp/OpenViVQA-dataset",
        "licence": "MIT",
        "official": "VLSP 2023 ViVRC: token F1 and average BLEU; the paper also reports METEOR, ROUGE-L, CIDEr.",
        "kind": "open-ended photos taken in Vietnam",
    },
    "vitextvqa": {
        "loader": "coco_json",
        "name": "vitextvqa",
        "title": "ViTextVQA (test)",
        "hf_id": "nhonhoccode/ViTextVQA",
        "revision": "9393a03aefa2359e494409ceae7793208a4ac6f1",  # the head since 2026-02-01
        "split": "test",
        "files": {"test": "test.json"},
        "images_zip": {"test": "images.zip"},
        "task": "short",
        "lang": "vi",
        "metrics": ["exact", "f1", "anls", "contains"],
        "primary": "exact",
        "source": "https://huggingface.co/datasets/minhquan6203/ViTextVQA (gated; this mirror has no licence file)",
        "licence": "CC-BY-NC-3.0 (original)",
        "official": "Exact match and token F1 (arXiv 2404.10652).",
        "notes": "images.zip is 5.6 GB; --text-only is enough for census.",
        "kind": "scene text",
    },
    "viocrvqa": {
        "loader": "coco_json",
        "name": "viocrvqa",
        "title": "ViOCRVQA (test)",
        "hf_id": "xuandin/ViOCRVQA",
        "revision": "aa0677b3c7df1404ff240a69c86dcd64bc3aaa3b",  # the head since 2026-05-16
        "split": "test",
        "files": {"test": "test.json"},
        "images_zip": {"test": "images.zip"},
        "task": "short",
        "lang": "vi",
        "metrics": ["exact", "f1", "anls"],
        "primary": "exact",
        "source": "https://huggingface.co/datasets/xuandin/ViOCRVQA (MIT tag set by the uploader)",
        "licence": "MIT (uploader's tag)",
        "official": "Exact match and token F1 on space-split tokens (arXiv 2404.18397).",
        "notes": "images.zip is 6.5 GB; --text-only is enough for census.",
        "kind": "book covers",
    },
}

_LOADERS = {"hf": prepare_hf, "coco_json": prepare_coco_json}


def _preparer(name: str):
    def run(root, split=None, limit=None, media=True):
        spec = CATALOGUE[name]
        return _LOADERS[spec.get("loader", "hf")](root, spec, split, limit, media)

    return run


PREPARERS = {name: _preparer(name) for name in CATALOGUE}
