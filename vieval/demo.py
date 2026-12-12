"""The whole loop in seconds, with no GPU and no model: three small invented benchmarks, two
"checkpoints" of a simulated model, and every report the tool writes.

    python -m vieval demo --out demo-out

All content is invented for the demo; the images are plain colour squares (the simulated model
never looks at them). Real benchmarks come from ``python -m vieval prepare``; your own from
``python -m vieval new``.

``--out`` is replaced on every demo, so the demo writes it only when it is new, empty, or holds the
marker file an earlier demo left there (.vieval-demo), which lists the files that demo wrote: anything
else in the folder (a run of one's own, a reader's verdicts) makes it refuse. It never deletes what it
did not write, but the litter a file browser leaves (.DS_Store, Thumbs.db, desktop.ini).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from . import sim
from .data import Benchmark, write_benchmark
from .report import load_run, progress_card, render, review_sheet
from .run import Endpoint, run_benchmarks, solid_png
from .score import score_run

SCENE_TEXT = [  # (question, answer): signs, plates and shopfronts, with both spelling conventions
    ("Tên cửa hàng trên biển hiệu là gì?", "Tiệm bánh Hoà Hưng"),
    ("Biển hiệu ghi tên công ty nào?", "Công ty Thuỷ sản Minh Khoa"),
    ("Biển số của xe màu trắng là gì?", "29A-123.45"),
    ("Giá vé gửi xe máy là bao nhiêu?", "5.000 đồng"),
    ("Tên con đường trên biển chỉ dẫn là gì?", "Đường Hòa Bình"),
    ("Biển báo ở cổng ghi gì?", "Cấm đỗ xe"),
    ("Trường học trong ảnh tên là gì?", "Trường Kỹ thuật Tân Phú"),
    ("Biển quảng cáo mời gọi điều gì?", "Sống khoẻ mỗi ngày"),
    ("Tấm biển ghi giờ mở cửa lúc mấy giờ?", "7:30"),
    ("Tên nhà thuốc là gì?", "Nhà thuốc Phúc An"),
    ("Biển số của xe tải là gì?", "51C-678.90"),
    ("Dòng chữ trên xe buýt là gì?", "Tuyến 32"),
    ("Biển chỉ đường hướng về đâu?", "Thủy Nguyên"),
    ("Tên quán ăn là gì?", "Quán Bún Chả Cô Lý"),
    ("Tốc độ tối đa trên biển báo là bao nhiêu?", "60 km/h"),
    ("Biển hiệu bệnh viện ghi gì?", "Bệnh viện Đa khoa Khánh Hòa"),
    ("Khẩu hiệu trên băng rôn là gì?", "An toàn giao thông là hạnh phúc"),
    ("Tên ngân hàng trên biển là gì?", "Ngân hàng Quý Bình"),
    ("Số điện thoại trên biển là gì?", "0901 234 567"),
    ("Biển hiệu cửa hàng điện thoại ghi gì?", "Điện thoại Kỹ Nguyên"),
    ("Có bao nhiêu tầng trong tòa nhà theo biển?", "mười hai"),
    ("Tên công viên là gì?", "Công viên Thống Nhất"),
    ("Biển hướng dẫn ghi lối nào?", "Lối thoát hiểm"),
    ("Tên khách sạn là gì?", "Khách sạn Hoàng Lý"),
]
EXAM = [  # (question, choices, answer)
    (
        "Biển báo hình tròn, viền đỏ, nền trắng thuộc nhóm biển nào?",
        {"A": "Biển nguy hiểm", "B": "Biển cấm", "C": "Biển hiệu lệnh", "D": "Biển chỉ dẫn"},
        "B",
    ),
    (
        "Đèn tín hiệu màu vàng có nghĩa là gì?",
        {
            "A": "Được đi nhanh qua",
            "B": "Dừng lại trước vạch, trừ khi đã quá gần",
            "C": "Rẽ phải",
            "D": "Không có ý nghĩa",
        },
        "B",
    ),
    ("Thủ đô của Việt Nam là thành phố nào?", {"A": "Hà Nội", "B": "Huế", "C": "Đà Nẵng", "D": "Cần Thơ"}, "A"),
    (
        "Xe nào được ưu tiên khi đi qua giao lộ?",
        {"A": "Xe tải", "B": "Xe cứu thương đang làm nhiệm vụ", "C": "Xe máy", "D": "Xe đạp"},
        "B",
    ),
    (
        "Vạch kẻ đường liền màu trắng ở giữa đường có ý nghĩa gì?",
        {"A": "Được lấn làn", "B": "Không được đè vạch", "C": "Nơi đỗ xe", "D": "Làn xe buýt"},
        "B",
    ),
    ("Đơn vị đo tốc độ trên biển báo ở Việt Nam là gì?", {"A": "dặm/giờ", "B": "m/s", "C": "km/h", "D": "nút"}, "C"),
    (
        "Khi gặp biển STOP, người lái xe phải làm gì?",
        {"A": "Giảm tốc", "B": "Dừng hẳn", "C": "Bấm còi", "D": "Bật đèn pha"},
        "B",
    ),
    ("Sông nào chảy qua Hà Nội?", {"A": "Sông Hồng", "B": "Sông Hương", "C": "Sông Hàn", "D": "Sông Tiền"}, "A"),
    (
        "Người đi bộ sang đường ở đâu là đúng?",
        {"A": "Giữa ngã tư", "B": "Vạch kẻ dành cho người đi bộ", "C": "Sau xe buýt", "D": "Trên dải phân cách"},
        "B",
    ),
    (
        "Biển báo hình tam giác, viền đỏ là biển gì?",
        {"A": "Biển nguy hiểm", "B": "Biển cấm", "C": "Biển phụ", "D": "Biển chỉ dẫn"},
        "A",
    ),
    (
        "Khi trời mưa, khoảng cách an toàn giữa hai xe nên thế nào?",
        {"A": "Giảm đi", "B": "Giữ nguyên", "C": "Tăng lên", "D": "Không cần"},
        "C",
    ),
    ("Đường cao tốc cấm loại xe nào?", {"A": "Xe con", "B": "Xe tải", "C": "Xe máy", "D": "Xe khách"}, "C"),
]
CAMERA = [  # (task, question, answer)
    ("yes_no", "Có xe máy đi trên vỉa hè không?", "Có"),
    ("yes_no", "Có người đi bộ băng qua đường không?", "Không"),
    ("yes_no", "Có xe nào đi ngược chiều không?", "Có"),
    ("yes_no", "Đèn tín hiệu đang màu đỏ phải không?", "Không"),
    ("yes_no", "Có vụ va chạm trong ảnh không?", "Có"),
    ("yes_no", "Có xe dừng trên vạch dành cho người đi bộ không?", "Không"),
    ("short", "Có bao nhiêu người đi bộ trên vỉa hè?", "ba"),
    ("short", "Xe đi ngược chiều có màu gì?", "màu đỏ"),
    ("short", "Phương tiện nào lấn làn?", "xe tải trắng"),
    ("open", "Mô tả điều bất thường trong ảnh.", "Một xe máy màu đỏ đi ngược chiều trên làn bên phải."),
    ("open", "Điều gì xảy ra ở giao lộ?", "Hai xe máy va chạm nhẹ khi rẽ trái, không ai bị thương."),
    ("open", "Mô tả tình trạng giao thông.", "Đường đông, xe máy chiếm gần hết vỉa hè phía trước cửa hàng."),
]


def _image(root: Path, i: int) -> str:
    rel = f"media/{i:04d}.png"
    (root / "media").mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(solid_png(((37 * i) % 256, (91 * i) % 256, (53 * i) % 256), 32))
    return rel


def build_demo_benches(base) -> list[Benchmark]:
    base = Path(base)
    benches = []
    root = base / "demo-scene-text"
    items: list[dict[str, Any]] = [
        {
            "id": f"demo-scene-text/test/{i:04d}",
            "task": "short",
            "question": q,
            "image": _image(root, i),
            "answers": [a],
        }
        for i, (q, a) in enumerate(SCENE_TEXT)
    ]
    benches.append(
        write_benchmark(
            root,
            {
                "name": "demo-scene-text",
                "title": "Demo: scene text (invented)",
                "lang": "vi",
                "source": "invented for the demo",
                "licence": "CC0",
                "metrics": ["exact", "f1", "anls", "contains"],
                "primary": "exact",
                "official": "Exact match after lowercasing and punctuation removal (like ViTextVQA).",
            },
            {"test": items},
        )
    )
    root = base / "demo-exam"
    items = [
        {
            "id": f"demo-exam/test/{i:04d}",
            "task": "choice",
            "question": q,
            "choices": c,
            "image": _image(root, i),
            "answers": [a],
        }
        for i, (q, c, a) in enumerate(EXAM)
    ]
    benches.append(
        write_benchmark(
            root,
            {
                "name": "demo-exam",
                "title": "Demo: exam questions (invented)",
                "lang": "vi",
                "source": "invented for the demo",
                "licence": "CC0",
                "metrics": ["accuracy"],
                "primary": "accuracy",
                "official": "Accuracy on the option letter.",
            },
            {"test": items},
        )
    )
    root = base / "demo-camera"
    items = [
        {"id": f"demo-camera/test/{i:04d}", "task": t, "question": q, "image": _image(root, i), "answers": [a]}
        for i, (t, q, a) in enumerate(CAMERA)
    ]
    benches.append(
        write_benchmark(
            root,
            {
                "name": "demo-camera",
                "title": "Demo: camera questions (invented)",
                "lang": "vi",
                "source": "invented for the demo",
                "licence": "CC0",
                "metrics": ["exact", "f1", "contains"],
                "primary": "exact",
                "official": "None: a team's own test set.",
            },
            {"test": items},
        )
    )
    return benches


ROUND_0 = sim.Profile(
    verbose=0.15,
    tone=0.10,
    nfd=0.05,
    iy=0.05,
    diacritics=0.08,
    english=0.06,
    han=0.04,
    wrong=0.20,
    choice_right=0.55,
    yes_no_right=0.70,
)
ROUND_1 = sim.Profile(
    verbose=0.05,
    tone=0.10,
    nfd=0.02,
    iy=0.05,
    diacritics=0.03,
    english=0.01,
    han=0.0,
    wrong=0.10,
    choice_right=0.75,
    yes_no_right=0.85,
)


MARKER = ".vieval-demo"
# The files a demo writes, by name: all that a marker listing no files (a demo stopped half-way, or one from an older
# vieval) leaves to the demo. A finished demo's marker lists its files exactly. In a run's folder a dot-file is the
# lock or a temporary file a run stopped half-way leaves; a reader's review.json or a web job's job.json beside the
# run is never the demo's.
OWN = re.compile(
    r"bench/demo-(scene-text|exam|camera)/(benchmark\.json|test\.jsonl|media/[0-9]{4}\.png)"
    r"|runs/round-[01]/(run\.json|predictions\.jsonl|scores\.jsonl|metrics\.json|\.[^/]+)"
    r"|report\.md|report\.html|review\.csv|card\.md"
)
# What a file browser leaves in each folder it shows: Finder's .DS_Store (and, on a disk that is not a Mac's, a "._"
# companion file), Windows Explorer's thumbnail caches and desktop.ini. Never a reason to refuse: the demo replaces it.
LITTER = (".ds_store", "thumbs.db", "ehthumbs.db", "desktop.ini")


def _litter(name: str) -> bool:
    return name.lower() in LITTER or name.startswith("._")


def _refuse(message: str) -> int:
    print(f"vieval demo: {message}", file=sys.stderr)
    return 2


def _mark(out: Path, files: list[str] | None) -> None:
    """The marker: this folder is the demo's, and (once the demo finished) the files it wrote."""
    note = "Written by `vieval demo`, which replaces the files listed here on every run, and nothing else."
    text = json.dumps({"note": note, "files": files}, ensure_ascii=False, indent=1)
    (out / MARKER).write_text(text + "\n", encoding="utf-8")


def _not_the_demos(out: Path) -> list[str]:
    """The files in an earlier demo's folder that the demo did not write: a run of one's own (docs/operations.md
    writes one there), a reader's verdicts from the web page. The demo must never delete them."""
    try:
        listed = json.loads((out / MARKER).read_text(encoding="utf-8")).get("files")
    except (OSError, ValueError, AttributeError, RecursionError):  # an older vieval's marker is a line of text
        listed = None
    own = {f for f in listed if isinstance(f, str)} if isinstance(listed, list) else None
    found = []

    def unreadable(e: OSError) -> None:  # a folder it cannot look into may hold anything: never the demo's
        found.append(os.path.relpath(e.filename or out, out).replace(os.sep, "/") + "/")

    for top, dirs, files in os.walk(out, onerror=unreadable):  # a symbolic link is judged as an entry, never followed
        here = Path(top)
        for name in files + [d for d in dirs if (here / d).is_symlink()]:
            rel = (here / name).relative_to(out).as_posix()
            if rel == MARKER or _litter(name):
                continue
            if not (rel in own if own is not None else OWN.fullmatch(rel)):
                found.append(rel)
    return sorted(found)


def main(out="demo-out", progress=print) -> int:
    out = Path(out)
    if out.is_symlink():
        return _refuse(f"{out} is a symbolic link: give --out the folder itself")
    if out.exists():
        if not out.is_dir():
            return _refuse(f"{out} is a file, not a folder: choose another --out")
        if any(not _litter(entry.name) for entry in out.iterdir()):
            if not (out / MARKER).is_file():
                return _refuse(
                    f"{out} is not empty and was not written by `vieval demo`: choose another --out "
                    f"(the demo replaces its folder, so it never writes into one it did not make)"
                )
            foreign = _not_the_demos(out)
            if foreign:
                more = f" and {len(foreign) - 3} more" if len(foreign) > 3 else ""
                return _refuse(
                    f"{out} holds files `vieval demo` did not write ({', '.join(foreign[:3])}{more}): move them, or "
                    f"choose another --out (the demo replaces what it wrote, and never deletes anything else)"
                )
            for entry in out.iterdir():  # the folder's content, not the folder: `--out .` works too
                if entry.name == MARKER and not entry.is_symlink():  # kept, and rewritten below: a file that will
                    continue  # not go leaves the folder the demo's (a link is replaced, never written through)
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
    out.mkdir(parents=True, exist_ok=True)
    _mark(out, None)
    benches = build_demo_benches(out / "bench")
    runs = []
    for name, profile in (("round-0", ROUND_0), ("round-1", ROUND_1)):
        model = sim.SimModel(benches, profile=profile, seed=7)
        srv = sim.start(model)
        try:
            run_benchmarks(
                benches,
                Endpoint(url=sim.url(srv), model=f"simulated-{name}"),
                out / "runs" / name,
                lang="vi",
                workers=4,
                progress=lambda *_: None,
            )
        finally:
            srv.shutdown()
            srv.server_close()
        if model.misses:
            progress(f"the simulated model did not recognise {model.misses} requests")
            return 1
        score_run(out / "runs" / name)
        runs.append(load_run(out / "runs" / name))
    title = "Demo: two checkpoints of a simulated model"
    (out / "report.md").write_text(render(runs, "md", title), encoding="utf-8")
    (out / "report.html").write_text(render(runs, "html", title), encoding="utf-8")
    review_sheet(runs[-1], out / "review.csv", n=10)
    card = progress_card(runs)
    (out / "card.md").write_text(card, encoding="utf-8")
    wrote = [p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and not _litter(p.name)]
    _mark(out, sorted(f for f in wrote if f != MARKER))
    progress(card)
    progress(f"Wrote {out}/report.md, report.html, review.csv and card.md")
    return 0
