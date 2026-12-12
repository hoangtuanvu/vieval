#!/usr/bin/env python3
"""Build vieval's teasers, two images and two short animations, from vieval's own output.

    uv run --no-project --with resvg-py --with pillow --with imageio-ffmpeg --with playwright \\
        python docs/teaser/build_teasers.py
    python docs/teaser/build_teasers.py --svg-only     # the drawn pictures as SVG only: no rasteriser, no browser

Writes docs/assets/teaser/ (committed; the READMEs show it): teaser-1.png and teaser-2.png (1600x900),
anim-1.gif and anim-2.gif (960x540) and provenance.json. And docs/teaser/out/ (not committed): anim-1.mp4 and
anim-2.mp4 (1920x1080, H.264) for slides and posts, key frames and the pages taken, as PNG.

How, all on this machine:

1. `vieval demo` runs in a temporary folder, as the command does (three invented benchmarks, the two
   "checkpoints" of the simulated model), with two changes: each item's picture is drawn here where the demo
   writes a plain square, and the runs' clock reads fixed times, so the same code gives the same pages.
2. The showcase is the round-0 run's own answer to demo-scene-text/test/0007, scored by vieval's score_item;
   and the same answer without its diacritics (vieval.sim.strip_diacritics), scored the same way.
3. `vieval serve` serves the folder on a free port of 127.0.0.1, and a headless Chrome (Playwright: the
   installed Chrome, else Playwright's Chromium) takes the pages.
4. Stills and frames are drawn as SVG and rendered by resvg with the vendored Be Vietnam Pro (SIL OFL 1.1,
   fonts/OFL.txt). Each GIF has one palette; the MP4s are H.264.

Every number and verdict a drawn asset shows is read from vieval at build time and listed in provenance.json, and a
number no fact accounts for stops the build. No asset names a model or a company, or holds a link.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import datetime as dt
import difflib
import functools
import html
import io
import json
import math
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from vieval import __version__, demo, sim  # noqa: E402
from vieval import run as vrun  # noqa: E402
from vieval.data import load_benchmark  # noqa: E402
from vieval.score import score_item  # noqa: E402

HERE = Path(__file__).resolve().parent
FONT_DIR = HERE / "fonts"
OUT = ROOT / "docs" / "assets" / "teaser"
OUT_LOCAL = HERE / "out"

FAMILY = "Be Vietnam Pro"
FONT_FILES = {400: "BeVietnamPro-Regular.ttf", 600: "BeVietnamPro-SemiBold.ttf", 800: "BeVietnamPro-ExtraBold.ttf"}

AW, AH = 1920, 1080  # the canvas of every asset: the MP4's size; stills are rendered 1600 wide, GIFs 960
STILL_W, GIF_W, GIF_H = 1600, 960, 540
GIF_FPS, MP4_FPS = 15, 30
GIF_MAX, STILL_MAX = 3_000_000, 1_500_000  # bytes: committed binaries stay small
PW, PH = 960, 720  # the drawn pictures the demo's items carry (4:3)

# The web app's own colours (vieval/static/app.css): ink, greys, its accent for "fair", and a red for "wrong".
INK, MUTED, FAINT = "#15181c", "#5a6571", "#87919c"
BG, SURFACE, BORDER = "#f4f5f7", "#ffffff", "#e0e3e7"
GREEN, GREEN_INK, GREEN_SOFT = "#76b900", "#3d6300", "#eaf4d9"
RED, RED_INK, RED_SOFT = "#d92d20", "#b42318", "#fdecea"
MARK = "#ffe08a"  # behind the letters two spellings do not share
SHADE = "#0b1400"  # the logo's V

SHOWCASE = "demo-scene-text/test/0007"
RUN_A, RUN_B = "round-0", "round-1"
CLOCK_START = dt.datetime(2026, 12, 12, 2, 0, tzinfo=dt.timezone.utc)  # 09:00 in Hanoi; a minute a reading
TZ = "Asia/Ho_Chi_Minh"

DENY = re.compile(
    r"nvidia|qwen|cosmos|nemotron|llama|gemma|mistral|gpt|claude|deepseek|gitlab|https?://|www\.",
    re.I,
)


class BuildError(Exception):
    """A teaser that would show something vieval did not compute, or that the build cannot make."""


# ---------------------------------------------------------------------------------------------------------------
# Type: advance widths from the vendored font, to fit every line and refuse a glyph the font lacks


class Font:
    """Advance widths from a TrueType font's cmap (format 4) and hmtx tables: enough to measure a line."""

    def __init__(self, path: Path) -> None:
        b = path.read_bytes()
        n_tables = struct.unpack_from(">H", b, 4)[0]
        off = {
            b[12 + 16 * i : 16 + 16 * i].decode("latin-1"): struct.unpack_from(">I", b, 20 + 16 * i)[0]
            for i in range(n_tables)
        }
        self.name = path.name
        self.upem = struct.unpack_from(">H", b, off["head"] + 18)[0]
        n_h = struct.unpack_from(">H", b, off["hhea"] + 34)[0]
        self.adv = struct.unpack_from(f">{2 * n_h}H", b, off["hmtx"])[0::2]
        self.cmap = self._cmap(b, off["cmap"])

    @staticmethod
    def _cmap(b: bytes, cm: int) -> dict[int, int]:
        for i in range(struct.unpack_from(">H", b, cm + 2)[0]):
            pid, eid, rel = struct.unpack_from(">HHI", b, cm + 4 + 8 * i)
            sub = cm + rel
            if struct.unpack_from(">H", b, sub)[0] != 4 or (pid, eid) not in ((3, 1), (0, 3), (0, 4)):
                continue
            seg = struct.unpack_from(">H", b, sub + 6)[0] // 2
            ends = struct.unpack_from(f">{seg}H", b, sub + 14)
            starts = struct.unpack_from(f">{seg}H", b, sub + 16 + 2 * seg)
            deltas = struct.unpack_from(f">{seg}h", b, sub + 16 + 4 * seg)
            ro_at = sub + 16 + 6 * seg
            ros = struct.unpack_from(f">{seg}H", b, ro_at)
            out: dict[int, int] = {}
            for k in range(seg):
                for cp in range(starts[k], min(ends[k], 0xFFFE) + 1):
                    if ros[k] == 0:
                        out[cp] = (cp + deltas[k]) & 0xFFFF
                    else:
                        g = struct.unpack_from(">H", b, ro_at + 2 * k + ros[k] + 2 * (cp - starts[k]))[0]
                        out[cp] = (g + deltas[k]) & 0xFFFF if g else 0
            return out
        raise BuildError("the font has no Unicode cmap (format 4)")

    def width(self, s: str, size: float) -> float:
        units = 0
        for ch in unicodedata.normalize("NFC", s):
            gid = self.cmap.get(ord(ch), 0)
            if gid == 0:
                raise BuildError(f"{self.name} has no glyph for {ch!r} (in {s!r})")
            units += self.adv[min(gid, len(self.adv) - 1)]
        return units / self.upem * size


@functools.cache
def _fonts() -> dict[int, Font]:
    return {w: Font(FONT_DIR / name) for w, name in FONT_FILES.items()}


def text_width(s: str, size: float, weight: int = 400) -> float:
    return _fonts()[weight].width(s, size)


# ---------------------------------------------------------------------------------------------------------------
# SVG: a canvas that records its texts and the facts behind the numbers among them


def fmt(v: float) -> str:
    s = f"{v:.1f}"
    s = s[:-2] if s.endswith(".0") else s
    return "0" if s == "-0" else s


@dataclass(frozen=True)
class Fact:
    """A value an asset shows: the text drawn, what it is, how vieval gave it, and the value read."""

    shown: str
    what: str
    source: str
    value: Any = None


class Sheet:
    """One SVG canvas: its elements, the texts drawn on it and the facts behind its numbers."""

    def __init__(self, w: int = AW, h: int = AH, *, bg: str | None = BG, min_px: float | None = None) -> None:
        self.w, self.h, self.bg = w, h, bg
        self.parts: list[str] = []
        self.texts: list[str] = []
        self.facts: list[Fact] = []
        self.min_px = 28.0 if min_px is None else min_px  # 14 px when an asset is shown 960 wide

    def add(self, *parts: str | None) -> None:
        self.parts.extend(p for p in parts if p)

    def use(self, *facts: Fact) -> None:
        for f in facts:
            if f not in self.facts:
                self.facts.append(f)

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        size: float,
        weight: int = 400,
        fill: str = INK,
        anchor: str = "start",
        max_w: float | None = None,
    ) -> float:
        if size < self.min_px - 1e-6:
            raise BuildError(f"{s!r}: {size} px is under the {self.min_px:.0f} px minimum of this canvas")
        w = text_width(s, size, weight)
        if max_w is not None and w > max_w + 0.5:
            raise BuildError(f"{s!r} is {w:.0f} px wide at {size} px; {max_w:.0f} px fit")
        extra = f' text-anchor="{anchor}"' if anchor != "start" else ""
        self.texts.append(s)
        self.parts.append(
            f'<text x="{fmt(x)}" y="{fmt(y)}" font-family="{FAMILY}" font-size="{fmt(size)}" '
            f'font-weight="{weight}" fill="{fill}"{extra}>{html.escape(s, quote=False)}</text>'
        )
        return w

    @contextlib.contextmanager
    def group(self, *, transform: str = "", opacity: float = 1.0) -> Iterator[None]:
        attrs = (f' transform="{transform}"' if transform else "") + (
            f' opacity="{opacity:.3f}"' if opacity < 1 else ""
        )
        self.parts.append(f"<g{attrs}>")
        yield
        self.parts.append("</g>")

    def embed(self, other: Sheet, x: float, y: float, w: float, h: float) -> None:
        """Another sheet drawn into the box (x, y, w, h); its texts and facts become this one's."""
        self.parts.append(
            f'<svg x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" viewBox="0 0 {other.w} {other.h}">'
        )
        if other.bg:
            self.parts.append(rect(0, 0, other.w, other.h, fill=other.bg))
        self.parts.extend(other.parts)
        self.parts.append("</svg>")
        self.texts.extend(other.texts)
        self.use(*other.facts)

    def svg(self) -> str:
        w, h = self.w, self.h
        ground = f'<rect width="{w}" height="{h}" fill="{self.bg}"/>\n' if self.bg else ""
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
            + ground
            + "\n".join(self.parts)
            + "\n</svg>\n"
        )


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    rx: float = 0,
    fill: str = "none",
    stroke: str | None = None,
    sw: float = 2,
    opacity: float = 1.0,
) -> str:
    s = f' stroke="{stroke}" stroke-width="{fmt(sw)}"' if stroke else ""
    r = f' rx="{fmt(rx)}"' if rx else ""
    o = f' fill-opacity="{opacity:.3f}"' if opacity < 1 else ""
    return f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}"{r} fill="{fill}"{o}{s}/>'


def line(x1: float, y1: float, x2: float, y2: float, color: str, w: float = 3, cap: str = "butt") -> str:
    return (
        f'<line x1="{fmt(x1)}" y1="{fmt(y1)}" x2="{fmt(x2)}" y2="{fmt(y2)}" stroke="{color}" '
        f'stroke-width="{fmt(w)}" stroke-linecap="{cap}"/>'
    )


def circle(
    cx: float, cy: float, r: float, fill: str, *, stroke: str | None = None, sw: float = 2, opacity: float = 1.0
) -> str:
    s = f' stroke="{stroke}" stroke-width="{fmt(sw)}"' if stroke else ""
    o = f' fill-opacity="{opacity:.3f}"' if opacity < 1 else ""
    return f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="{fmt(r)}" fill="{fill}"{o}{s}/>'


def ellipse(cx: float, cy: float, rx: float, ry: float, fill: str) -> str:
    return f'<ellipse cx="{fmt(cx)}" cy="{fmt(cy)}" rx="{fmt(rx)}" ry="{fmt(ry)}" fill="{fill}"/>'


def poly(points: Sequence[tuple[float, float]], fill: str, *, stroke: str | None = None, sw: float = 2) -> str:
    s = f' stroke="{stroke}" stroke-width="{fmt(sw)}" stroke-linejoin="round"' if stroke else ""
    return f'<polygon points="{" ".join(f"{fmt(x)},{fmt(y)}" for x, y in points)}" fill="{fill}"{s}/>'


def path(d: str, *, fill: str = "none", stroke: str | None = None, sw: float = 2) -> str:
    s = f' stroke="{stroke}" stroke-width="{fmt(sw)}" stroke-linecap="round" stroke-linejoin="round"' if stroke else ""
    return f'<path d="{d}" fill="{fill}"{s}/>'


def tick(cx: float, cy: float, s: float, color: str) -> str:
    return path(
        f"M {fmt(cx - s * 0.42)} {fmt(cy + s * 0.02)} L {fmt(cx - s * 0.12)} {fmt(cy + s * 0.32)} "
        f"L {fmt(cx + s * 0.44)} {fmt(cy - s * 0.34)}",
        stroke=color,
        sw=s * 0.17,
    )


def cross(cx: float, cy: float, s: float, color: str) -> str:
    d = s * 0.32
    return path(
        f"M {fmt(cx - d)} {fmt(cy - d)} L {fmt(cx + d)} {fmt(cy + d)} M {fmt(cx + d)} {fmt(cy - d)} "
        f"L {fmt(cx - d)} {fmt(cy + d)}",
        stroke=color,
        sw=s * 0.17,
    )


def badge(cx: float, cy: float, r: float, ok: bool) -> str:
    return circle(cx, cy, r, GREEN if ok else RED) + (
        tick(cx, cy, r * 1.2, SHADE) if ok else cross(cx, cy, r * 1.2, SURFACE)
    )


def logo(x: float, y: float, s: float) -> str:
    """vieval's mark, as the web app draws it (vieval/static/favicon.svg), s pixels square."""
    k = s / 32
    return rect(x, y, s, s, rx=7 * k, fill=GREEN) + path(
        f"M {fmt(x + 8.5 * k)} {fmt(y + 9.5 * k)} L {fmt(x + 16 * k)} {fmt(y + 23.5 * k)} "
        f"L {fmt(x + 23.5 * k)} {fmt(y + 9.5 * k)}",
        stroke=SHADE,
        sw=3.6 * k,
    )


def ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return 2 * u * u if u < 0.5 else 1 - (-2 * u + 2) ** 2 / 2


def ease_out(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return 1 - (1 - u) ** 3


def wrap(text: str, max_w: float, size: float, weight: int, max_lines: int) -> list[str] | None:
    """Greedy word wrap; None when a word is wider than the line or the text needs more lines."""
    rows: list[str] = []
    cur = ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if text_width(trial, size, weight) <= max_w:
            cur = trial
            continue
        if not cur or text_width(word, size, weight) > max_w:
            return None
        rows.append(cur)
        cur = word
    if cur:
        rows.append(cur)
    return rows if len(rows) <= max_lines else None


def block_text(
    sh: Sheet,
    cx: float,
    cy: float,
    box_w: float,
    box_h: float,
    text: str,
    *,
    fill: str,
    weight: int = 800,
    size_max: float = 120,
    max_lines: int = 2,
    upper: bool = True,
) -> None:
    """Text centred in a box, at the largest size at which it fits in at most max_lines lines."""
    s = text.upper() if upper else text
    size = size_max
    while True:
        rows = wrap(s, box_w, size, weight, max_lines)
        if rows and len(rows) * size * 1.22 <= box_h:
            break
        size -= 2
        if size < 24:
            raise BuildError(f"{text!r} does not fit a {box_w:.0f} x {box_h:.0f} box")
    lh = size * 1.22
    top = cy - len(rows) * lh / 2
    for k, row in enumerate(rows):
        sh.text(cx, top + (k + 0.5) * lh + size * 0.36, row, size=size, weight=weight, fill=fill, anchor="middle")


# ---------------------------------------------------------------------------------------------------------------
# The pictures: what each demo item shows, drawn here (the demo itself writes plain squares)

SKY, CLOUD = "#cfe6f5", "#eef6fc"
PAVE, PAVE_LINE = "#d8d1c6", "#c4bbad"
ROAD, LANE = "#5b6168", "#f3f3f0"
GLASS, GLASS_HI, DOOR = "#9cc7e0", "#d6ebf6", "#6b4f3a"
DARK, STEEL = "#2b3036", "#8a929b"


def pic(bg: str = SKY) -> Sheet:
    return Sheet(PW, PH, bg=bg, min_px=0)


def clouds(sh: Sheet) -> None:
    for cx, cy, r in ((150, 70, 34), (195, 60, 44), (245, 74, 30), (700, 50, 28), (740, 42, 38), (785, 56, 26)):
        sh.add(circle(cx, cy, r, CLOUD))


def pavement(sh: Sheet, y: float = 640) -> None:
    sh.add(rect(0, y, PW, PH - y, fill=PAVE))
    for x in range(-60, PW + 60, 96):
        sh.add(line(x, y, x - 50, PH, PAVE_LINE, 3))
    sh.add(line(0, y, PW, y, PAVE_LINE, 4))


def icon(sh: Sheet, kind: str, cx: float, cy: float, s: float, color: str) -> None:
    """A pictogram, s pixels across: the board's own sign of what the place is."""
    k = s / 100

    def p(x: float, y: float) -> str:
        return f"{fmt(cx + x * k)} {fmt(cy + y * k)}"

    if kind == "cross":
        sh.add(rect(cx - 15 * k, cy - 42 * k, 30 * k, 84 * k, rx=4 * k, fill=color))
        sh.add(rect(cx - 42 * k, cy - 15 * k, 84 * k, 30 * k, rx=4 * k, fill=color))
    elif kind == "fish":
        sh.add(ellipse(cx - 6 * k, cy, 32 * k, 20 * k, color))
        sh.add(poly([(cx + 20 * k, cy), (cx + 46 * k, cy - 20 * k), (cx + 46 * k, cy + 20 * k)], color))
        sh.add(circle(cx - 22 * k, cy - 5 * k, 4 * k, SURFACE))
    elif kind == "bread":
        sh.add(ellipse(cx, cy, 44 * k, 26 * k, color))
        for dx in (-20, 0, 20):
            sh.add(line(cx + (dx - 7) * k, cy - 14 * k, cx + (dx + 7) * k, cy + 6 * k, SURFACE, 5 * k, "round"))
    elif kind == "book":
        sh.add(
            path(
                f"M {p(0, -26)} Q {p(-22, -38)} {p(-46, -30)} L {p(-46, 34)} Q {p(-22, 26)} {p(0, 38)} "
                f"Q {p(22, 26)} {p(46, 34)} L {p(46, -30)} Q {p(22, -38)} {p(0, -26)} Z",
                fill=color,
            )
        )
        sh.add(line(cx, cy - 26 * k, cx, cy + 38 * k, SURFACE, 4 * k))
    elif kind == "bowl":
        sh.add(path(f"M {p(-46, -4)} A {fmt(46 * k)} {fmt(40 * k)} 0 0 0 {p(46, -4)} Z", fill=color))
        sh.add(line(cx - 10 * k, cy - 44 * k, cx + 30 * k, cy - 8 * k, color, 6 * k, "round"))
        sh.add(line(cx + 6 * k, cy - 48 * k, cx + 40 * k, cy - 12 * k, color, 6 * k, "round"))
    elif kind == "bank":
        sh.add(poly([(cx - 48 * k, cy - 18 * k), (cx, cy - 46 * k), (cx + 48 * k, cy - 18 * k)], color))
        for dx in (-34, -12, 12, 34):
            sh.add(rect(cx + (dx - 6) * k, cy - 12 * k, 12 * k, 44 * k, fill=color))
        sh.add(rect(cx - 50 * k, cy + 34 * k, 100 * k, 10 * k, fill=color))
    elif kind == "phone":
        sh.add(rect(cx - 26 * k, cy - 44 * k, 52 * k, 88 * k, rx=9 * k, fill=color))
        sh.add(rect(cx - 19 * k, cy - 34 * k, 38 * k, 60 * k, rx=3 * k, fill=SURFACE, opacity=0.85))
        sh.add(circle(cx, cy + 35 * k, 4 * k, SURFACE))
    elif kind == "star":
        pts = []
        for j in range(10):
            a = -math.pi / 2 + j * math.pi / 5
            r = 44 * k if j % 2 == 0 else 19 * k
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        sh.add(poly(pts, color))
    elif kind == "tree":
        sh.add(rect(cx - 7 * k, cy + 4 * k, 14 * k, 40 * k, fill="#7a5533"))
        sh.add(circle(cx, cy - 14 * k, 34 * k, color))
    elif kind == "handset":
        sh.add(
            path(
                f"M {p(-34, -30)} Q {p(-40, 20)} {p(28, 36)} L {p(38, 18)} L {p(14, 4)} L {p(4, 14)} "
                f"Q {p(-14, 4)} {p(-16, -12)} L {p(-6, -22)} L {p(-20, -44)} Z",
                fill=color,
            )
        )
    else:
        raise BuildError(f"no pictogram {kind!r}")


def storefront(
    sh: Sheet,
    text: str,
    *,
    board: str,
    ink: str,
    wall: str,
    trim: str,
    mark: str | None = None,
    awning: tuple[str, str] | None = None,
) -> None:
    clouds(sh)
    sh.add(rect(0, 96, PW, 560, fill=wall))
    sh.add(rect(0, 96, 26, 560, fill=trim, opacity=0.35), rect(PW - 26, 96, 26, 560, fill=trim, opacity=0.35))
    bx, by, bw, bh = 64, 130, 832, 210
    sh.add(rect(bx + 8, by + 12, bw, bh, rx=16, fill="#000000", opacity=0.16))
    sh.add(rect(bx, by, bw, bh, rx=16, fill=board, stroke=trim, sw=8))
    tx, tw = bx + 34, bw - 68
    if mark:
        icon(sh, mark, bx + 112, by + bh / 2, 120, ink)
        tx, tw = bx + 196, bw - 226
    block_text(sh, tx + tw / 2, by + bh / 2, tw, bh - 44, text, fill=ink)
    if awning:
        for j, x in enumerate(range(64, 896, 64)):
            sh.add(poly([(x, 360), (x + 64, 360), (x + 64, 420), (x + 32, 436), (x, 420)], awning[j % 2]))
    top = 450 if awning else 400
    for x in (104, 556):
        sh.add(rect(x, top, 300, 640 - top, fill=GLASS, stroke=trim, sw=8))
        sh.add(line(x + 40, top + 30, x + 120, top + 110, GLASS_HI, 10, "round"))
        sh.add(line(x + 70, top + 30, x + 150, top + 110, GLASS_HI, 6, "round"))
    sh.add(rect(420, top - 20, 120, 660 - top, fill=DOOR, stroke=trim, sw=8))
    sh.add(circle(522, top + 120, 7, "#e6c27a"))
    pavement(sh)


def vehicle_rear(sh: Sheet, plate_text: str, *, body: str, truck: bool) -> None:
    clouds(sh)
    sh.add(rect(0, 300, PW, 420, fill=ROAD))
    for x in range(40, PW, 180):
        sh.add(rect(x, 640, 90, 14, fill=LANE))
    if truck:
        sh.add(rect(170, 90, 620, 430, rx=14, fill=body, stroke="#3b424a", sw=6))
        for x in (250, 480, 710):
            sh.add(line(x, 110, x, 500, "#3b424a", 4))
    else:
        sh.add(path("M 190 330 Q 210 190 330 170 L 630 170 Q 750 190 770 330 Z", fill=body, stroke="#3b424a", sw=6))
        sh.add(path("M 250 320 Q 270 220 345 206 L 615 206 Q 690 220 710 320 Z", fill="#2f3b47"))
        sh.add(rect(160, 320, 640, 200, rx=34, fill=body, stroke="#3b424a", sw=6))
    y = 360 if truck else 350
    sh.add(rect(176, y, 96, 46, rx=10, fill="#c0392b"), rect(688, y, 96, 46, rx=10, fill="#c0392b"))
    sh.add(rect(150, 520, 660, 40, rx=14, fill=DARK))
    sh.add(rect(230, 540, 90, 70, rx=16, fill="#1d2126"), rect(640, 540, 90, 70, rx=16, fill="#1d2126"))
    sh.add(rect(300, 420, 360, 96, rx=10, fill="#fdfdfb", stroke="#1d2126", sw=7))
    block_text(sh, 480, 468, 320, 80, plate_text, fill="#1d2126", size_max=78, max_lines=1, upper=False)


def stand_board(sh: Sheet, title: str, big: str, *, mark: str | None = None) -> None:
    clouds(sh)
    sh.add(rect(0, 230, PW, 420, fill="#e9e2d6"))
    pavement(sh)
    sh.add(rect(300, 470, 22, 220, fill="#3b424a"), rect(640, 470, 22, 220, fill="#3b424a"))
    sh.add(rect(170, 120, 620, 380, rx=18, fill=SURFACE, stroke="#2d3748", sw=10))
    block_text(sh, 480, 196, 520, 90, title, fill="#2d3748", weight=600, size_max=60, max_lines=1)
    sh.add(line(230, 250, 730, 250, BORDER, 6))
    x0, w = 210, 540
    if mark:
        icon(sh, mark, 270, 370, 110, "#2d3748")
        x0, w = 330, 430
    block_text(sh, x0 + w / 2, 370, w, 180, big, fill="#c0392b", size_max=120, max_lines=1, upper=False)


def road_sign(sh: Sheet, text: str, *, color: str, arrow: bool) -> None:
    clouds(sh)
    for x, h in ((0, 220), (120, 300), (260, 180), (560, 260), (720, 340), (860, 200)):
        sh.add(rect(x, 640 - h, 120, h, fill="#b9cbd8"))
    sh.add(rect(0, 560, PW, 160, fill=ROAD))
    sh.add(rect(458, 300, 44, 420, fill=STEEL))
    sh.add(rect(90, 120, 780, 230, rx=20, fill=color))
    sh.add(rect(106, 136, 748, 198, rx=14, fill="none", stroke=SURFACE, sw=8))
    x0, w = 150, 660
    if arrow:
        sh.add(path("M 150 235 L 280 235 M 240 190 L 290 235 L 240 280", stroke=SURFACE, sw=20))
        x0, w = 320, 500
    block_text(sh, x0 + w / 2, 235, w, 150, text, fill=SURFACE, size_max=96)


def gate(sh: Sheet, text: str) -> None:
    clouds(sh)
    sh.add(rect(0, 360, PW, 290, fill="#ddd5c8"))
    pavement(sh)
    for x in (70, 770):
        sh.add(rect(x, 170, 120, 480, fill="#c9b9a3", stroke="#8c7b66", sw=6))
        sh.add(rect(x - 12, 150, 144, 36, fill="#8c7b66"))
    for x in range(200, 770, 36):
        sh.add(rect(x, 300, 10, 340, fill="#4a4f56"))
    sh.add(rect(190, 290, 580, 18, fill="#4a4f56"))
    sh.add(rect(250, 380, 460, 170, rx=14, fill=SURFACE, stroke="#c0392b", sw=12))
    block_text(sh, 480, 465, 400, 120, text, fill="#c0392b", size_max=84)


def billboard(sh: Sheet, text: str) -> None:
    clouds(sh)
    sh.add(path("M 0 560 Q 220 470 470 540 T 960 520 L 960 720 L 0 720 Z", fill="#8fc77a"))
    sh.add(path("M 0 620 Q 300 560 620 630 T 960 610 L 960 720 L 0 720 Z", fill="#6fb35d"))
    sh.add(rect(250, 420, 26, 270, fill=MUTED), rect(690, 420, 26, 270, fill=MUTED))
    sh.add(rect(70, 96, 820, 360, rx=10, fill="#3b424a"))
    sh.add(rect(88, 114, 784, 324, rx=6, fill="#1f8f4e"))
    icon(sh, "tree", 200, 280, 150, "#bfe8a8")
    block_text(sh, 545, 276, 560, 270, text, fill=SURFACE, size_max=96)


def door_sign(sh: Sheet, title: str, big: str) -> None:
    sh.add(rect(0, 0, PW, PH, fill="#e9e2d6"))
    sh.add(rect(250, 60, 460, 600, fill=GLASS, stroke="#5a4636", sw=16))
    sh.add(line(300, 110, 420, 230, GLASS_HI, 14, "round"))
    sh.add(line(270, 60, 480, 210, "#5a4636", 4), line(690, 60, 480, 210, "#5a4636", 4))
    sh.add(rect(320, 200, 320, 240, rx=16, fill=SURFACE, stroke="#2d3748", sw=8))
    block_text(sh, 480, 255, 260, 70, title, fill="#2d3748", weight=600, size_max=56, max_lines=1)
    block_text(sh, 480, 365, 280, 130, big, fill="#c0392b", size_max=130, max_lines=1, upper=False)
    sh.add(rect(0, 660, PW, 60, fill=PAVE))


def bus(sh: Sheet, text: str) -> None:
    clouds(sh)
    sh.add(rect(0, 520, PW, 200, fill=ROAD))
    sh.add(rect(60, 170, 860, 380, rx=40, fill="#1f8f4e"))
    sh.add(rect(60, 430, 860, 40, fill="#f2c94c"))
    for x in range(470, 860, 130):
        sh.add(rect(x, 250, 100, 150, rx=10, fill=GLASS))
    sh.add(rect(90, 200, 330, 220, rx=14, fill=GLASS))
    sh.add(rect(110, 222, 290, 110, rx=10, fill="#1d2126"))
    block_text(sh, 255, 277, 250, 90, text, fill="#ffb020", size_max=72, max_lines=1)
    for x in (230, 760):
        sh.add(circle(x, 550, 58, "#1d2126"), circle(x, 550, 24, STEEL))


def speed_sign(sh: Sheet, text: str) -> None:
    number, _, unit = text.partition(" ")
    clouds(sh)
    sh.add(rect(0, 520, PW, 200, fill=ROAD))
    sh.add(rect(458, 380, 44, 340, fill=STEEL))
    sh.add(circle(480, 230, 176, SURFACE, stroke="#c0392b", sw=44))
    block_text(sh, 480, 236, 240, 170, number, fill=INK, size_max=170, max_lines=1, upper=False)
    sh.add(rect(380, 430, 200, 80, rx=10, fill=SURFACE, stroke=INK, sw=6))
    block_text(sh, 480, 470, 170, 60, unit, fill=INK, size_max=56, max_lines=1, upper=False)


def banner(sh: Sheet, text: str) -> None:
    clouds(sh)
    sh.add(rect(0, 560, PW, 160, fill=ROAD))
    sh.add(rect(40, 100, 24, 620, fill=MUTED), rect(896, 100, 24, 620, fill=MUTED))
    sh.add(path("M 64 150 Q 480 130 896 150 L 896 420 Q 480 400 64 420 Z", fill="#d62828"))
    block_text(sh, 480, 282, 760, 220, text, fill="#ffd23f", size_max=80)


def building(sh: Sheet, floors: int, label: str) -> None:
    clouds(sh)
    top = 60
    sh.add(rect(240, top, 480, 600, fill="#b8c4cf", stroke="#7d8b98", sw=6))
    fh = 480 / floors
    for f in range(floors):
        y = top + 16 + f * fh
        for x in range(270, 700, 70):
            sh.add(rect(x, y + 4, 48, fh - 12, rx=3, fill=GLASS))
    sh.add(rect(200, 560, 560, 110, rx=12, fill="#2d3748"))
    block_text(sh, 480, 615, 500, 80, label, fill=SURFACE, size_max=64, max_lines=1)
    pavement(sh, 670)


def exit_sign(sh: Sheet, text: str) -> None:
    sh.add(rect(0, 0, PW, PH, fill="#ece6dc"))
    sh.add(rect(110, 170, 740, 330, rx=18, fill="#138a4b", stroke="#0d5f34", sw=10))
    sh.add(circle(220, 250, 22, SURFACE))
    sh.add(
        path(
            "M 214 278 L 196 340 L 160 372 M 200 330 L 236 360 L 250 410 M 210 296 L 252 316 L 276 300 "
            "M 208 300 L 176 318",
            stroke=SURFACE,
            sw=16,
        )
    )
    sh.add(path("M 300 330 L 360 330 M 336 304 L 364 330 L 336 356", stroke=SURFACE, sw=14))
    block_text(sh, 600, 335, 440, 240, text, fill=SURFACE, size_max=84)
    sh.add(rect(0, 640, PW, 80, fill="#cfc6b8"))


# Which drawing each scene-text item gets (demo.SCENE_TEXT, in order): its answer is what the picture says.
SCENE_PLAN: dict[int, Callable[[Sheet, str], None]] = {
    0: lambda sh, t: storefront(
        sh,
        t,
        board="#f7e1b5",
        ink="#7a3e12",
        wall="#f3ede4",
        trim="#a0522d",
        mark="bread",
        awning=("#d35400", "#fbe9d0"),
    ),
    1: lambda sh, t: storefront(sh, t, board="#1f5fbf", ink=SURFACE, wall="#dfe5ea", trim="#24456b", mark="fish"),
    2: lambda sh, t: vehicle_rear(sh, t, body="#f4f6f7", truck=False),
    3: lambda sh, t: stand_board(sh, "Gửi xe máy", t),
    4: lambda sh, t: road_sign(sh, t, color="#1f5fbf", arrow=False),
    5: gate,
    6: lambda sh, t: storefront(sh, t, board="#1b3a6b", ink="#ffd23f", wall="#f2e3c9", trim="#7a5533", mark="book"),
    7: billboard,
    8: lambda sh, t: door_sign(sh, "Mở cửa", t),
    9: lambda sh, t: storefront(sh, t, board=SURFACE, ink="#138a4b", wall="#e6efe9", trim="#138a4b", mark="cross"),
    10: lambda sh, t: vehicle_rear(sh, t, body="#e8a33d", truck=True),
    11: bus,
    12: lambda sh, t: road_sign(sh, t, color="#1f5fbf", arrow=True),
    13: lambda sh, t: storefront(
        sh,
        t,
        board="#c0392b",
        ink="#ffe9a8",
        wall="#f6e7d2",
        trim="#7a2a1f",
        mark="bowl",
        awning=("#c0392b", "#f8e3c2"),
    ),
    14: speed_sign,
    15: lambda sh, t: storefront(sh, t, board=SURFACE, ink="#1f5fbf", wall="#eef2f6", trim="#c0392b", mark="cross"),
    16: banner,
    17: lambda sh, t: storefront(sh, t, board="#13294b", ink="#e8c26b", wall="#e9e6e0", trim="#8a6d2f", mark="bank"),
    18: lambda sh, t: stand_board(sh, "Liên hệ", t, mark="handset"),
    19: lambda sh, t: storefront(sh, t, board="#ff6b35", ink=SURFACE, wall="#f1f1ef", trim="#9c3d16", mark="phone"),
    20: lambda sh, t: building(sh, 12, "Tòa nhà 12 tầng"),
    21: lambda sh, t: storefront(sh, t, board="#2e7d32", ink="#fff8e1", wall="#dcebd5", trim="#1b5e20", mark="tree"),
    22: exit_sign,
    23: lambda sh, t: storefront(sh, t, board="#6d1f2d", ink="#e8c26b", wall="#efe6de", trim="#4a121c", mark="star"),
}


def exam_picture(i: int) -> Sheet:
    """A quiz card with the pictogram the question is about (demo.EXAM, in order)."""
    sh = pic("#e9eef3")
    sh.add(rect(70, 50, 820, 620, rx=28, fill=SURFACE, stroke=BORDER, sw=4))
    cx, cy = 480, 360
    if i == 0:
        sh.add(circle(cx, cy, 200, SURFACE, stroke="#c0392b", sw=44))
    elif i == 1:
        sh.add(rect(cx - 90, cy - 250, 180, 500, rx=36, fill=DARK))
        sh.add(circle(cx, cy, 92, "#ffc400", opacity=0.35))
        for k, c in enumerate(("#4a4f56", "#ffc400", "#4a4f56")):
            sh.add(circle(cx, cy - 160 + 160 * k, 62, c))
    elif i == 2:
        sh.add(
            path(
                f"M {cx} {cy + 210} C {cx - 40} {cy + 120} {cx - 150} {cy + 40} {cx - 150} {cy - 60} "
                f"A 150 150 0 0 1 {cx + 150} {cy - 60} C {cx + 150} {cy + 40} {cx + 40} {cy + 120} {cx} {cy + 210} Z",
                fill="#c0392b",
            )
        )
        sh.add(circle(cx, cy - 60, 64, SURFACE))
    elif i == 3:
        sh.add(rect(cx - 260, cy - 120, 520, 220, rx=30, fill=SURFACE, stroke="#3b424a", sw=10))
        icon(sh, "cross", cx - 40, cy - 10, 130, "#c0392b")
        sh.add(rect(cx - 70, cy - 160, 140, 40, rx=10, fill="#2d6cdf"))
        sh.add(circle(cx - 150, cy + 110, 46, DARK), circle(cx + 150, cy + 110, 46, DARK))
    elif i == 4:
        sh.add(poly([(cx - 90, 90), (cx + 90, 90), (cx + 330, 630), (cx - 330, 630)], ROAD))
        sh.add(poly([(cx - 8, 90), (cx + 8, 90), (cx + 22, 630), (cx - 22, 630)], LANE))
    elif i == 5:
        sh.add(path(f"M {cx - 220} {cy + 90} A 230 230 0 1 1 {cx + 220} {cy + 90}", stroke="#3b424a", sw=36))
        for k in range(9):
            a = math.pi * (1.1 + 0.8 * k / 8)
            sh.add(
                line(
                    cx + 170 * math.cos(a),
                    cy + 30 + 170 * math.sin(a),
                    cx + 200 * math.cos(a),
                    cy + 30 + 200 * math.sin(a),
                    "#3b424a",
                    10,
                )
            )
        sh.add(line(cx, cy + 30, cx + 120, cy - 110, "#c0392b", 18, "round"), circle(cx, cy + 30, 26, "#3b424a"))
        block_text(sh, cx, cy + 170, 240, 90, "km/h", fill="#3b424a", size_max=80, max_lines=1, upper=False)
    elif i == 6:
        pts = [
            (cx + 220 * math.cos(math.pi / 8 + k * math.pi / 4), cy + 220 * math.sin(math.pi / 8 + k * math.pi / 4))
            for k in range(8)
        ]
        sh.add(poly(pts, "#c0392b", stroke=SURFACE, sw=14))
        block_text(sh, cx, cy, 340, 150, "STOP", fill=SURFACE, size_max=130, max_lines=1)
    elif i == 7:
        sh.add(rect(70, cy + 30, 820, 260, fill="#5aa9e6"))
        for y in (cy + 90, cy + 170):
            sh.add(
                path(f"M 110 {y} Q 180 {y - 26} 250 {y} T 390 {y} T 530 {y} T 670 {y} T 810 {y}", stroke=SURFACE, sw=8)
            )
        sh.add(rect(70, cy - 20, 820, 40, fill="#7a5533"))
        for x in (230, 480, 730):
            sh.add(path(f"M {x - 120} {cy - 20} A 120 120 0 0 1 {x + 120} {cy - 20}", stroke="#7a5533", sw=22))
    elif i == 8:
        sh.add(rect(70, cy - 40, 820, 300, fill=ROAD))
        for x in range(120, 880, 80):
            sh.add(rect(x, cy - 20, 44, 260, fill=LANE))
        sh.add(circle(cx, cy - 190, 40, "#2d6cdf"))
        sh.add(
            path(
                f"M {cx} {cy - 140} L {cx - 10} {cy - 40} L {cx - 60} {cy + 30} M {cx - 10} {cy - 40} "
                f"L {cx + 40} {cy + 30} M {cx - 2} {cy - 120} L {cx - 60} {cy - 80} M {cx - 2} {cy - 120} "
                f"L {cx + 56} {cy - 96}",
                stroke="#2d6cdf",
                sw=24,
            )
        )
    elif i == 9:
        sh.add(poly([(cx, cy - 230), (cx + 250, cy + 190), (cx - 250, cy + 190)], SURFACE, stroke="#c0392b", sw=40))
        block_text(sh, cx, cy + 50, 120, 220, "!", fill=INK, size_max=220, max_lines=1)
    elif i == 10:
        for y in range(90, 560, 70):
            for x in range(120, 880, 90):
                sh.add(line(x + (y % 140) / 3, y, x + (y % 140) / 3 - 14, y + 34, "#5aa9e6", 6, "round"))
        for x in (cx - 230, cx + 230):
            sh.add(rect(x - 110, cy + 60, 220, 130, rx=26, fill="#2d6cdf"))
            sh.add(rect(x - 80, cy + 20, 160, 70, rx=18, fill="#9cc7e0"))
        sh.add(
            path(
                f"M {cx - 90} {cy + 260} L {cx + 90} {cy + 260} M {cx - 60} {cy + 236} L {cx - 94} {cy + 260} "
                f"L {cx - 60} {cy + 284} M {cx + 60} {cy + 236} L {cx + 94} {cy + 260} L {cx + 60} {cy + 284}",
                stroke=INK,
                sw=12,
            )
        )
    elif i == 11:
        sh.add(rect(150, 90, 660, 200, rx=20, fill="#1f8f4e"))
        block_text(sh, cx, 190, 560, 130, "Cao tốc", fill=SURFACE, size_max=96, max_lines=1)
        sh.add(circle(cx, cy + 130, 150, SURFACE, stroke="#c0392b", sw=30))
        sh.add(circle(cx - 70, cy + 160, 34, INK), circle(cx + 70, cy + 160, 34, INK))
        sh.add(
            path(
                f"M {cx - 70} {cy + 160} L {cx - 10} {cy + 100} L {cx + 70} {cy + 160} M {cx - 10} {cy + 100} "
                f"L {cx + 30} {cy + 80}",
                stroke=INK,
                sw=16,
            )
        )
        sh.add(line(cx - 106, cy + 236, cx + 106, cy + 24, "#c0392b", 30))
    else:
        raise BuildError(f"no exam picture {i}")
    return sh


def intersection() -> Sheet:
    sh = pic("#cfc8bd")
    sh.add(rect(0, 250, PW, 220, fill=ROAD), rect(370, 0, 220, PH, fill=ROAD))
    for x in list(range(0, 330, 60)) + list(range(640, PW, 60)):
        sh.add(rect(x, 356, 34, 8, fill=LANE))
    for y in list(range(0, 210, 60)) + list(range(510, PH, 60)):
        sh.add(rect(476, y, 8, 34, fill=LANE))
    for k in range(7):
        sh.add(rect(380 + k * 30, 212, 16, 34, fill=LANE), rect(380 + k * 30, 474, 16, 34, fill=LANE))
        sh.add(rect(332, 260 + k * 30, 34, 16, fill=LANE), rect(594, 260 + k * 30, 34, 16, fill=LANE))
    for cx, cy in ((90, 110), (860, 600), (860, 110), (90, 610)):
        sh.add(circle(cx, cy, 58, "#5f9f4f"), circle(cx - 14, cy - 14, 30, "#78b866"))
    return sh


def _rotated(sh: Sheet, x: float, y: float, ang: float, parts: Sequence[str]) -> None:
    with sh.group(transform=f"translate({fmt(x)} {fmt(y)}) rotate({fmt(ang)})"):
        sh.add(*parts)


def car(sh: Sheet, x: float, y: float, ang: float, color: str, long: float = 120) -> None:
    _rotated(
        sh,
        x,
        y,
        ang,
        [
            rect(-long / 2, -30, long, 60, rx=14, fill=color, stroke=DARK, sw=3),
            rect(long / 2 - 44, -24, 22, 48, rx=6, fill="#2f3b47"),
            rect(-long / 2 + 16, -22, 18, 44, rx=5, fill="#2f3b47"),
        ],
    )


def moto(sh: Sheet, x: float, y: float, ang: float, color: str) -> None:
    _rotated(sh, x, y, ang, [rect(-26, -9, 52, 18, rx=8, fill=color, stroke=DARK, sw=2), circle(-2, 0, 10, DARK)])


def person(sh: Sheet, x: float, y: float, color: str = "#2d6cdf") -> None:
    sh.add(ellipse(x, y, 16, 10, color), circle(x, y, 8, "#f1c27d"))


def lights(sh: Sheet, state: str) -> None:
    for x, y in ((330, 200), (612, 488)):
        sh.add(rect(x, y, 28, 70, rx=6, fill=DARK))
        for k, c in enumerate(("#c0392b", "#ffc400", "#27ae60")):
            on = (state, k) in (("red", 0), ("yellow", 1), ("green", 2))
            sh.add(circle(x + 14, y + 13 + k * 22, 8, c if on else "#4a4f56"))


def sparks(sh: Sheet, d: str) -> None:
    sh.add(path(d, stroke="#ffc400", sw=6))


def crowd(sh: Sheet) -> None:
    for k, c in enumerate(["#e67e22", "#2d6cdf", "#16a085", "#e74c3c", "#9b59b6", "#f1c40f"]):
        moto(sh, 80 + 52 * k, 150 + 30 * (k % 3), 0, c)
    car(sh, 200, 300, 0, "#95a5a6")
    car(sh, 760, 420, 180, "#3498db")
    lights(sh, "green")


# The camera items' scenes, as the questions describe them (demo.CAMERA, in order)
CAMERA_PLAN: dict[int, Callable[[Sheet], Any]] = {
    0: lambda sh: (
        car(sh, 200, 300, 0, "#e74c3c"),
        car(sh, 760, 420, 180, "#3498db"),
        moto(sh, 150, 205, 0, "#e67e22"),
        moto(sh, 250, 515, 0, "#16a085"),
        lights(sh, "green"),
    ),
    1: lambda sh: (
        person(sh, 120, 200),
        person(sh, 860, 520, "#e67e22"),
        car(sh, 230, 300, 0, "#f1c40f"),
        car(sh, 700, 420, 180, "#95a5a6"),
        lights(sh, "green"),
    ),
    2: lambda sh: (
        car(sh, 160, 300, 0, "#3498db"),
        car(sh, 300, 420, 0, "#e74c3c"),
        car(sh, 720, 420, 180, "#ecf0f1"),
        lights(sh, "green"),
    ),
    3: lambda sh: (car(sh, 250, 300, 0, "#9b59b6"), car(sh, 480, 120, 90, "#ecf0f1"), lights(sh, "green")),
    4: lambda sh: (
        car(sh, 440, 320, 0, "#e74c3c"),
        car(sh, 530, 380, 90, "#3498db"),
        sparks(sh, "M 490 290 L 500 260 M 520 300 L 545 280 M 470 300 L 450 275"),
        lights(sh, "yellow"),
    ),
    5: lambda sh: (
        car(sh, 260, 300, 0, "#16a085"),
        car(sh, 690, 420, 180, "#f39c12"),
        person(sh, 470, 225),
        lights(sh, "red"),
    ),
    6: lambda sh: (
        person(sh, 120, 190),
        person(sh, 210, 150, "#e67e22"),
        person(sh, 300, 200, "#16a085"),
        car(sh, 240, 300, 0, "#3498db"),
        lights(sh, "green"),
    ),
    7: lambda sh: (
        car(sh, 180, 300, 0, "#ecf0f1"),
        car(sh, 260, 420, 0, "#e74c3c"),
        car(sh, 760, 300, 0, "#3498db"),
        lights(sh, "green"),
    ),
    8: lambda sh: (car(sh, 300, 360, 4, "#f4f6f7", long=190), car(sh, 760, 420, 180, "#e74c3c"), lights(sh, "green")),
    9: lambda sh: (
        moto(sh, 760, 420, 0, "#e74c3c"),
        car(sh, 640, 300, 180, "#3498db"),
        moto(sh, 200, 300, 0, "#16a085"),
        lights(sh, "green"),
    ),
    10: lambda sh: (
        moto(sh, 470, 350, 40, "#e67e22"),
        moto(sh, 500, 380, 200, "#2d6cdf"),
        sparks(sh, "M 486 330 L 494 306 M 512 350 L 534 336"),
        lights(sh, "green"),
    ),
    11: crowd,
}


def picture(bench: str, i: int) -> Sheet:
    """The picture of item i of a demo benchmark."""
    if bench == "demo-scene-text":
        sh = pic()
        SCENE_PLAN[i](sh, demo.SCENE_TEXT[i][1])
        return sh
    if bench == "demo-exam":
        return exam_picture(i)
    if bench == "demo-camera":
        sh = intersection()
        CAMERA_PLAN[i](sh)
        return sh
    raise BuildError(f"no picture for {bench} item {i}")


# ---------------------------------------------------------------------------------------------------------------
# The rasteriser: SVG to pixels with the vendored font only (resvg); PNG, GIF (Pillow) and H.264 (imageio-ffmpeg)


class Raster:
    def __init__(self) -> None:
        try:
            import resvg_py
            from PIL import Image
        except ImportError as e:
            raise BuildError(
                "the rasteriser is not installed: run this script with "
                "`uv run --no-project --with resvg-py --with pillow --with imageio-ffmpeg --with playwright`"
            ) from e
        self.resvg, self.Image = resvg_py, Image
        self.fonts = [str(FONT_DIR / name) for name in FONT_FILES.values()]
        self._cache: dict[tuple[str, int], Any] = {}

    def png_bytes(self, svg: str, width: int) -> bytes:
        return bytes(
            self.resvg.svg_to_bytes(
                svg_string=svg,
                width=width,
                skip_system_fonts=True,
                font_files=self.fonts,
                font_family=FAMILY,
                sans_serif_family=FAMILY,
            )
        )

    def image(self, svg: str, width: int, mode: str = "RGB") -> Any:
        key = (svg, width)
        if key not in self._cache:
            with self.Image.open(io.BytesIO(self.png_bytes(svg, width))) as im:
                self._cache[key] = im.convert("RGBA")
            if len(self._cache) > 48:
                self._cache.pop(next(iter(self._cache)))
        im = self._cache[key]
        return im if mode == "RGBA" else im.convert(mode)

    def png(self, im: Any, out: Path) -> None:
        im.convert("RGB").save(out, format="PNG", optimize=True)

    def gif(self, frames: Iterable[tuple[Any, int]], out: Path) -> None:
        """One palette for the whole loop (from its key frames), no dithering; a frame like the last merged into it."""
        merged: list[list[Any]] = []
        last = b""
        for im, ms in frames:
            rgb = im.convert("RGB")
            raw = rgb.tobytes()
            if merged and raw == last:
                merged[-1][1] += ms
                continue
            merged.append([rgb, ms])
            last = raw
        step = max(1, math.ceil(len(merged) / 40))  # every frame of a short loop: a colour only one shows stays
        sample = [m[0] for m in merged[::step]]
        sheet = self.Image.new("RGB", (GIF_W, GIF_H * len(sample)))
        for k, im in enumerate(sample):
            sheet.paste(im, (0, GIF_H * k))
        palette = sheet.quantize(colors=256, method=self.Image.Quantize.MEDIANCUT, dither=self.Image.Dither.NONE)
        q = [im.quantize(palette=palette, dither=self.Image.Dither.NONE) for im, _ in merged]
        q[0].save(
            out,
            format="GIF",
            save_all=True,
            append_images=q[1:],
            duration=[ms for _, ms in merged],
            loop=0,
            disposal=1,
            optimize=False,
        )

    def mp4(self, frames: Iterable[Any], out: Path) -> None:
        try:
            import imageio_ffmpeg
        except ImportError as e:
            raise BuildError("imageio-ffmpeg is not installed (see the usage line)") from e
        writer = imageio_ffmpeg.write_frames(
            str(out),
            (AW, AH),
            fps=MP4_FPS,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=None,
            macro_block_size=8,
            ffmpeg_log_level="error",
            output_params=[
                "-crf",
                "20",
                "-preset",
                "slow",
                "-tune",
                "animation",
                "-movflags",
                "+faststart",
                "-map_metadata",
                "-1",
            ],
        )
        writer.send(None)
        for im in frames:
            writer.send(im.convert("RGB").tobytes())
        writer.close()


# ---------------------------------------------------------------------------------------------------------------
# The demo, as `vieval demo` runs it, with the pictures drawn and the clock fixed; and the showcase, scored


class Clock:
    """The runs' clock: CLOCK_START, then a minute more at each reading (the same pages every build)."""

    def __init__(self) -> None:
        self.n = 0

    def __call__(self) -> str:
        self.n += 1
        return (CLOCK_START + dt.timedelta(minutes=self.n - 1)).isoformat()


@contextlib.contextmanager
def patched(module: Any, name: str, value: Any) -> Iterator[None]:
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


def build_demo(folder: Path, raster: Raster) -> None:
    def drawn(root: Path, i: int) -> str:
        rel = f"media/{i:04d}.png"
        (root / "media").mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(raster.png_bytes(picture(root.name, i).svg(), PW))
        return rel

    with patched(demo, "_image", drawn), patched(vrun, "utc_now", Clock()):
        code = demo.main(out=str(folder), progress=lambda *_: None)
    if code != 0:
        raise BuildError(f"vieval demo failed ({code})")


@dataclass
class Showcase:
    item: dict[str, Any]
    answer: str
    plain: str
    scored: dict[str, Any]
    plain_scored: dict[str, Any]
    rungs: list[tuple[str, float]]
    facts: dict[str, Fact] = field(default_factory=dict)


RUNG_NAMES = {"raw": "raw", "nfc": "+NFC", "basic": "+basic", "tone": "+tone", "iy": "+i/y", "number": "+number"}


def showcase(folder: Path) -> Showcase:
    bench = load_benchmark(folder / "bench" / "demo-scene-text")
    item = next(it for it in bench.items("test") if it["id"] == SHOWCASE)
    rec = vrun.read_predictions(folder / "runs" / RUN_A / "predictions.jsonl").get((bench.name, SHOWCASE))
    if not rec or not isinstance(rec.get("prediction"), str):
        raise BuildError(f"{RUN_A} holds no answer to {SHOWCASE}")
    scored = score_item(bench, item, rec, "vi")
    plain = sim.strip_diacritics(rec["prediction"])
    plain_scored = score_item(bench, item, {"prediction": plain, "lang": "vi"}, "vi")
    rows = (folder / "runs" / RUN_A / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    row = next(r for r in map(json.loads, filter(str.strip, rows)) if r["id"] == SHOWCASE)
    if (scored["official"], scored["fair"], plain_scored["fair"]) != (0.0, 1.0, 0.0):
        raise BuildError(
            f"the showcase no longer holds: official {scored['official']}, fair {scored['fair']} for "
            f"{rec['prediction']!r}; fair {plain_scored['fair']} without diacritics"
        )
    if (row["official"], row["fair"]) != (scored["official"], scored["fair"]):
        raise BuildError(f"{RUN_A}'s scores.jsonl reads {SHOWCASE} otherwise than score_item does")
    ladder = scored["ladder"][bench.primary]
    rungs: list[tuple[str, float]] = []
    for rung in ("raw", "nfc", "basic", "tone", "iy", "number"):
        rungs.append((rung, float(ladder[rung])))
        if ladder[rung] >= 1:
            break
    where = f"{RUN_A}'s answer to {SHOWCASE}"
    sc = Showcase(
        item=item, answer=rec["prediction"], plain=plain, scored=scored, plain_scored=plain_scored, rungs=rungs
    )
    by = "vieval.score.score_item, as the run's scores.jsonl has it"
    plain_by = "vieval.score.score_item on vieval.sim.strip_diacritics(answer)"
    sc.facts = {
        "official": Fact("0", f"official score of {where}", by, scored["official"]),
        "fair": Fact("1", f"fair score of {where}", by, scored["fair"]),
        "plain_official": Fact(
            "0", "official score of that answer without its diacritics", plain_by, plain_scored["official"]
        ),
        "plain_fair": Fact("0", "fair score of that answer without its diacritics", plain_by, plain_scored["fair"]),
        "version": Fact(__version__, "vieval's version", "vieval.__version__", __version__),
    }
    for rung, value in rungs:
        sc.facts[f"rung:{rung}"] = Fact(
            RUNG_NAMES[rung], f"exact match at the {rung} rung of the ladder", "score_item's ladder", value
        )
    return sc


# ---------------------------------------------------------------------------------------------------------------
# The web app's pages, served by `vieval serve` and taken by a headless browser


@dataclass
class Shot:
    name: str
    route: str
    image: Any  # RGBA, AW x AH
    boxes: dict[str, tuple[float, float, float, float]]  # (x, y, w, h) on the shot, in its pixels


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextlib.contextmanager
def serving(folder: Path) -> Iterator[str]:
    port = free_port()
    cmd = [
        sys.executable,
        "-m",
        "vieval",
        "serve",
        "--runs",
        str(folder / "runs"),
        "--bench",
        str(folder / "bench"),
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 30
        while True:
            with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
            if proc.poll() is not None or time.monotonic() > deadline:
                proc.kill()
                err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
                raise BuildError(f"vieval serve did not start: {err.strip()[-400:]}")
            time.sleep(0.2)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()


def take_shots(base: str, raster: Raster) -> dict[str, Shot]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        raise BuildError("Playwright is not installed (see the usage line), or pass --no-browser") from e
    image = raster.Image
    shots: dict[str, Shot] = {}
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)
        except Exception:  # no installed Chrome: Playwright's own Chromium (`playwright install chromium`)
            browser = p.chromium.launch(headless=True)

        def context(w: int, h: int) -> Any:
            # bypass_csp lets this browser hide the page's footer (it prints the runs folder's local path); the app
            # and its Content-Security-Policy are as they are
            return browser.new_context(
                viewport={"width": w, "height": h},
                device_scale_factor=AW / w,
                bypass_csp=True,
                locale="en-US",
                timezone_id=TZ,
                color_scheme="light",
            )

        def go(page: Any, route: str) -> None:
            page.goto(f"{base}/{route}", wait_until="networkidle")
            page.add_style_tag(content=".foot{display:none!important}")
            page.wait_for_timeout(500)

        def scroll_to(page: Any, locator: Any, margin: float) -> None:
            """Scroll so the element's top sits margin pixels below the app's sticky top bar."""
            bar = page.locator(".top").first.bounding_box()["height"]
            box = locator.bounding_box()
            y = page.evaluate("window.scrollY") + box["y"] - bar - margin
            page.evaluate("y => window.scrollTo(0, y)", max(0, y))
            page.wait_for_timeout(300)

        def snap(page: Any, name: str, route: str, boxes: dict[str, Any], scale: float) -> None:
            im = image.open(io.BytesIO(page.screenshot())).convert("RGBA")
            if im.size != (AW, AH):
                raise BuildError(f"the {name} page shot is {im.size}, not {(AW, AH)}")
            found = {}
            for key, loc in boxes.items():
                b = loc.bounding_box()
                found[key] = (b["x"] * scale, b["y"] * scale, b["width"] * scale, b["height"] * scale)
            shots[name] = Shot(name, route, im, found)

        ctx = context(960, 540)
        page = ctx.new_page()
        go(page, "#/")
        snap(page, "lead", "#/", {}, 2)
        route = f"#/run/{RUN_A}"
        go(page, route)
        scroll_to(page, page.get_by_text("Demo: scene text (invented)").first, 16)
        snap(page, "run", route, {}, 2)
        queue = page.evaluate("n => fetch(`/api/runs/${n}/review?bench=demo-scene-text`).then(r => r.json())", RUN_A)
        pos = next(k for k, x in enumerate(queue["queue"]) if x["id"] == SHOWCASE) + 1
        route = f"#/review/{RUN_A}?bench=demo-scene-text&i={pos}"
        go(page, route)
        scroll_to(page, page.locator(".review-card").first, 12)
        right = page.locator(".verdicts .btn.verdict").first
        snap(page, "review", route, {"card": page.locator(".review-card").first, "right": right}, 2)
        right.click()
        page.wait_for_timeout(800)
        scroll_to(page, page.locator(".review-card").first, 12)
        snap(page, "reviewed", route, {}, 2)
        ctx.close()
        ctx = context(1280, 720)
        page = ctx.new_page()
        route = f"#/compare/{RUN_A}/{RUN_B}"
        go(page, route)
        snap(page, "compare", route, {}, 1.5)
        ctx.close()
        browser.close()
    return shots


# ---------------------------------------------------------------------------------------------------------------
# The designed scenes: anim-1 ("Same answer. Two scores.") and teaser-1, its first act finished


def diff_spans(a: str, b: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The character spans of a and of b that the other does not share."""
    sa, sb = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            if i2 > i1:
                sa.append((i1, i2))
            if j2 > j1:
                sb.append((j1, j2))
    return sa, sb


def marked_text(
    sh: Sheet, x: float, y: float, s: str, spans: Sequence[tuple[int, int]], *, size: float, weight: int = 600
) -> None:
    """A line with highlighter behind the given character spans."""
    for i, j in spans:
        if j > len(s):
            continue
        x0 = x + text_width(s[:i], size, weight)
        sh.add(rect(x0 - 3, y - size * 0.95, text_width(s[i:j], size, weight) + 6, size * 1.22, rx=6, fill=MARK))
    sh.text(x, y, s, size=size, weight=weight)


def label(sh: Sheet, x: float, y: float, s: str) -> None:
    sh.text(x, y, s.upper(), size=28, weight=600, fill=FAINT)


def verdict_card(
    sh: Sheet, x: float, y: float, w: float, h: float, title: str, fact: Fact, ok: bool | None, *, pop: float = 1.0
) -> None:
    """A score card: its name and, once given, the value with a tick or a cross."""
    if ok is None:
        fill, edge, ink = SURFACE, BORDER, MUTED
    elif ok:
        fill, edge, ink = GREEN_SOFT, GREEN, GREEN_INK
    else:
        fill, edge, ink = RED_SOFT, RED, RED_INK
    cx, cy = x + w / 2, y + h / 2
    with sh.group(transform=f"translate({fmt(cx)} {fmt(cy)}) scale({pop:.3f}) translate({fmt(-cx)} {fmt(-cy)})"):
        sh.add(rect(x, y, w, h, rx=22, fill=fill, stroke=edge, sw=4))
        sh.text(x + 36, y + 56, title, size=34, weight=600, fill=ink)
        if ok is None:
            sh.add(rect(x + 36, y + h - 84, 120, 16, rx=8, fill=BORDER))
        else:
            sh.use(fact)
            sh.text(x + 36, y + h - 30, fact.shown, size=100, weight=800, fill=ink)
            sh.add(badge(x + w - 78, y + h - 70, 42, ok))


def ladder_chips(
    sh: Sheet, x: float, y: float, rungs: Sequence[tuple[str, float]], shown: int, facts: dict[str, Fact]
) -> None:
    """The ladder's rungs, one chip each, up to the first at which the answer matches."""
    for k, (rung, value) in enumerate(rungs[:shown]):
        ok = value >= 1
        name = RUNG_NAMES[rung]
        sh.use(facts[f"rung:{rung}"])
        w = text_width(name, 30, 600) + 92
        sh.add(rect(x, y, w, 58, rx=29, fill=GREEN_SOFT if ok else SURFACE, stroke=GREEN if ok else BORDER, sw=3))
        sh.text(x + 24, y + 40, name, size=30, weight=600, fill=GREEN_INK if ok else MUTED)
        sh.add(tick(x + w - 34, y + 29, 30, GREEN_INK) if ok else cross(x + w - 34, y + 29, 30, RED))
        x += w + 26
        if k < shown - 1:
            sh.add(
                path(
                    f"M {fmt(x - 18)} {fmt(y + 21)} L {fmt(x - 11)} {fmt(y + 29)} L {fmt(x - 18)} {fmt(y + 37)}",
                    stroke=FAINT,
                    sw=3,
                )
            )


def popped(t: int, at: int) -> float:
    return 1.0 + 0.06 * (1 - ease_out((t - at) / 260)) if at <= t < at + 260 else 1.0


T_OFFICIAL, T_CHIPS, T_CHIP_STEP, T_ACT2, T_ACT2_OFFICIAL, T_ACT2_FAIR, T_END, ANIM1_MS = (
    2800,
    3050,
    520,
    6600,
    7000,
    7600,
    9400,
    11400,
)


def story(sc: Showcase, ms: int, *, headline: str = "Same answer. Two scores.", still: bool = False) -> Sheet:
    """anim-1's frame at ms; teaser-1 (still=True) is its first act finished, under its own headline."""
    sh = Sheet()
    ref, ans, plain = sc.item["answers"][0], sc.answer, sc.plain
    ref_ans, ans_spans = diff_spans(ref, ans)
    ref_plain, plain_spans = diff_spans(ref, plain)
    t = T_ACT2 - 1 if still else ms
    act2 = T_ACT2 <= t < T_END
    ending = t >= T_END
    t_fair = T_CHIPS + T_CHIP_STEP * (len(sc.rungs) - 1) + 380

    sh.add(logo(96, 70, 64))
    sh.text(180, 120, "vieval", size=50, weight=800)
    sh.text(1824, 120, headline, size=50, weight=800, anchor="end", max_w=1340)

    u = ease_out(t / 700)
    with sh.group(transform=f"translate({fmt(-40 * (1 - u))} 0)", opacity=u):
        sh.add(rect(96, 196, 760, 570, rx=26, fill="#000000", opacity=0.08))
        sh.add(rect(88, 186, 760, 570, rx=26, fill=SURFACE, stroke=BORDER, sw=3))
        sh.embed(picture("demo-scene-text", int(SHOWCASE[-4:])), 104, 202, 728, 546)

    x0 = 930
    if t >= 300:
        with sh.group(opacity=ease((t - 300) / 300)):
            label(sh, x0, 236, "Question")
            sh.text(x0, 290, sc.item["question"], size=40, weight=600, max_w=890)
    if t >= 800:
        with sh.group(opacity=ease((t - 800) / 300)):
            label(sh, x0, 372, "Reference")
            spans = ref_plain if act2 else (ref_ans if T_OFFICIAL <= t < T_END else [])
            marked_text(sh, x0, 432, ref, spans, size=52)
    if t >= 1400:
        label(sh, x0, 516, "The model's answer")
        shown_answer = plain if act2 else ans
        n = len(shown_answer) if t >= 2500 else max(1, int(len(ans) * (t - 1400) / 1100))
        spans = plain_spans if act2 else (ans_spans if t >= T_OFFICIAL else [])
        sh.add(rect(x0, 538, 894, 84, rx=14, fill="#eef0f3", stroke=BORDER, sw=2))
        marked_text(sh, x0 + 24, 596, shown_answer[:n], spans, size=52)

    cw, ch, cy = 430, 186, 660
    if act2:
        official_ok = False if t >= T_ACT2_OFFICIAL else None
        fair_ok = False if t >= T_ACT2_FAIR else None
        pop_o, pop_f = popped(t, T_ACT2_OFFICIAL), popped(t, T_ACT2_FAIR)
        f_off, f_fair = sc.facts["plain_official"], sc.facts["plain_fair"]
    else:
        official_ok = False if t >= T_OFFICIAL else None
        fair_ok = True if t >= t_fair else None
        pop_o, pop_f = popped(t, T_OFFICIAL), popped(t, t_fair)
        f_off, f_fair = sc.facts["official"], sc.facts["fair"]
    verdict_card(sh, x0, cy, cw, ch, "Official", f_off, official_ok, pop=pop_o)
    verdict_card(sh, x0 + cw + 34, cy, cw, ch, "Fair", f_fair, fair_ok, pop=pop_f)

    if not act2 and t >= T_CHIPS:
        shown = min(len(sc.rungs), 1 + (t - T_CHIPS) // T_CHIP_STEP)
        ladder_chips(sh, x0, 878, sc.rungs, shown, sc.facts)
    if not act2 and t >= t_fair:
        with sh.group(opacity=ease((t - t_fair) / 300)):
            sh.text(x0, 996, "Same word: its tone mark sits on another letter.", size=34, weight=600, fill=MUTED)
    if act2 and t >= T_ACT2_FAIR:
        with sh.group(opacity=ease((t - T_ACT2_FAIR) / 300)):
            sh.text(x0, 918, "No diacritics: still wrong.", size=42, weight=800, fill=RED_INK)
            sh.text(
                x0,
                976,
                "Fair forgives spelling conventions, never missing tone marks.",
                size=30,
                weight=600,
                fill=MUTED,
            )

    sh.use(sc.facts["version"])
    sh.text(96, 824, f"vieval {__version__} on its demo:", size=28, fill=FAINT)
    sh.text(96, 864, "an invented benchmark and a simulated model", size=28, fill=FAINT)

    if ending:
        o = ease((t - T_END) / 450)
        sh.add(rect(0, 0, AW, AH, fill=BG, opacity=o))
        with sh.group(opacity=o):
            w = text_width("vieval", 120, 800) + 150
            sh.add(logo(AW / 2 - w / 2, 352, 120))
            sh.text(AW / 2 - w / 2 + 150, 452, "vieval", size=120, weight=800)
            sh.text(AW / 2, 590, "Official and fair, side by side.", size=56, weight=600, anchor="middle")
            cmd = "python -m vieval demo"
            w = text_width(cmd, 40, 600) + 80
            sh.add(rect(AW / 2 - w / 2, 650, w, 76, rx=38, fill=INK))
            sh.text(AW / 2, 702, cmd, size=40, weight=600, fill=SURFACE, anchor="middle")
    return sh


# ---------------------------------------------------------------------------------------------------------------
# The web app tour: anim-2, and teaser-2, a still of its review page


@dataclass(frozen=True)
class Beat:
    shot: str
    start: int
    end: int
    caption: str


TOUR = (
    Beat("lead", 0, 2600, "One leaderboard: fair and official"),
    Beat("run", 2600, 5400, "Where the points go"),
    Beat("review", 5400, 7600, "A native reader checks"),
    Beat("reviewed", 7600, 8800, "A native reader checks"),
    Beat("compare", 8800, 11800, "A real change, or noise?"),
)
TOUR_MS = TOUR[-1].end
FADE_MS = 280  # the MP4's cross-fades; the GIF cuts, which keeps it small


def pointer(x: float, y: float) -> str:
    return path(
        f"M {fmt(x)} {fmt(y)} L {fmt(x)} {fmt(y + 62)} L {fmt(x + 16)} {fmt(y + 48)} L {fmt(x + 28)} {fmt(y + 74)} "
        f"L {fmt(x + 40)} {fmt(y + 68)} L {fmt(x + 28)} {fmt(y + 43)} L {fmt(x + 48)} {fmt(y + 43)} Z",
        fill=SURFACE,
        stroke=INK,
        sw=4,
    )


def overlay(caption: str, *, cursor: tuple[float, float] | None = None, ripple: float | None = None) -> Sheet:
    sh = Sheet(bg=None)
    w = text_width(caption, 40, 600) + 72
    sh.add(rect(48, AH - 132, w, 84, rx=42, fill=INK, opacity=0.92))
    sh.text(84, AH - 76, caption, size=40, weight=600, fill=SURFACE)
    if cursor:
        x, y = cursor
        if ripple is not None:
            sh.add(
                f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="{fmt(16 + 56 * ripple)}" fill="none" stroke="{GREEN}" '
                f'stroke-width="8" stroke-opacity="{1 - ripple:.3f}"/>'
            )
        sh.add(pointer(x, y))
    return sh


def tour_frame(shots: dict[str, Shot], raster: Raster, ms: int, *, fade: bool) -> Any:
    beat = next((b for b in TOUR if b.start <= ms < b.end), TOUR[-1])
    im = shots[beat.shot].image
    k = TOUR.index(beat)
    if fade and k > 0 and ms - beat.start < FADE_MS:
        im = raster.Image.blend(shots[TOUR[k - 1].shot].image, im, ease((ms - beat.start) / FADE_MS))
    cursor = ripple = None
    bx, by, bw, bh = shots["review"].boxes["right"]
    target = (bx + bw * 0.42, by + bh * 0.55)
    if beat.shot == "review":
        start = (AW * 0.78, AH * 0.86)
        u = ease((ms - beat.start - 500) / 900)
        cursor = (start[0] + (target[0] - start[0]) * u, start[1] + (target[1] - start[1]) * u)
        if ms - beat.start >= 1500:
            ripple = min(1.0, (ms - beat.start - 1500) / 450)
    elif beat.shot == "reviewed":
        cursor = target
    over = raster.image(overlay(beat.caption, cursor=cursor, ripple=ripple).svg(), AW, "RGBA")
    return raster.Image.alpha_composite(im, over).convert("RGB")


def product_shot(shots: dict[str, Shot]) -> Sheet:
    """teaser-2: the review page's card, as the web app shows it, in a browser window under one line."""
    sh = Sheet()
    sh.add(logo(96, 70, 64))
    sh.text(180, 120, "vieval", size=50, weight=800)
    sh.text(1824, 120, "Every answer next to its picture, scored twice", size=50, weight=800, anchor="end", max_w=1340)
    bx, by, bw, bh = shots["review"].boxes["card"]
    crop_x, crop_y = max(0.0, bx - 12), max(0.0, by - 12)
    crop_w, crop_h = min(AW - crop_x, bw + 24), min(AH - crop_y, bh + 24)
    top, bottom, bar = 176, 1000, 56
    scale = min(1728 / crop_w, (bottom - top - bar) / crop_h)
    w, h = crop_w * scale, crop_h * scale
    x = (AW - w) / 2
    sh.add(rect(x + 8, top + 12, w, h + bar, rx=24, fill="#000000", opacity=0.10))
    sh.add(rect(x, top, w, h + bar, rx=24, fill=SURFACE, stroke=BORDER, sw=3))
    for k, c in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        sh.add(circle(x + 34 + 30 * k, top + 28, 9, c))
    buf = io.BytesIO()
    shots["review"].image.convert("RGB").save(buf, format="PNG")
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    sh.add(
        f'<svg x="{fmt(x)}" y="{fmt(top + bar)}" width="{fmt(w)}" height="{fmt(h)}" '
        f'viewBox="{fmt(crop_x)} {fmt(crop_y)} {fmt(crop_w)} {fmt(crop_h)}">'
        f'<image href="data:image/png;base64,{data}" width="{AW}" height="{AH}"/></svg>'
    )
    sh.text(96, 1040, "vieval's web page on its demo: an invented benchmark and a simulated model", size=28, fill=FAINT)
    return sh


# ---------------------------------------------------------------------------------------------------------------
# Checks, provenance and the build


NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")


def assert_public(name: str, sheets: Sequence[Sheet]) -> None:
    for sh in sheets:
        for s in sh.texts:
            m = DENY.search(s)
            if m:
                raise BuildError(f"{name}: {s!r} names {m.group(0)!r}, which no public teaser shows")


def assert_traced(name: str, sheets: Sequence[Sheet], pictures_say: Sequence[str]) -> None:
    """Every number a drawn asset shows is a fact's, or the text an item's own picture shows."""
    for sh in sheets:
        shown = {f.shown for f in sh.facts}
        for s in sh.texts:
            for tok in NUMBER.findall(s):
                if tok not in shown and not any(tok in said for said in pictures_say):
                    raise BuildError(f"{name}: {tok!r} (in {s!r}) is a number no fact accounts for")


def git_commit() -> str:
    """The commit the build ran on; "+changes" when tracked files differ from it (the teasers' own commit, say)."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10, check=False
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout.strip()
    except OSError:
        return "unknown"
    return (head or "unknown") + ("+changes" if dirty else "")


def provenance(sc: Showcase, shots: dict[str, Shot] | None, files: Sequence[str]) -> str:
    doc: dict[str, Any] = {
        "built_by": "docs/teaser/build_teasers.py",
        "vieval": __version__,
        "commit": git_commit(),
        "data": "vieval demo, run by the builder: invented benchmarks and the simulated model's two checkpoints",
        "showcase": {
            "item": SHOWCASE,
            "run": RUN_A,
            "question": sc.item["question"],
            "reference": sc.item["answers"][0],
            "answer": sc.answer,
            "answer_without_diacritics": sc.plain,
            "official": sc.scored["official"],
            "fair": sc.scored["fair"],
            "without_diacritics": {"official": sc.plain_scored["official"], "fair": sc.plain_scored["fair"]},
            "ladder": [{"rung": r, "exact": v} for r, v in sc.rungs],
        },
        "facts": [f.__dict__ for f in sc.facts.values()],
        "pages": {k: v.route for k, v in (shots or {}).items()},
        "files": sorted(files),
    }
    return json.dumps(doc, ensure_ascii=False, indent=1) + "\n"


def story_frames(sc: Showcase, raster: Raster, fps: int, width: int) -> Iterator[tuple[Any, int]]:
    step = 1000 // fps
    for ms in range(0, ANIM1_MS, step):
        yield raster.image(story(sc, ms).svg(), width), step


def check_size(p: Path) -> None:
    limit = GIF_MAX if p.suffix == ".gif" else STILL_MAX
    if p.stat().st_size > limit:
        raise BuildError(f"{p.name}: {p.stat().st_size:,} bytes; a committed {p.suffix} stays under {limit:,}")


def build(args: argparse.Namespace) -> list[Path]:
    written: list[Path] = []
    if args.svg_only:
        out = OUT_LOCAL / "svg"
        out.mkdir(parents=True, exist_ok=True)
        for bench, n in (
            ("demo-scene-text", len(demo.SCENE_TEXT)),
            ("demo-exam", len(demo.EXAM)),
            ("demo-camera", len(demo.CAMERA)),
        ):
            for i in range(n):
                p = out / f"{bench}-{i:04d}.svg"
                p.write_text(picture(bench, i).svg(), encoding="utf-8")
                written.append(p)
        return written
    raster = Raster()
    shots: dict[str, Shot] | None = None
    with tempfile.TemporaryDirectory(prefix="vieval-teaser-") as tmp:
        folder = Path(tmp) / "demo"
        build_demo(folder, raster)
        sc = showcase(folder)
        models = [
            json.loads((folder / "runs" / r / "run.json").read_text(encoding="utf-8")).get("model", "")
            for r in (RUN_A, RUN_B)
        ]
        if any(DENY.search(str(m)) for m in models):
            raise BuildError(f"the demo's runs name {models}")
        if not args.no_browser:
            with serving(folder) as base:
                shots = take_shots(base, raster)

    OUT.mkdir(parents=True, exist_ok=True)
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    pictures_say = [a for _, a in demo.SCENE_TEXT]

    still1 = story(sc, 0, headline="Fair scores for Vietnamese VLMs", still=True)
    keys = {
        f"key{k + 1}": story(sc, ms) for k, ms in enumerate((2200, T_ACT2 - 200, T_ACT2_FAIR + 900, ANIM1_MS - 200))
    }
    assert_public("teaser-1", [still1])
    assert_public("anim-1", list(keys.values()))
    assert_traced("teaser-1", [still1], pictures_say)
    assert_traced("anim-1", list(keys.values()), pictures_say)

    p = OUT / "teaser-1.png"
    raster.png(raster.image(still1.svg(), STILL_W), p)
    written.append(p)
    p = OUT / "anim-1.gif"
    raster.gif(story_frames(sc, raster, GIF_FPS, GIF_W), p)
    written.append(p)
    p = OUT_LOCAL / "anim-1.mp4"
    raster.mp4((im for im, _ in story_frames(sc, raster, MP4_FPS, AW)), p)
    written.append(p)
    for k, sh in keys.items():
        p = OUT_LOCAL / f"anim-1-{k}.png"
        raster.png(raster.image(sh.svg(), GIF_W), p)
        written.append(p)

    if shots:
        still2 = product_shot(shots)
        assert_public("teaser-2", [still2])
        assert_public("anim-2", [overlay(b.caption) for b in TOUR])
        p = OUT / "teaser-2.png"
        raster.png(raster.image(still2.svg(), STILL_W), p)
        written.append(p)
        step = 1000 // GIF_FPS
        resample = raster.Image.Resampling.LANCZOS
        gif = (
            (tour_frame(shots, raster, ms, fade=False).resize((GIF_W, GIF_H), resample), step)
            for ms in range(0, TOUR_MS, step)
        )
        p = OUT / "anim-2.gif"
        raster.gif(gif, p)
        written.append(p)
        p = OUT_LOCAL / "anim-2.mp4"
        raster.mp4((tour_frame(shots, raster, ms, fade=True) for ms in range(0, TOUR_MS, 1000 // MP4_FPS)), p)
        written.append(p)
        for name, shot in shots.items():
            p = OUT_LOCAL / f"page-{name}.png"
            raster.png(shot.image, p)
            written.append(p)

    for p in written:
        if p.parent == OUT:
            check_size(p)
    p = OUT / "provenance.json"
    p.write_text(provenance(sc, shots, [w.name for w in written if w.parent == OUT]), encoding="utf-8")
    written.append(p)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--svg-only", action="store_true", help="write the drawn pictures as SVG only")
    ap.add_argument("--no-browser", action="store_true", help="skip the web pages (teaser-2 and anim-2)")
    args = ap.parse_args(argv)
    try:
        written = build(args)
    except BuildError as e:
        print(f"build_teasers: {e}", file=sys.stderr)
        return 1
    for p in written:
        try:
            shown = p.relative_to(ROOT)
        except ValueError:
            shown = p
        print(f"{shown}  {p.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
