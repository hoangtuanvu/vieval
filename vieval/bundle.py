"""Carry the tool and its benchmarks across an air gap in one file, with a checksum per file.

On the connected side, ``pack`` writes one .tar.gz: this package's code, the benchmark folders and a
manifest (SHA-256 and size of every file) named for this bundle, ``MANIFEST-<created>-<id>.json``, so
bundles unpacked into one folder keep each its own. On the offline side, ``unpack`` checks every file
before it extracts anything, and ``verify`` re-checks a folder later against every manifest in it: the
files each lists, and any file no manifest lists inside the folders a manifest covers (``vieval/``,
``bench/<name>/``, ``wheels/``), each folder against the newest manifest covering it. A bundle from a
development build before 0.1.0 has one ``MANIFEST.json``, which is read the same way. Python 3.10+ is all the offline side
needs: the tool runs on the standard library. Standard library only.

Every file is hashed and copied in chunks (a 2 GB clip never sits in memory), and the hashed bytes
are the stored bytes: ``pack`` hashes what tarfile reads as it copies. ``verify`` reads a bundle twice:
once to list its members and read the manifest where it lies (``pack`` writes it last), once to hash
the files in archive order, so a gzip stream is rewound once; it checks a member's size against the
manifest before it hashes it. ``unpack`` also checks that the destination has the space the manifest
declares.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import marshal
import os
import re
import shutil
import sys
import tarfile
import unicodedata
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from . import __version__
from .data import CARD, CardError, load_benchmark, sha256

MANIFEST = "MANIFEST.json"  # the manifest's one name before 0.1.0: still read
UNREADABLE = (tarfile.TarError, EOFError, zlib.error, OSError, RecursionError)  # a bundle cut short, not a gzip...
PYC = re.compile(r"(?P<stem>[^./]+)\.(?P<tag>[^./]+?)(?:\.opt-(?P<opt>[12]))?\.pyc")  # __pycache__/<stem>.<tag>.pyc
MANIFEST_NAME = re.compile(r"MANIFEST(-[A-Za-z0-9._-]{1,100})?\.json")  # at a bundle's root: MANIFEST-<id>.json
CHUNK = 1 << 20  # bytes hashed or copied at a time
MAX_MANIFEST = 64 << 20  # a manifest larger than this is not one pack wrote
_SKIP = {"__pycache__", ".DS_Store", ".pytest_cache"}


def _files(root: Path, arc_root: str):
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)  # what is skipped is judged inside the folder, never by the folders above it
        if p.is_file() and not (_SKIP & set(rel.parts)) and p.suffix != ".pyc":
            yield p, f"{arc_root}/{rel.as_posix()}"


def _stream_digest(f) -> str:
    """The SHA-256 of a file object's remaining bytes, read a chunk at a time."""
    h = hashlib.sha256()
    for block in iter(lambda: f.read(CHUNK), b""):
        h.update(block)
    return h.hexdigest()


class _Hashing:
    """A file object that hashes what is read from it: tarfile reads a member's bytes from it as it
    copies them, so the digest is of the bytes stored, whatever happens to the file meanwhile."""

    def __init__(self, f):
        self.f, self.h = f, hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        data = self.f.read(size)
        self.h.update(data)
        return data


def _add(tar: tarfile.TarFile, path: Path, arc: str) -> dict:
    st = path.stat()
    info = tarfile.TarInfo(arc)  # a regular file even when the source is a symlink
    info.size, info.mtime, info.mode = st.st_size, int(st.st_mtime), 0o644
    with open(path, "rb") as f:
        reader = _Hashing(f)
        tar.addfile(info, reader)  # copies info.size bytes in chunks; a file that shrank raises
    return {"sha256": reader.h.hexdigest(), "bytes": st.st_size}


WHEEL = re.compile(r"vieval-(?P<version>[^-]+)-py3-none-any\.whl")


def check_wheel(path) -> Path:
    """``path`` if it is this version's wheel (``vieval-<version>-py3-none-any.whl``, a zip), else ValueError."""
    path = Path(path)
    m = WHEEL.fullmatch(path.name)
    if not m:
        raise ValueError(f"--wheel {path}: not vieval's wheel (vieval-{__version__}-py3-none-any.whl)")
    if m.group("version") != __version__:
        raise ValueError(
            f"--wheel {path}: vieval {m.group('version')}, and this code is vieval {__version__}: "
            f"build the wheel from this commit (uv build)"
        )
    if not path.is_file():
        raise ValueError(f"--wheel {path}: no such file")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"--wheel {path}: not a zip file")
    return path


def bench_folders(paths) -> list[Path]:
    """The benchmark folders ``pack --bench`` names. Each path is a benchmark folder (it holds
    benchmark.json) or a folder of them, whose every subfolder holding a benchmark.json is taken, as
    ``serve --bench`` takes it. A missing path, a file, a folder holding no benchmark, and two folders
    of one name (their files would land in one bench/<name>/) are refused: ValueError, nothing packed."""
    out: list[Path] = []
    for p in map(Path, paths):
        if not p.exists():
            raise ValueError(f"--bench {p}: no such folder")
        if not p.is_dir():
            raise ValueError(f"--bench {p}: a file, not a benchmark folder")
        if (p / CARD).is_file():
            out.append(p)
            continue
        inside = sorted(c for c in p.iterdir() if c.is_dir() and (c / CARD).is_file())
        if not inside:
            raise ValueError(
                f"--bench {p}: no benchmark.json in it or in any folder inside it: give a benchmark folder "
                f"or a folder of them"
            )
        out += inside
    seen: dict[str, Path] = {}
    for d in out:
        if d.name in seen and seen[d.name].resolve() != d.resolve():
            raise ValueError(f"--bench {seen[d.name]} and {d}: two benchmark folders named {d.name!r}")
        seen[d.name] = d
        _splits_inside(d)
    return list({d.name: d for d in out}.values())


def _splits_inside(folder: Path) -> None:
    """Refuse (ValueError) a benchmark whose card places a split outside its folder: the bundle carries the folder
    only, so that split would not cross, and every reader on the other side refuses it anyway (Benchmark.split_file).
    A card pack cannot read is carried as it is: `check` reports it on either side."""
    try:
        bench = load_benchmark(folder)
        splits = bench.splits()
    except (CardError, OSError):
        return
    for split in splits:
        try:
            bench.split_file(split)
        except CardError as e:
            raise ValueError(f"--bench {folder}: {e}; the bundle would not carry it") from None
        except (TypeError, AttributeError):  # splits the card does not name right: `check` says how
            return


def _folded(names) -> list[tuple[str, str]]:
    """Pairs of names that differ only in letter case or Unicode form ("A.png" and "a.png", "ảnh" composed and
    decomposed): one file on a file system that folds them (macOS's and Windows' by default), so unpacking there
    would keep one and lose the other."""
    first: dict[str, str] = {}
    pairs = []
    for name in sorted(set(names)):
        key = unicodedata.normalize("NFC", name).casefold()
        if key in first:
            pairs.append((first[key], name))
        else:
            first[key] = name
    return pairs


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def manifest_name(manifest: dict, when: datetime) -> str:
    """The name of a bundle's own manifest: ``MANIFEST-<created, UTC>-<8 hex of its file list>.json``, so a
    data bundle unpacked beside a code bundle (or last month's data) keeps each manifest."""
    digest = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode("utf-8")).hexdigest()
    return f"MANIFEST-{when.strftime('%Y%m%dT%H%M%SZ')}-{digest[:8]}.json"


def pack(bench_dirs, out, include_code: bool = True, wheel=None) -> dict:
    """Write ``out`` (.tar.gz) with the benchmark folders under bench/ (``bench_folders``: a folder of
    them packs each one), the code under vieval/ and, given one, vieval's built wheel under wheels/
    (``pip install --no-index`` on the other side). Every argument is checked before anything is
    written (ValueError)."""
    out = Path(out)
    if out.is_dir():  # else the whole bundle is written aside before the rename into a folder fails
        raise ValueError(f"--out {out} is a folder: give the bundle's file name, e.g. {out / 'vieval-bundle.tar.gz'}")
    entries: list[tuple[Path, str]] = []
    if wheel is not None:
        wheel = check_wheel(wheel)
        entries.append((wheel, f"wheels/{wheel.name}"))
    benches = bench_folders(bench_dirs)
    if include_code:
        entries += list(_files(Path(__file__).resolve().parent, "vieval"))
    for d in benches:
        entries += list(_files(d, f"bench/{d.name}"))
    if out.exists() and any(path.name == out.name and os.path.samefile(path, out) for path, _ in entries):
        raise ValueError(f"--out {out} is one of the files it packs: the bundle would replace it; give another name")
    clash = _folded(arc for _, arc in entries)
    if clash:
        a, b = clash[0]
        raise ValueError(
            f"{a} and {b} differ only in case or Unicode form: unpacked on macOS or Windows, one would replace the "
            f"other. Rename one; nothing was packed"
        )
    when = _now()
    manifest: dict[str, Any] = {"created": when.isoformat(), "vieval": __version__, "files": {}}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")  # written aside, renamed in whole: never a partial bundle
    try:
        with tarfile.open(tmp, "w:gz") as tar:
            for path, arc in entries:
                manifest["files"][arc] = _add(tar, path, arc)
            blob = json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8")
            info = tarfile.TarInfo(manifest_name(manifest, when))
            info.size = len(blob)
            tar.addfile(info, io.BytesIO(blob))
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return manifest


def _read(tar: tarfile.TarFile, member: tarfile.TarInfo) -> bytes:
    f = tar.extractfile(member)
    if f is None:  # not a regular file: the callers pass regular files only
        raise ValueError(f"{member.name} is not a regular file")
    return f.read()


def _safe(name: str) -> bool:
    p = PurePosixPath(name)
    # One spelling per path, as pack writes it: "a/./b", "./a/b" or "a//b" is another name for a/b, which would
    # slip past the check for a member given twice and overwrite the listed file on extraction.
    one_way = str(p) == name and bool(p.parts)
    return (
        one_way
        and not p.is_absolute()
        and ".." not in p.parts
        and "\\" not in name
        and not (len(name) > 1 and name[1] == ":")
    )


def _files_of(manifest) -> dict | None:
    """A manifest's files, or None when it is not one pack writes (pack never writes one that lists nothing)."""
    files = manifest.get("files") if isinstance(manifest, dict) else None
    ok = isinstance(files, dict) and files and all(isinstance(v, dict) for v in files.values())
    return files if ok else None


def _bytecode(name: str) -> bool:
    """Python's compiled code: a bundle carries sources only, so a manifest or a member naming one is not pack's."""
    parts = PurePosixPath(name).parts
    return "__pycache__" in parts or name.endswith((".pyc", ".pyo"))


def _link_in(folder: Path, arc: str) -> str | None:
    """The first part of ``arc`` under ``folder`` that is a symbolic link (folder-relative), or None: a link
    where a bundle has a file or a folder can bring in files from anywhere."""
    p = folder
    for part in PurePosixPath(arc).parts:
        p = p / part
        if p.is_symlink():
            return p.relative_to(folder).as_posix()
    return None


def _bytecode_problem(folder: Path, pyc: Path, listed: set) -> str | None:
    """A cached .pyc in a covered folder, checked against the listed source it caches: Python runs it in place
    of the source when its header says so (an unchecked hash: whatever the source holds), so it must compile
    from that source. The code is compared, not the bytes (the file name inside may be another path)."""
    rel = pyc.relative_to(folder).as_posix()
    m = PYC.fullmatch(pyc.name)
    if m is None:
        return f"not in the manifest: {rel}"
    source = pyc.parent.parent / f"{m.group('stem')}.py"
    if source.relative_to(folder).as_posix() not in listed:
        return f"not in the manifest: {rel}"
    if m.group("tag") != sys.implementation.cache_tag:
        return (
            f"bytecode for another Python ({m.group('tag')}), which this one cannot check: {rel}; remove the "
            f"__pycache__ folders, or verify with that Python"
        )
    try:
        data = pyc.read_bytes()
        if data[:4] != importlib.util.MAGIC_NUMBER:
            raise ValueError("not this Python's bytecode")
        # Never run, only compared with what the source compiles to; a crafted file can at worst fail the check.
        cached = marshal.loads(data[16:])  # noqa: S302
        fresh = compile(source.read_bytes(), str(source), "exec", dont_inherit=True, optimize=int(m.group("opt") or 0))
    except (OSError, ValueError, EOFError, TypeError, SyntaxError, RecursionError):
        return f"unreadable bytecode: {rel}"
    return None if cached == fresh else f"bytecode that does not match its source: {rel}"


def _unit(arc: str) -> str:
    """The folder a manifest entry belongs to, which the manifest then covers: ``bench/<name>`` for a
    benchmark's files, else the top folder (``vieval``, ``wheels``). A file right inside bench/ (pack never
    writes one) covers itself only, never every benchmark beside it."""
    parts = arc.split("/")
    if parts[0] == "bench":
        return "/".join(parts[:2]) if len(parts) > 2 else arc
    return parts[0]


def _folder_manifests(path: Path) -> tuple[list[tuple[str, str, dict]], list[str]]:
    """Every manifest at the folder's root, as (name, created, files), oldest first, and the problems of
    those that are not one."""
    found, problems = [], []
    for p in sorted(path.iterdir()):
        if not (MANIFEST_NAME.fullmatch(p.name) and p.is_file()):
            continue
        if p.stat().st_size > MAX_MANIFEST:
            problems.append(f"{p.name} is larger than {MAX_MANIFEST} bytes: not a vieval manifest")
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            obj = None
        files = _files_of(obj)
        if obj is None or files is None:
            problems.append(f"{p.name} lists no files: not a vieval manifest")
            continue
        found.append((p.name, str(obj.get("created") or ""), files))
    return sorted(found, key=lambda m: (m[1], m[0])), problems


NEVER_RUN = {".DS_Store", ".pytest_cache"}  # what an OS or a test runner leaves, and nothing imports


def _unlisted(path: Path, unit: str, listed: set, links: frozenset | set = frozenset()) -> list[str]:
    """The files (and links) inside a covered folder that its manifest does not list. Python's own cache
    (__pycache__) is checked against the sources it caches (``_bytecode_problem``), never skipped: Python runs
    it in their place. Only what nothing imports is left alone (.DS_Store, .pytest_cache)."""
    root = path / unit
    if not root.is_dir() or root.is_symlink():
        return []  # a link where a folder belongs: _verify_folder reports it
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in NEVER_RUN or (Path(dirpath) / d).is_symlink()]
        for name in sorted(dirnames + filenames):
            p = Path(dirpath) / name
            if name in NEVER_RUN and not p.is_symlink():
                continue
            if p.is_dir() and not p.is_symlink():
                continue  # walked into: its files count, not the folder
            rel = p.relative_to(path).as_posix()
            if p.is_symlink():
                out += [] if rel in links else [f"not in the manifest: {rel}"]  # a listed one is reported as a link
            elif p.parent.name == "__pycache__" and p.suffix == ".pyc":
                why = _bytecode_problem(path, p, listed)
                out += [why] if why else []
            elif rel not in listed:
                out.append(f"not in the manifest: {rel}")
    return out


def _verify_folder(path: Path) -> list[str]:
    """An unpacked folder against every manifest in it. Each folder a manifest covers (``_unit``) is
    checked against the newest manifest covering it (a later bundle of a benchmark supersedes an
    earlier one): every file it lists, and every file inside that it does not list."""
    manifests, problems = _folder_manifests(path)
    if not manifests and not problems:
        return [f"no manifest (MANIFEST-*.json or {MANIFEST}) in {path}: not an unpacked vieval bundle"]
    owner: dict[str, str] = {}
    for name, _, files in manifests:  # oldest first: the newest manifest covering a folder owns it
        for arc in files:
            owner[_unit(arc)] = name
    listed: dict[str, set] = {}
    links = set()
    for name, _, files in manifests:
        for arc, info in files.items():
            if not _safe(arc):
                problems.append(f"unsafe path: {arc}")
                continue
            if owner[_unit(arc)] != name:
                continue  # a newer bundle carried this folder again
            listed.setdefault(_unit(arc), set()).add(arc)
            if _bytecode(arc):
                problems.append(f"bytecode in a manifest: {arc} (a bundle carries sources only)")
                continue
            try:
                link = _link_in(path, arc)
                if link:
                    links.add(link)
                    continue
                f = path / arc
                if not f.is_file():
                    problems.append(f"missing: {arc}")
                elif f.stat().st_size != info.get("bytes") or sha256(f) != info.get("sha256"):
                    problems.append(f"changed: {arc}")  # a size that differs is a change found without reading
            except (OSError, ValueError) as e:  # a name too long for this file system, a NUL in it...
                problems.append(f"unreadable: {arc} ({type(e).__name__})")
    every = {a for arcs in listed.values() for a in arcs}
    for link in sorted(links):
        kind = "folder" if any(a.startswith(link + "/") for a in every) else "file"
        problems.append(f"a link where the bundle has a {kind}: {link}")
    for unit, arcs in sorted(listed.items()):
        if not any(unit == link or unit.startswith(link + "/") for link in links):
            problems += _unlisted(path, unit, arcs, links)
    return problems


def _check(path: Path) -> tuple[list[str], dict]:
    """A bundle's problems and its manifest's files; an unreadable bundle (cut short, not a gzip, a manifest
    nested too deep) is one problem, never a traceback."""
    try:
        return _check_members(path)
    except UNREADABLE as e:
        return [f"unreadable bundle: {path.name} ({type(e).__name__}: {str(e)[:120]})"], {}


def _check_members(path: Path) -> tuple[list[str], dict]:
    """One pass lists the members and reads the manifest where it lies; a second hashes the files in
    archive order (one rewind of a gzip stream). A member whose size differs from the manifest is never
    hashed. Bytecode, which pack never carries, is refused."""
    problems: list[str] = []
    with tarfile.open(path, "r:gz") as tar:
        members: list[tarfile.TarInfo] = []
        names: dict[str, int] = {}
        manifest_member, raw, others = None, None, set()
        for m in tar:  # forward only: the manifest is read at its own position
            if m.isdir():
                continue
            if not m.isfile():  # pack writes regular files only: a link or a device here is not its
                problems.append(f"not a regular file: {m.name}")
                continue
            members.append(m)
            names[m.name] = names.get(m.name, 0) + 1
            if not MANIFEST_NAME.fullmatch(m.name):
                continue
            if manifest_member is None:
                manifest_member = m
                if m.size <= MAX_MANIFEST:
                    raw = _read(tar, m)
            elif m.name != manifest_member.name:
                others.add(m.name)
        if manifest_member is None:
            return [f"no manifest (MANIFEST-*.json or {MANIFEST}) in it: not a vieval bundle"], {}
        if others:
            return [f"two manifests ({manifest_member.name}, {min(others)}): a vieval bundle has one"], {}
        if manifest_member.size > MAX_MANIFEST or raw is None:
            return [f"{manifest_member.name} is larger than {MAX_MANIFEST} bytes: not a vieval bundle"], {}
        try:
            files = _files_of(json.loads(raw.decode("utf-8")))
        except (UnicodeDecodeError, ValueError, RecursionError):
            files = None
        if files is None:
            return [f"{manifest_member.name} lists no files: not a vieval bundle"], {}
        problems += [f"appears twice: {name}" for name, n in names.items() if n > 1]
        problems += [
            f"differs from {a} only in case or Unicode form (one file on macOS or Windows): {b}"
            for a, b in _folded(names)
        ]
        problems += [
            f"bytecode: {n} (a bundle carries sources only)" for n in sorted(set(names) | set(files)) if _bytecode(n)
        ]
        for m in members:
            if not _safe(m.name):
                problems.append(f"unsafe path: {m.name}")
                continue
            if m.name == manifest_member.name or names[m.name] > 1:
                continue
            info = files.get(m.name)
            if info is None:
                problems.append(f"not in the manifest: {m.name}")
            elif m.size != info.get("bytes"):
                problems.append(f"size differs: {m.name} ({m.size} bytes; the manifest says {info.get('bytes')})")
            else:
                f = tar.extractfile(m)
                if f is None or _stream_digest(f) != info.get("sha256"):
                    problems.append(f"changed: {m.name}")
        problems += [f"missing: {arc}" for arc in files if arc not in names]
    return problems, files


def verify(path) -> list[str]:
    """Problems with a bundle (.tar.gz): missing, extra, duplicated, unsafe, resized or changed files, and
    bytecode. For an unpacked folder, against every manifest in it: missing, unsafe or changed files, links
    in place of a bundle's files or folders, and files no manifest lists inside the folders a manifest
    covers (other files may live next to those folders), Python's bytecode cache checked against its sources."""
    path = Path(path)
    if path.is_dir():
        return _verify_folder(path)
    return _check(path)[0]


def _in_the_way(folder: Path, arc: str) -> str | None:
    """What in ``folder`` stands where the bundle writes ``arc``: a file where one of its folders goes, or a folder
    where the file goes (links: _link_in); None when the way is clear."""
    p, parts = folder, PurePosixPath(arc).parts
    for i, part in enumerate(parts):
        p = p / part
        if i < len(parts) - 1 and p.exists() and not p.is_dir():
            return f"{p} is a file where the bundle needs a folder"
        if i == len(parts) - 1 and p.is_dir():
            return f"{p} is a folder where the bundle writes a file"
    return None


def _existing(path: Path) -> Path:
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


PART_WAY = "stopped part-way: "  # begins the one problem of an unpack that wrote some files before it failed


def unpack(bundle, dest) -> list[str]:
    """Check the bundle, then extract it into ``dest``. Nothing is written if a check fails, if ``dest``
    has less free space than the manifest declares, if a link stands where a file would go (Python's
    data filter would stop the write through it, but only after the files before it were written), or a
    file where a folder goes, or a folder where a file goes (extracting would stop there too). A write
    that fails once extracting began (a full disk, a file that cannot be replaced) is one problem beginning
    with PART_WAY: the files before it are written."""
    problems, files = _check(Path(bundle))
    if problems:
        return problems
    dest = Path(dest)
    need = sum(int(info.get("bytes") or 0) for info in files.values())
    free = shutil.disk_usage(_existing(dest.resolve())).free
    if need > free:
        return [f"{dest} has {free:,} bytes free and the bundle holds {need:,}: nothing extracted"]
    links = sorted({link for arc in files if (link := _link_in(dest, arc))})
    if links:
        return [f"{dest / links[0]} is a link where the bundle writes: nothing extracted"]
    blocked = sorted({why for arc in files if (why := _in_the_way(dest, arc))})
    if blocked:  # extracting would write every file before it, then stop
        return [f"{blocked[0]}: nothing extracted"]
    dest.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(bundle, "r:gz") as tar:
            members = [m for m in tar.getmembers() if m.isfile() and _safe(m.name)]
            if hasattr(tarfile, "data_filter"):
                tar.extractall(dest, members=members, filter="data")
            else:  # a Python without extraction filters: the members were checked above (_safe, regular files)
                tar.extractall(dest, members=members)  # noqa: S202
    except UNREADABLE as e:  # the bundle changed since it was checked, or the disk said no: files are written
        return [
            f"{PART_WAY}extracting {Path(bundle).name} failed ({type(e).__name__}: {str(e)[:160]}): {dest} holds "
            f"the files written before it, the last perhaps in part; fix this and unpack again"
        ]
    return []
