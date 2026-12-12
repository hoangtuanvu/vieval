"""The air gap's bundles: each carries a manifest of its own name, so a data bundle unpacked over a code
bundle keeps both, and `verify <folder>` checks every manifest it finds, and the files no manifest lists in
the folders a manifest covers. Bundles from before (one MANIFEST.json) still verify. Synthetic benchmarks."""

import hashlib
import io
import json
import tarfile
from datetime import datetime, timezone

import pytest

from vieval import bundle
from vieval.cli import main as cli
from vieval.demo import build_demo_benches


@pytest.fixture
def benches(tmp_path):
    return {b.name: b for b in build_demo_benches(tmp_path / "bench")}


def manifests_in(folder):
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("MANIFEST"))


def test_the_readme_air_gap_steps_keep_both_manifests_and_catch_a_changed_file(tmp_path, benches, capsys):
    """README, "Benchmarks": the first bundle (code and data) is extracted with tar, a later data-only bundle
    goes through unpack. The data bundle's manifest used to replace the code bundle's, after which `verify .`
    checked the 6 data files and passed a changed vieval/report.py."""
    code, data = tmp_path / "vieval-bundle.tar.gz", tmp_path / "data-bundle.tar.gz"
    assert cli(["pack", "--bench", str(benches["demo-scene-text"].root), "--out", str(code)]) == 0
    assert cli(["pack", "--no-code", "--bench", str(benches["demo-exam"].root), "--out", str(data)]) == 0
    offline = tmp_path / "data" / "vieval"
    offline.mkdir(parents=True)
    with tarfile.open(code) as tar:  # mkdir -p /data/vieval && tar -xzf vieval-bundle.tar.gz -C /data/vieval
        tar.extractall(offline, filter="data") if hasattr(tarfile, "data_filter") else tar.extractall(offline)
    assert cli(["verify", str(offline)]) == 0
    assert cli(["unpack", str(data), "--to", str(offline)]) == 0
    assert len(manifests_in(offline)) == 2  # one per bundle: nothing overwrote the first
    capsys.readouterr()
    assert cli(["verify", str(offline)]) == 0
    assert "ok" in capsys.readouterr().out
    report = offline / "vieval" / "report.py"
    report.write_text(report.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    assert cli(["verify", str(offline)]) == 1
    assert "changed: vieval/report.py" in capsys.readouterr().out


def test_folder_verify_reports_what_no_manifest_lists_in_the_folders_they_cover(tmp_path, benches):
    out = tmp_path / "b.tar.gz"
    bundle.pack([benches["demo-exam"].root], out)
    folder = tmp_path / "offline"
    assert bundle.unpack(out, folder) == [] and bundle.verify(folder) == []
    (folder / "vieval" / "planted.py").write_text("print('planted')\n", encoding="utf-8")
    (folder / "bench" / "demo-exam" / "extra.jsonl").write_text('{"id": "x"}\n', encoding="utf-8")
    (folder / "bench" / "demo-exam" / "media" / "link.png").symlink_to(folder / "vieval" / "planted.py")
    # Not covered by any manifest, or what the OS leaves: never reported. (Python's cache is checked against
    # its sources: test_bytecode_is_checked_against_its_source_not_skipped.)
    (folder / "bench" / "own-set").mkdir()
    (folder / "bench" / "own-set" / "test.jsonl").write_text("{}\n", encoding="utf-8")
    (folder / "notes.txt").write_text("ours\n", encoding="utf-8")
    (folder / "vieval" / ".DS_Store").write_bytes(b"\x00")  # what macOS leaves; nothing imports it
    problems = bundle.verify(folder)
    assert sorted(problems) == [
        "not in the manifest: bench/demo-exam/extra.jsonl",
        "not in the manifest: bench/demo-exam/media/link.png",
        "not in the manifest: vieval/planted.py",
    ]


def legacy(src, dst):
    """A bundle as a development build before 0.1.0 packed it: the same members, the manifest named MANIFEST.json."""
    with tarfile.open(src) as tin, tarfile.open(dst, "w:gz") as tout:
        for m in tin.getmembers():
            data = tin.extractfile(m).read()
            if bundle.MANIFEST_NAME.fullmatch(m.name):
                m = tarfile.TarInfo(bundle.MANIFEST)
                m.size = len(data)
            tout.addfile(m, io.BytesIO(data))


def test_bundles_with_one_manifest_json_still_verify(tmp_path, benches):
    new = tmp_path / "new.tar.gz"
    bundle.pack([benches["demo-camera"].root], new)
    old = tmp_path / "old.tar.gz"
    legacy(new, old)
    with tarfile.open(old) as tar:
        assert bundle.MANIFEST in tar.getnames()
    assert bundle.verify(old) == [] and bundle.unpack(old, tmp_path / "x") == []
    assert manifests_in(tmp_path / "x") == ["MANIFEST.json"] and bundle.verify(tmp_path / "x") == []
    (tmp_path / "x" / "vieval" / "planted.py").write_text("x = 1\n", encoding="utf-8")
    assert bundle.verify(tmp_path / "x") == ["not in the manifest: vieval/planted.py"]


def test_a_later_bundle_of_the_same_benchmark_supersedes_the_earlier_ones_files(tmp_path, benches, monkeypatch):
    """Each folder a manifest covers is checked against the newest manifest covering it: a benchmark sent again
    verifies against its new manifest, and a file only the old one listed is reported."""
    exam = benches["demo-exam"].root
    times = iter([datetime(2026, 12, 1, tzinfo=timezone.utc), datetime(2026, 12, 8, tzinfo=timezone.utc)])
    monkeypatch.setattr(bundle, "_now", lambda: next(times))
    (exam / "dev.jsonl").write_text((exam / "test.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    first = tmp_path / "week1.tar.gz"
    bundle.pack([exam], first, include_code=False)
    (exam / "dev.jsonl").unlink()
    (exam / "test.jsonl").write_text((exam / "test.jsonl").read_text(encoding="utf-8") * 2, encoding="utf-8")
    second = tmp_path / "week2.tar.gz"
    bundle.pack([exam], second, include_code=False)
    folder = tmp_path / "offline"
    assert bundle.unpack(first, folder) == [] and bundle.unpack(second, folder) == []
    assert len(manifests_in(folder)) == 2
    assert bundle.verify(folder) == ["not in the manifest: bench/demo-exam/dev.jsonl"]  # week 1's, gone in week 2
    (folder / "bench" / "demo-exam" / "dev.jsonl").unlink()
    assert bundle.verify(folder) == []


def test_a_bundle_with_two_manifests_or_none_is_refused(tmp_path, benches):
    out = tmp_path / "b.tar.gz"
    bundle.pack([benches["demo-exam"].root], out, include_code=False)
    two = tmp_path / "two.tar.gz"
    with tarfile.open(out) as tin, tarfile.open(two, "w:gz") as tout:
        for m in tin.getmembers():
            tout.addfile(m, tin.extractfile(m))
        blob = json.dumps({"files": {}}).encode()
        info = tarfile.TarInfo("MANIFEST-20270101T000000Z-00000000.json")
        info.size = len(blob)
        tout.addfile(info, io.BytesIO(blob))
    assert any("two manifests" in p for p in bundle.verify(two))
    assert bundle.unpack(two, tmp_path / "x") and not (tmp_path / "x").exists()
    none = tmp_path / "none.tar.gz"
    with tarfile.open(none, "w:gz") as tar:
        info = tarfile.TarInfo("bench/a/test.jsonl")
        tar.addfile(info, io.BytesIO(b""))
    assert any("no manifest" in p for p in bundle.verify(none))
    empty = tmp_path / "empty"
    empty.mkdir()
    assert any("no manifest" in p for p in bundle.verify(empty))


# --- from the security review of this branch ------------------------------------------------------


def unpacked(tmp_path, benches):
    out = tmp_path / "b.tar.gz"
    bundle.pack([benches["demo-exam"].root], out)
    folder = tmp_path / "offline"
    assert bundle.unpack(out, folder) == []
    return folder


def test_bytecode_is_checked_against_its_source_not_skipped(tmp_path, benches):
    """Python runs a cached .pyc in place of its source when the header says so, and an unchecked-hash .pyc
    whatever the source holds: verify compares each cached file with a fresh compile of the listed source.
    The bytecode Python writes when it runs the folder's own code passes."""
    import py_compile
    import subprocess
    import sys

    folder = unpacked(tmp_path, benches)
    done = subprocess.run(
        [sys.executable, "-c", "import vieval.cli, vieval.web, vieval.report"],
        cwd=folder,
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
    )
    assert done.returncode == 0 and list((folder / "vieval" / "__pycache__").glob("*.pyc"))
    assert bundle.verify(folder) == []  # the cache Python wrote from the verified sources
    evil = tmp_path / "evil.py"
    evil.write_text("print('not vieval')\n", encoding="utf-8")
    target = folder / "vieval" / "__pycache__" / f"data.{sys.implementation.cache_tag}.pyc"
    py_compile.compile(str(evil), cfile=str(target), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    other = folder / "vieval" / "__pycache__" / "data.cpython-299.pyc"
    other.write_bytes(target.read_bytes())
    (folder / "vieval" / "stray.pyc").write_bytes(target.read_bytes())  # sourceless: importable as vieval.stray
    (folder / "vieval" / "__pycache__" / "nosuch.cpython-312.pyc").write_bytes(b"x")
    problems = bundle.verify(folder)
    assert f"bytecode that does not match its source: vieval/__pycache__/{target.name}" in problems
    assert any("another Python" in p and "data.cpython-299.pyc" in p for p in problems)
    assert "not in the manifest: vieval/stray.pyc" in problems
    assert "not in the manifest: vieval/__pycache__/nosuch.cpython-312.pyc" in problems


def test_a_link_in_place_of_a_bundles_folder_or_file_fails(tmp_path, benches):
    folder = unpacked(tmp_path, benches)
    real = tmp_path / "elsewhere"
    (folder / "bench" / "demo-exam").rename(real)
    (folder / "bench" / "demo-exam").symlink_to(real, target_is_directory=True)
    (real / "extra.py").write_text("x = 1\n", encoding="utf-8")
    problems = bundle.verify(folder)
    assert problems and all("link" in p for p in problems if "demo-exam" in p), problems
    assert any(p == "a link where the bundle has a folder: bench/demo-exam" for p in problems)


def test_a_bundle_carrying_bytecode_is_refused(tmp_path, benches):
    out = tmp_path / "b.tar.gz"
    manifest = bundle.pack([benches["demo-exam"].root], out, include_code=False)
    files = dict(manifest["files"])
    blob = b"\x00" * 16
    files["vieval/__pycache__/data.cpython-312.pyc"] = {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": 16}
    hostile = tmp_path / "hostile.tar.gz"
    with tarfile.open(out) as tin, tarfile.open(hostile, "w:gz") as tout:
        for m in tin.getmembers():
            if bundle.MANIFEST_NAME.fullmatch(m.name):
                continue
            tout.addfile(m, tin.extractfile(m))
        for name, data in (("vieval/__pycache__/data.cpython-312.pyc", blob),):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tout.addfile(info, io.BytesIO(data))
        text = json.dumps({"created": "2026-12-10T00:00:00+00:00", "files": files}).encode()
        info = tarfile.TarInfo(bundle.MANIFEST)
        info.size = len(text)
        tout.addfile(info, io.BytesIO(text))
    problems = bundle.verify(hostile)
    assert any("bytecode" in p for p in problems)
    assert bundle.unpack(hostile, tmp_path / "x") and not (tmp_path / "x").exists()


def test_an_unreadable_bundle_is_one_line_not_a_traceback(tmp_path, benches, capsys):
    good = tmp_path / "good.tar.gz"
    bundle.pack([benches["demo-exam"].root], good, include_code=False)
    text = tmp_path / "text.tar.gz"
    text.write_text("not a bundle\n", encoding="utf-8")
    cut = tmp_path / "cut.tar.gz"
    cut.write_bytes(good.read_bytes()[: good.stat().st_size // 2])  # a copy cut short: the usual air-gap fault
    deep = tmp_path / "deep.tar.gz"
    with tarfile.open(deep, "w:gz") as tar:
        blob = b"[" * 200_000
        info = tarfile.TarInfo(bundle.MANIFEST)
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
    for path in (text, cut, deep):
        assert bundle.verify(path), path
        assert cli(["verify", str(path)]) == 1
        assert cli(["unpack", str(path), "--to", str(tmp_path / "x")]) == 1
        captured = capsys.readouterr()
        assert "Traceback" not in captured.err + captured.out
    assert not (tmp_path / "x").exists()
    folder = unpacked(tmp_path, benches)
    name = next(folder.glob("MANIFEST-*.json"))
    manifest = json.loads(name.read_text(encoding="utf-8"))
    manifest["files"]["bench/demo-exam/" + "x" * 300] = {"sha256": "0" * 64, "bytes": 1}
    name.write_text(json.dumps(manifest), encoding="utf-8")
    assert any("x" * 50 in p for p in bundle.verify(folder))  # reported, not a crash


def test_unpack_refuses_a_destination_with_a_link_on_the_way(tmp_path, benches):
    """The data filter stops a write through a link, but only after vieval/ was written: unpack checks first."""
    out = tmp_path / "b.tar.gz"
    bundle.pack([benches["demo-exam"].root], out)
    dest = tmp_path / "dest"
    (dest / "bench").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (dest / "bench" / "demo-exam").symlink_to(elsewhere, target_is_directory=True)
    problems = bundle.unpack(out, dest)
    assert problems and "link" in problems[0]
    assert not (dest / "vieval").exists() and not list(elsewhere.iterdir())


def test_a_bundle_listing_nothing_or_holding_links_is_not_a_vieval_bundle(tmp_path, benches):
    empty = tmp_path / "empty.tar.gz"
    with tarfile.open(empty, "w:gz") as tar:
        blob = json.dumps({"created": "2026-12-10T00:00:00+00:00", "files": {}}).encode()
        info = tarfile.TarInfo(bundle.MANIFEST)
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))
    assert any("lists no files" in p for p in bundle.verify(empty))
    out = tmp_path / "b.tar.gz"
    bundle.pack([benches["demo-exam"].root], out, include_code=False)
    linked = tmp_path / "linked.tar.gz"
    with tarfile.open(out) as tin, tarfile.open(linked, "w:gz") as tout:
        for m in tin.getmembers():
            tout.addfile(m, tin.extractfile(m))
        link = tarfile.TarInfo("bench/demo-exam/media/passwd")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tout.addfile(link)
    assert "not a regular file: bench/demo-exam/media/passwd" in bundle.verify(linked)


def test_pack_writes_its_bundle_whole_or_not_at_all(tmp_path, benches, monkeypatch):
    out = tmp_path / "b.tar.gz"
    real, seen = bundle._add, []

    def fail_third(tar, path, arc):
        seen.append(arc)
        if len(seen) == 3:
            raise OSError("the source shrank")
        return real(tar, path, arc)

    monkeypatch.setattr(bundle, "_add", fail_third)
    with pytest.raises(OSError):
        bundle.pack([benches["demo-exam"].root], out)
    assert not out.exists() and not list(tmp_path.glob(".*.tmp"))


def test_pack_takes_a_benchmark_kept_under_a_folder_named_like_a_cache(tmp_path):
    benches = build_demo_benches(tmp_path / "__pycache__" / "bench")  # the name of a folder above it
    out = tmp_path / "b.tar.gz"
    manifest = bundle.pack([benches[1].root], out, include_code=False)
    assert any(k.startswith("bench/demo-exam/") for k in manifest["files"])


def test_a_file_directly_in_bench_covers_itself_only(tmp_path, benches):
    """A crafted manifest entry bench/<file> must not make verify walk every benchmark in bench/."""
    folder = unpacked(tmp_path, benches)
    (folder / "bench" / "notes.txt").write_text("x\n", encoding="utf-8")
    name = next(folder.glob("MANIFEST-*.json"))
    manifest = json.loads(name.read_text(encoding="utf-8"))
    manifest["files"]["bench/notes.txt"] = {"sha256": hashlib.sha256(b"x\n").hexdigest(), "bytes": 2}
    name.write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "bench" / "own-set").mkdir()
    (folder / "bench" / "own-set" / "test.jsonl").write_text("{}\n", encoding="utf-8")
    assert bundle.verify(folder) == []
