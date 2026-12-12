"""Memory stays bounded: base64 media above a cap are refused before anything is sent (the clip would sit in
memory several times over, per worker); bundles are hashed and copied in chunks, and unpack checks sizes
before it hashes; the web app's cache is an LRU bounded in bytes, not in entries. Synthetic data only."""

import io
import json
import tarfile
import threading
import time
import tracemalloc

import pytest

from vieval import bundle, sim, web
from vieval.cli import build_parser
from vieval.cli import main as cli
from vieval.data import write_benchmark
from vieval.run import Endpoint, RunStopped, media_part, run_benchmarks

QUIET = dict(progress=lambda *_: None)
MB = 1 << 20


def clip_bench(root, size):
    """A video benchmark of two items whose clips are ``size`` bytes (sparse: no disk is used)."""
    (root / "media").mkdir(parents=True)
    for name in ("a.mp4", "b.mp4"):
        with open(root / "media" / name, "wb") as f:
            f.truncate(size)
    items = [
        {
            "id": f"clips/{i}",
            "task": "yes_no",
            "question": f"Có xe {i} không?",
            "video": f"media/{n}",
            "answers": ["Có"],
        }
        for i, n in enumerate(("a.mp4", "b.mp4"))
    ]
    return write_benchmark(root, {"name": "clips", "title": "Clips (invented)"}, {"test": items})


def test_base64_media_over_the_cap_are_refused_before_anything_is_sent(tmp_path, capsys):
    bench = clip_bench(tmp_path / "clips", 2 * MB)
    model = sim.SimModel([bench], seed=1)
    srv = sim.start(model)
    try:
        ep = Endpoint(url=sim.url(srv), model=sim.MODEL_ID, video_mode="base64", max_base64=1 * MB)
        with pytest.raises(RunStopped, match=r"2 items.*--max-base64-mb.*file.*http"):
            run_benchmarks([bench], ep, tmp_path / "run", lang="vi", **QUIET)
        assert srv.bodies == [] and not (tmp_path / "run" / "run.json").exists()
        common = [
            "run",
            "--server",
            sim.url(srv),
            "--model",
            sim.MODEL_ID,
            "--bench",
            str(bench.root),
            "--video-mode",
            "base64",
        ]
        assert cli([*common, "--out", str(tmp_path / "cli"), "--max-base64-mb", "1"]) == 2
        assert "--video-mode file" in capsys.readouterr().err and srv.bodies == []
        assert cli([*common, "--out", str(tmp_path / "raised"), "--max-base64-mb", "3"]) == 0  # a raised cap
        assert len(srv.bodies) == 2
        ok = Endpoint(url=sim.url(srv), model=sim.MODEL_ID, video_mode="file", max_base64=1 * MB)
        assert run_benchmarks([bench], ok, tmp_path / "by-path", lang="vi", **QUIET).status == "complete"
    finally:
        srv.shutdown()
        srv.server_close()
    clip = bench.root / "media" / "a.mp4"
    with pytest.raises(ValueError, match="over the 1 MB cap"):
        media_part(clip, "video", "base64", max_base64=1 * MB)
    assert media_part(clip, "video", "file", max_base64=1)["video_url"]["url"].startswith("file://")
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["run", "--server", "http://h/v1", "--bench", "b", "--out", "o", "--max-base64-mb", "0"]
        )
    assert (
        web.App(tmp_path / "runs", max_base64=5 * MB).target({"server": "http://127.0.0.1:9/v1"}).max_base64 == 5 * MB
    )


def big_bench(tmp_path, size=24 * MB):
    root = tmp_path / "big"
    (root / "media").mkdir(parents=True)
    with open(root / "media" / "clip.mp4", "wb") as f:
        f.write(b"\0" * size)
    write_benchmark(
        root,
        {"name": "big"},
        {"test": [{"id": "big/0", "task": "short", "question": "?", "video": "media/clip.mp4", "answers": ["x"]}]},
    )
    return root


def peak(fn, *args, **kwargs):
    """The most memory Python held while ``fn`` ran (tracemalloc), and its result."""
    tracemalloc.start()
    try:
        result = fn(*args, **kwargs)
        return tracemalloc.get_traced_memory()[1], result
    finally:
        tracemalloc.stop()


def test_bundles_are_hashed_and_copied_in_chunks(tmp_path):
    root = big_bench(tmp_path)
    out = tmp_path / "b.tar.gz"
    used, manifest = peak(bundle.pack, [root], out, include_code=False)
    assert used < 8 * MB and manifest["files"]["bench/big/media/clip.mp4"]["bytes"] == 24 * MB
    used, problems = peak(bundle.verify, out)
    assert used < 8 * MB and problems == []
    used, problems = peak(bundle.unpack, out, tmp_path / "into")
    assert used < 8 * MB and problems == []
    used, problems = peak(bundle.verify, tmp_path / "into")
    assert used < 8 * MB and problems == []


def forge(path, members, manifest_files):
    """A bundle written by hand: (name, bytes) members, then a manifest that says what it is told."""
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        blob = json.dumps({"vieval": "test", "files": manifest_files}).encode()
        info = tarfile.TarInfo(bundle.MANIFEST)
        info.size = len(blob)
        tar.addfile(info, io.BytesIO(blob))


def test_unpack_checks_sizes_before_it_hashes_and_space_before_it_writes(tmp_path, monkeypatch):
    real = bundle._stream_digest
    hashed = []
    monkeypatch.setattr(bundle, "_stream_digest", lambda f: hashed.append(1) or real(f))
    big = b"x" * (1 << 16)
    forge(tmp_path / "sized.tar.gz", [("bench/s/a.bin", big)], {"bench/s/a.bin": {"sha256": "0" * 64, "bytes": 10}})
    problems = bundle.unpack(tmp_path / "sized.tar.gz", tmp_path / "out1")
    assert problems == [f"size differs: bench/s/a.bin ({len(big)} bytes; the manifest says 10)"] and hashed == []
    assert not (tmp_path / "out1").exists()

    digest = bundle._stream_digest(io.BytesIO(b"ok"))
    files = {"bench/s/a.bin": {"sha256": digest, "bytes": 2}}
    forge(tmp_path / "twice.tar.gz", [("bench/s/a.bin", b"ok"), ("bench/s/a.bin", b"no")], files)
    assert "appears twice: bench/s/a.bin" in bundle.verify(tmp_path / "twice.tar.gz")

    forge(tmp_path / "fine.tar.gz", [("bench/s/a.bin", b"ok")], files)
    monkeypatch.setattr(bundle.shutil, "disk_usage", lambda p: type("U", (), {"free": 1})())
    problems = bundle.unpack(tmp_path / "fine.tar.gz", tmp_path / "out2")
    assert len(problems) == 1 and "free" in problems[0] and not (tmp_path / "out2" / "bench").exists()

    monkeypatch.setattr(bundle, "MAX_MANIFEST", 8)
    assert bundle.verify(tmp_path / "fine.tar.gz") == [f"{bundle.MANIFEST} is larger than 8 bytes: not a vieval bundle"]


def test_the_cache_is_an_lru_bounded_in_bytes():
    cache = web.Cache(max_bytes=1_000_000)
    value = {k: "x" * 300_000 for k in "abcde"}
    for k in "abc":
        assert cache.get(k, [], lambda k=k: value[k]) is value[k]
    assert cache.get("a", [], lambda: pytest.fail("a is cached")) is value["a"]  # a is now the latest used
    cache.get("d", [], lambda: value["d"])
    assert set(cache.keys()) == {"a", "c", "d"} and cache.stats()["bytes"] <= 1_000_000  # b went first
    huge = "y" * 2_000_000
    assert cache.get("huge", [], lambda: huge) is huge and "huge" not in cache.keys()  # larger than the budget
    cache.forget("a")
    assert set(cache.keys()) == {"c", "d"} and 600_000 <= cache.stats()["bytes"] < 700_000


def test_size_estimates_track_what_rows_really_hold_and_stay_cheap():
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    rows = [
        {
            "id": f"x/{i}",
            "question": f"Câu hỏi {i}: biển số của xe màu trắng là gì?",
            "answers": [f"{i}A-123.45"],
            "meta": {"camera": f"cam-{i % 7}", "event": "sidewalk"},  # one string shared by every row
            "_hay": f"{i} " * 120,
        }
        for i in range(20_000)
    ]
    held = tracemalloc.get_traced_memory()[0] - before
    tracemalloc.stop()
    started = time.perf_counter()
    size = web.approx_size(rows)
    assert 0.6 * held < size < 1.6 * held and time.perf_counter() - started < 2  # milliseconds, on a quiet machine
    ref = web.Cache(max_bytes=10)  # a shared, registry-owned object counts once and shallowly
    assert web.approx_size([{"_ref": ref}] * 1000) < 200_000


def test_the_web_cache_budget_is_a_serve_flag(tmp_path):
    app = web.App(tmp_path / "runs", cache_mb=3)
    assert app.cache.max_bytes == 3 * MB
    assert build_parser().parse_args(["serve", "--runs", "r", "--cache-mb", "64"]).cache_mb == 64
    assert build_parser().parse_args(["serve", "--runs", "r", "--max-base64-mb", "8"]).max_base64_mb == 8
    with pytest.raises(SystemExit):
        build_parser().parse_args(["serve", "--runs", "r", "--cache-mb", "0"])


def test_concurrent_gets_keep_the_byte_count_right():
    cache = web.Cache(max_bytes=400_000)

    def worker(n):
        for i in range(200):
            key = (n, i % 7)
            cache.get(key, [], lambda: "z" * 50_000)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stats = cache.stats()
    assert stats["bytes"] <= 400_000 and stats["bytes"] == sum(cache.sizes())


class Counting:
    """A model server that answers "Có" after a short pause and counts the requests it holds at once."""

    def __init__(self, pause=0.15):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        state = self
        self.now = self.most = 0
        self.lock = threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with state.lock:
                    state.now += 1
                    state.most = max(state.most, state.now)
                time.sleep(pause)
                with state.lock:
                    state.now -= 1
                data = json.dumps({"choices": [{"message": {"content": "Có"}, "finish_reason": "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def picture_bench(root, size, n=6):
    (root / "media").mkdir(parents=True)
    for i in range(n):
        (root / "media" / f"{i}.png").write_bytes(b"\x89PNG" + b"\0" * (size - 4))
    items = [
        {
            "id": f"pics/{i}",
            "task": "yes_no",
            "question": f"Có xe {i} không?",
            "image": f"media/{i}.png",
            "answers": ["Có"],
        }
        for i in range(n)
    ]
    return write_benchmark(root, {"name": "pics"}, {"test": items})


def test_base64_media_in_flight_stay_within_one_budget_whatever_the_workers(tmp_path, monkeypatch):
    """From a review: the cap is per file, and workers and jobs multiply it. The process holds at most
    INFLIGHT.limit bytes of base64 media in requests at once; a request alone above it still goes."""
    from vieval import run as runmod

    monkeypatch.setattr(runmod.INFLIGHT, "limit", 3 * MB)
    model = Counting()
    try:
        big = picture_bench(tmp_path / "big", 2 * MB)
        ep = Endpoint(url=model.url, model="m", so_style="none", max_base64=8 * MB)
        assert run_benchmarks([big], ep, tmp_path / "r1", lang="vi", workers=4, **QUIET).status == "complete"
        assert model.most == 1  # two 2 MB pictures would hold 4 MB: one at a time
        model.most = 0
        small = picture_bench(tmp_path / "small", 64 * 1024)
        assert run_benchmarks([small], ep, tmp_path / "r2", lang="vi", workers=4, **QUIET).status == "complete"
        assert model.most > 1  # small ones go together
        model.most = 0
        huge = picture_bench(tmp_path / "huge", 4 * MB, n=2)  # each alone above the budget: still sent, alone
        assert run_benchmarks([huge], ep, tmp_path / "r3", lang="vi", workers=2, **QUIET).status == "complete"
        assert model.most == 1 and runmod.INFLIGHT.used == 0
    finally:
        model.close()
    stop = threading.Event()
    held = runmod.INFLIGHT.take(3 * MB)
    try:
        threading.Timer(0.3, stop.set).start()
        started = time.perf_counter()
        with pytest.raises(runmod.Stopped):
            runmod.INFLIGHT.take(1 * MB, stop)  # waiting for room ends when the run stops
        assert time.perf_counter() - started < 2
    finally:
        runmod.INFLIGHT.give(held)


def test_verify_rewinds_a_gzip_stream_once(tmp_path, monkeypatch):
    import gzip

    root = big_bench(tmp_path, size=MB)
    out = tmp_path / "b.tar.gz"
    bundle.pack([root], out, include_code=False)
    rewinds = []
    real = gzip.GzipFile.seek

    def seek(self, offset, whence=0):
        before = real(self, 0, 1)  # GzipFile.tell() is itself seek(0, 1)
        position = real(self, offset, whence)
        if position < before:
            rewinds.append((before, position))
        return position

    monkeypatch.setattr(gzip.GzipFile, "seek", seek)
    assert bundle.verify(out) == []
    assert len(rewinds) <= 1, rewinds  # one pass lists and reads the manifest, one hashes in order
