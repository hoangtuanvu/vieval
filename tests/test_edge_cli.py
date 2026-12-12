"""Edge cases of the command line, the run-folder files, the bundles and the release check: each once ended in
a traceback, a wrong exit code or a silently wrong result. Every bad argument is one line and exit 2 (README,
"Exit codes"). Synthetic data only; servers on ephemeral ports, or on a port nothing listens on."""

import json
import os
import socket

import pytest

from vieval import fsio, sim
from vieval.cli import main as cli
from vieval.demo import build_demo_benches
from vieval.run import Endpoint, run_benchmarks
from vieval.score import score_run

QUIET = dict(progress=lambda *_: None)


def closed_port() -> int:
    """A port on 127.0.0.1 that nothing listens on (bound, then released)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def one_line(err: str) -> str:
    lines = [line for line in err.splitlines() if line.strip()]
    assert len(lines) == 1 and "Traceback" not in err, err
    return lines[0]


@pytest.fixture
def bench(tmp_path):
    return build_demo_benches(tmp_path / "bench")[1]  # demo-exam: choice items, one image each


@pytest.fixture
def scored(tmp_path, bench):
    """A scored run folder of the simulated model."""
    srv = sim.start(sim.SimModel([bench]))
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv)), tmp_path / "runs" / "ok", lang="vi", **QUIET)
    finally:
        srv.shutdown()
        srv.server_close()
    score_run(tmp_path / "runs" / "ok")
    return tmp_path / "runs" / "ok"


# --- the run-folder lock: a damaged lock file is refused, and --break-lock clears it -----------------------


def lock_naming(pid, **extra) -> bytes:
    return json.dumps(
        {"host": socket.gethostname(), "pid": pid, "started": "x", "command": "vieval run", **extra}
    ).encode()


@pytest.mark.parametrize(
    "content",
    [
        b"\xff\xfe\xfa",  # not UTF-8
        b"[" * 100_000,  # JSON nested deeper than the parser goes
        lock_naming(2**31),  # a pid no process can have on this machine
        lock_naming(2**70),
    ],
    ids=["not-utf8", "too-deep", "pid-2**31", "pid-2**70"],
)
def test_a_damaged_lock_file_is_refused_in_one_line_and_break_lock_clears_it(scored, capsys, content):
    """Each of these stopped `score` with a traceback (UnicodeDecodeError, RecursionError, OverflowError from
    os.kill), and the first two stopped `score --break-lock` too: the operator had no way out but rm."""
    (scored / fsio.LOCK).write_bytes(content)
    assert cli(["score", str(scored)]) == 2
    assert "--break-lock" in one_line(capsys.readouterr().err)
    assert cli(["score", str(scored), "--break-lock"]) == 0
    assert "breaking the lock" in capsys.readouterr().err and not (scored / fsio.LOCK).exists()


def test_a_lock_naming_this_pid_with_a_nonce_that_is_not_a_string_is_stale(tmp_path, capsys):
    """A container restarts its server under the same pid: a lock naming this pid that this process did not take
    is stale. A nonce that is not a string (a damaged file) raised TypeError (unhashable) instead."""
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / fsio.LOCK).write_bytes(lock_naming(os.getpid(), nonce=["not", "a", "string"]))
    with fsio.run_lock(folder, "vieval score"):
        assert json.loads((folder / fsio.LOCK).read_text(encoding="utf-8"))["command"] == "vieval score"
    assert "taking over" in capsys.readouterr().err and not (folder / fsio.LOCK).exists()


def test_a_folder_where_the_lock_file_goes_is_refused_saying_to_remove_it(scored, capsys):
    """A folder at the lock's name was "a lock file that cannot be read ...: pass --break-lock", and --break-lock
    then stopped on it ("Operation not permitted"): it removes a lock file, never a folder. The refusal says what
    is there and to remove it, with --break-lock too, and the folder is left as it is."""
    lock = scored / fsio.LOCK
    lock.mkdir()
    for argv in (["score", str(scored)], ["score", str(scored), "--break-lock"]):
        assert cli(argv) == 2, argv
        line = one_line(capsys.readouterr().err)
        assert str(lock) in line and "folder" in line and "remove it" in line, argv
        assert "pass --break-lock" not in line, argv
    assert lock.is_dir()
    lock.rmdir()
    assert cli(["score", str(scored)]) == 0


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on this system")
def test_a_lock_that_is_a_pipe_is_never_read(scored):
    """A named pipe at the lock's name blocked score for good, with --break-lock too, and so would the web page's
    list of runs, which asks each folder who holds it: reading a pipe waits for a writer. It is no lock file:
    refused in one line, and --break-lock removes it. (A process of its own, so a regression fails, never hangs.)"""
    import subprocess
    import sys
    from pathlib import Path

    os.mkfifo(scored / fsio.LOCK)

    def score(*extra):
        argv = [sys.executable, "-m", "vieval", "score", str(scored), *extra]
        return subprocess.run(argv, capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1], timeout=60)

    refused = score()
    assert refused.returncode == 2 and "--break-lock" in one_line(refused.stderr)
    assert score("--break-lock").returncode == 0
    assert not (scored / fsio.LOCK).exists()


# --- a run folder's JSON files: damaged ones are refused in one line, never a traceback -----------------------


@pytest.mark.parametrize("name", ["run.json", "metrics.json"])
@pytest.mark.parametrize(
    "content",
    [b'{"model": ', b"", b"\xff\xfe", b"[" * 100_000, b"[1, 2]"],
    ids=["cut-short", "empty", "not-utf8", "too-deep", "not-an-object"],
)
def test_a_damaged_run_or_metrics_file_is_refused_in_one_line(scored, capsys, name, content):
    """A run.json or metrics.json cut short, emptied, not UTF-8, nested too deep or holding no object stopped
    report, card, compare, review and score with a traceback (JSONDecodeError, UnicodeDecodeError,
    RecursionError, TypeError). It is refused like a file from a newer vieval: one line naming it, exit 2."""
    (scored / name).write_bytes(content)
    commands = [["report", str(scored)], ["card", str(scored)], ["compare", str(scored), str(scored)]]
    commands.append(["review", str(scored), "--out", str(scored.parent / "review.csv")])
    if name == "run.json":
        commands.append(["score", str(scored)])  # score writes metrics.json anew from the answers: never stuck on it
    for argv in commands:
        assert cli(argv) == 2, argv
        assert str(scored / name) in one_line(capsys.readouterr().err), argv
    assert not (scored.parent / "review.csv").exists()


# --- arguments: a value no run can use is refused before anything starts -----------------------------------


@pytest.mark.parametrize("port", ["70000", "65536", "-1", "99999999999999999999"])
def test_a_port_out_of_range_is_a_bad_argument_for_serve_and_health(tmp_path, capsys, port):
    """serve --port 70000 (or -1) made the runs folder, then bind() raised OverflowError: a traceback, exit 1.
    health probed such a port and said the server's name does not resolve. Both now refuse the argument."""
    from vieval.cli import build_parser

    for argv in (["serve", "--runs", str(tmp_path / "runs"), "--port", port], ["health", "--port", port]):
        with pytest.raises(SystemExit) as e:
            cli(argv)
        assert e.value.code == 2, argv
        err = capsys.readouterr().err
        assert "--port" in err and "Traceback" not in err
    assert not (tmp_path / "runs").exists()
    for port in ("0", "65535"):  # 0: serve picks a free port (the tests use it)
        assert build_parser().parse_args(["serve", "--runs", "r", "--port", port]).port == int(port)


@pytest.mark.parametrize(
    "body",
    ["{nope", "[1, 2]", "5", "null", '"text"', '{"x": NaN}', '{"x": -Infinity}', '{"x": 1e400}'],
)
def test_extra_body_must_be_a_json_object(tmp_path, bench, capsys, body):
    """--extra-body '{nope' stopped run and doctor with a JSONDecodeError traceback. A list, a number or null was
    taken, then every request failed to build: each item a failed call, and exit 3 for a configuration problem.
    NaN, Infinity and a number too large for a float (read as infinity) are no JSON, though Python's parser takes
    them: every request body would carry them as NaN or Infinity, which a strict server refuses."""
    out = tmp_path / "run"
    server = f"http://127.0.0.1:{closed_port()}/v1"
    for argv in (
        ["run", "--server", server, "--model", "m", "--bench", str(bench.root), "--out", str(out), "--retries", "0"],
        ["doctor", "--server", server, "--model", "m", "--retries", "0"],
    ):
        with pytest.raises(SystemExit) as e:
            cli([*argv, "--extra-body", body])
        assert e.value.code == 2, argv
        err = capsys.readouterr().err
        assert "--extra-body" in err and "Traceback" not in err
    assert not out.exists()


def test_extra_body_as_an_object_reaches_the_endpoint():
    from vieval.cli import _endpoint, build_parser

    a = build_parser().parse_args(["doctor", "--server", "http://127.0.0.1:9/v1", "--extra-body", '{"top_k": 20}'])
    assert _endpoint(a).extra == {"top_k": 20}


@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf"])
def test_a_timeout_no_request_can_use_is_refused(tmp_path, bench, capsys, timeout):
    """--timeout 0, -1, nan or inf was taken, then every request failed at once: each item a failed call and exit
    3 (incomplete) for a configuration problem, and doctor answered NO to every check."""
    out = tmp_path / "run"
    server = f"http://127.0.0.1:{closed_port()}/v1"
    for argv in (
        ["run", "--server", server, "--model", "m", "--bench", str(bench.root), "--out", str(out), "--retries", "0"],
        ["doctor", "--server", server, "--model", "m", "--retries", "0"],
    ):
        with pytest.raises(SystemExit) as e:
            cli([*argv, "--timeout", timeout])
        assert e.value.code == 2, argv
        assert "--timeout" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["run", "--limit", "0"],  # was every item: 0 read as no limit
        ["run", "--limit", "-2"],  # was every item but two: items[:-2]
        ["run", "--max-consecutive-failures", "0"],
        ["review", "--n", "0"],  # wrote a sheet of no answers
        ["review", "--n", "-1"],  # wrote all but the last answers of each benchmark
        ["power", "--n", "0"],  # printed nan
        ["power", "--n", "-5"],
        ["prepare", "mtvqa-vi", "--limit", "-1"],  # anns[:-1], or range(-1): no rows
    ],
)
def test_a_count_below_one_is_refused(tmp_path, bench, scored, capsys, argv):
    server = f"http://127.0.0.1:{closed_port()}/v1"
    full = {
        "run": ["run", "--server", server, "--model", "m", "--bench", str(bench.root), "--out", str(tmp_path / "r")],
        "review": ["review", str(scored), "--out", str(tmp_path / "review.csv")],
        "power": ["power"],
        "prepare": ["prepare", "--out", str(tmp_path / "prepared")],
    }[argv[0]] + argv[1:]
    with pytest.raises(SystemExit) as e:
        cli([*full, "--retries", "0"] if argv[0] == "run" else full)
    assert e.value.code == 2
    assert argv[-2] in capsys.readouterr().err
    assert not any((tmp_path / name).exists() for name in ("r", "review.csv", "prepared"))


@pytest.mark.parametrize("lang", ["VI", "vn", "Vi", "fr"])
def test_a_prompt_language_no_benchmark_has_prompts_in_is_refused(tmp_path, bench, capsys, lang):
    """`run --lang VI` (or vn) asked every item with vieval's English prompts (PROMPTS.get falls back to English)
    while run.json recorded the language as given: a Vietnamese evaluation run in English, silently."""
    out = tmp_path / "run"
    server = f"http://127.0.0.1:{closed_port()}/v1"
    argv = ["run", "--server", server, "--model", "m", "--bench", str(bench.root), "--out", str(out), "--lang", lang]
    assert cli([*argv, "--retries", "0"]) == 2
    line = one_line(capsys.readouterr().err)
    assert f"--lang {lang}" in line and bench.name in line
    assert not out.exists()


def test_a_language_the_benchmarks_card_has_prompts_in_is_taken(tmp_path, bench):
    """A card's "prompts" may add a language (README, "Benchmarks"): such a run is not refused."""
    from vieval.data import TASKS, load_benchmark

    card = json.loads((bench.root / "benchmark.json").read_text(encoding="utf-8"))
    card["prompts"] = {"th": {task: "{question}\n(ตอบสั้นๆ)" for task in TASKS}}
    (bench.root / "benchmark.json").write_text(json.dumps(card, ensure_ascii=False), encoding="utf-8")
    srv = sim.start(sim.SimModel([load_benchmark(bench.root)]))
    try:
        argv = [
            "run",
            "--server",
            sim.url(srv),
            "--bench",
            str(bench.root),
            "--out",
            str(tmp_path / "th"),
            "--lang",
            "th",
        ]
        assert cli(argv) == 0
    finally:
        srv.shutdown()
        srv.server_close()
    assert json.loads((tmp_path / "th" / "run.json").read_text(encoding="utf-8"))["lang"] == "th"


@pytest.fixture
def mixed(tmp_path):
    """A benchmark of one image item and one clip item (synthetic), both files in place."""
    from vieval.data import write_benchmark
    from vieval.run import solid_png

    root = tmp_path / "mixed"
    (root / "media").mkdir(parents=True)
    (root / "media" / "0001.png").write_bytes(solid_png())
    (root / "media" / "0002.mp4").write_bytes(b"a clip's bytes")  # --video-mode file sends its path alone
    items = [
        {"id": "mixed/test/0001", "task": "short", "question": "Màu gì?", "image": "media/0001.png", "answers": ["x"]},
        {"id": "mixed/test/0002", "task": "short", "question": "Có gì?", "video": "media/0002.mp4", "answers": ["y"]},
    ]
    return write_benchmark(root, {"name": "mixed", "lang": "vi", "metrics": ["exact"]}, {"test": items})


@pytest.mark.parametrize("kind", ["image", "video"])
def test_http_media_without_a_base_address_is_refused(tmp_path, mixed, capsys, kind):
    """`run --image-mode http` (or --video-mode) without --media-base-url was taken: each request carrying such
    media failed as it was built ("http media needs --media-base-url"), each a failed call, and the run exited 3
    for a configuration problem. doctor --video sends its clip the same way: it is refused too."""
    out = tmp_path / "run"
    server = f"http://127.0.0.1:{closed_port()}/v1"
    argvs = [["run", "--server", server, "--model", "m", "--bench", str(mixed.root), "--out", str(out)]]
    if kind == "video":
        argvs.append(["doctor", "--server", server, "--model", "m", "--video", str(mixed.root / "media/0002.mp4")])
    for argv in argvs:
        assert cli([*argv, "--retries", "0", f"--{kind}-mode", "http"]) == 2, argv
        line = one_line(capsys.readouterr().err)
        assert f"--{kind}-mode http" in line and "--media-base-url" in line
    assert not out.exists()


def test_an_http_mode_for_media_never_sent_needs_no_base_address(tmp_path, bench, mixed):
    """doctor sends its own red square in base64 whatever --image-mode says, and a clip only with --video; a run
    sends a kind of media only for the items it asks that carry one. An http mode for media never sent needs no
    --media-base-url: it was refused all the same (exit 2), where it used to work."""
    (picked,) = mixed.items(limit=1)  # the --limit 1 subset: one item, an image's or a clip's
    sent, unsent = ("image", "video") if picked.get("image") else ("video", "image")
    srv = sim.start(sim.SimModel([bench, mixed]))
    try:
        url = sim.url(srv)
        for mode in ("--image-mode", "--video-mode"):
            assert cli(["doctor", "--server", url, mode, "http"]) == 0, mode
        run = ["run", "--server", url, "--model", sim.MODEL_ID]
        assert cli([*run, "--bench", str(bench.root), "--out", str(tmp_path / "exam"), "--video-mode", "http"]) == 0
        one = [*run, "--bench", str(mixed.root), "--limit", "1"]
        assert cli([*one, "--out", str(tmp_path / "unsent"), f"--{unsent}-mode", "http"]) == 0
        assert cli([*one, "--out", str(tmp_path / "sent"), f"--{sent}-mode", "http"]) == 2
    finally:
        srv.shutdown()
        srv.server_close()
    assert not (tmp_path / "sent").exists()


def test_a_benchmark_given_twice_is_asked_once(tmp_path, bench):
    """`run --bench b --bench b` asked every item twice and scored the benchmark twice: metrics.json listed it
    twice, and the report showed two rows of one benchmark."""
    out = tmp_path / "run"
    srv = sim.start(sim.SimModel([bench]))
    try:
        twice = ["--bench", str(bench.root), "--bench", str(bench.root) + os.sep]
        assert cli(["run", "--server", sim.url(srv), "--model", sim.MODEL_ID, *twice, "--out", str(out)]) == 0
    finally:
        srv.shutdown()
        srv.server_close()
    assert len(srv.bodies) == len(bench.items())
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert [b["benchmark"] for b in metrics["benchmarks"]] == [bench.name]


def test_two_benchmark_folders_of_one_name_are_refused(tmp_path, bench, capsys):
    """Answers are kept by benchmark name: two folders of one name in a run would mix their answers."""
    import shutil

    other = tmp_path / "elsewhere" / bench.root.name
    shutil.copytree(bench.root, other)
    out = tmp_path / "run"
    server = f"http://127.0.0.1:{closed_port()}/v1"
    argv = ["run", "--server", server, "--model", "m", "--bench", str(bench.root), "--bench", str(other)]
    assert cli([*argv, "--out", str(out), "--retries", "0"]) == 2
    line = one_line(capsys.readouterr().err)
    assert repr(bench.name) in line and str(other) in line
    assert not out.exists()


# --- pack and export-gym: an --out they cannot write is one line, and nothing is written ---------------------


def test_pack_refuses_an_out_that_is_a_folder_or_one_of_its_files(tmp_path, bench, capsys):
    """`pack --out <a folder>` wrote the whole bundle aside, then os.replace raised IsADirectoryError: a traceback
    after the work was done. `pack --out <a file it packs>` replaced that file, a benchmark's own, with the bundle."""
    folder = tmp_path / "bundles"
    folder.mkdir()
    test_jsonl = bench.root / "test.jsonl"
    before = test_jsonl.read_bytes()
    for out, words in ((folder, "is a folder"), (test_jsonl, "one of the files")):
        assert cli(["pack", "--bench", str(bench.root), "--out", str(out)]) == 2
        line = one_line(capsys.readouterr().err)
        assert f"--out {out}" in line and words in line
    assert test_jsonl.read_bytes() == before
    assert not [p.name for p in (tmp_path, folder, bench.root) for p in p.iterdir() if p.name.endswith(".tmp")]


@pytest.mark.parametrize("how", ["read-only", "occupied"])
@pytest.mark.parametrize("command", ["pack", "export-gym"])
def test_an_out_whose_temporary_file_cannot_be_made_is_one_line(tmp_path, bench, capsys, how, command):
    """pack and export-gym write a temporary file next to --out, then rename it into place. A folder they could
    not write in (read-only) failed on that file, which no argument names exactly: a traceback, exit 1."""
    if how == "read-only" and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("permissions do not stop this user")
    folder = tmp_path / "out"
    folder.mkdir()
    out = folder / ("b.tar.gz" if command == "pack" else "rows.jsonl")
    if how == "occupied":  # a folder where the temporary file goes: the same failure, whoever runs the test
        tmp = f".{out.name}.{os.getpid()}.tmp" if command == "pack" else f"{out.name}.tmp"
        (folder / tmp).mkdir()
    else:
        folder.chmod(0o555)
    try:
        assert cli([command, "--bench", str(bench.root), "--out", str(out)]) == 2
    finally:
        folder.chmod(0o755)
    assert str(folder) in one_line(capsys.readouterr().err)
    assert not out.exists()


def test_only_the_temporary_files_written_beside_an_out_count_as_that_argument(tmp_path):
    """names_an_argument took any file next to --out whose name ended in .tmp and held --out's name: with
    `pack --out <dir>/a`, an error about an unrelated <dir>/data.tmp was said as a bad argument (exit 2), never
    as the fault it is, with its traceback. Only the spellings vieval writes next to a file count: .<name>.<id>.tmp
    (an atomic write, pack's bundle) and <name>.tmp (export-gym's rows)."""
    from vieval.cli import build_parser, names_an_argument

    a = build_parser().parse_args(["pack", "--bench", str(tmp_path / "bench"), "--out", str(tmp_path / "a")])

    def about(name: str):
        return names_an_argument(PermissionError(13, "Permission denied", str(tmp_path / name)), a)

    for name in ("a", f".a.{os.getpid()}.tmp", ".a.0123456789ab.tmp", "a.tmp"):
        assert about(name) == str(tmp_path / name), name
    for name in ("data.tmp", ".data.1.tmp", ".ab.1.tmp", ".a.tmp", "ba.tmp", ".a.x-y.tmp", ".a.1.tmp.x"):
        assert about(name) is None, name


# --- verify, unpack and check: what a crafted bundle or benchmark holds reaches the terminal escaped -------


def with_member(src, dst, name: str, data: bytes, listed: bool = False):
    """A copy of the bundle ``src`` with one more member, ``name``; ``listed`` adds it to the manifest with its own
    hash, as a crafted bundle would. Names that are not UTF-8 are written as their bytes (surrogateescape)."""
    import hashlib
    import io
    import tarfile

    from vieval import bundle

    with tarfile.open(src) as tin, tarfile.open(dst, "w:gz", errors="surrogateescape") as tout:
        manifest = None
        for m in tin.getmembers():
            blob = tin.extractfile(m).read()
            if bundle.MANIFEST_NAME.fullmatch(m.name):
                manifest = (m.name, json.loads(blob))
                continue
            tout.addfile(m, io.BytesIO(blob))
        info = tarfile.TarInfo(name)
        info.size = len(data)
        tout.addfile(info, io.BytesIO(data))
        name_of, obj = manifest
        if listed:
            obj["files"][name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        blob = json.dumps(obj).encode("utf-8")
        info = tarfile.TarInfo(name_of)
        info.size = len(blob)
        tout.addfile(info, io.BytesIO(blob))
    return dst


RAW = ("\x1b", "\r", "\udcff")  # what must never reach the terminal as it is


@pytest.mark.parametrize(
    "name", ["bench/demo-exam/\x1b[2J\x1b[31mred\rok: every file matches.txt", "bench/demo-exam/bad\udcff.txt"]
)
def test_verify_and_unpack_show_a_crafted_member_name_escaped(tmp_path, bench, capsys, name):
    """verify and unpack printed a member's name as it is: one holding an escape sequence or a carriage return
    rewrote the operator's terminal (cleared, recoloured, overprinted with "ok"), and one that is not UTF-8
    stopped the print with UnicodeEncodeError, a traceback where the problem belonged."""
    from vieval import bundle

    good = tmp_path / "good.tar.gz"
    bundle.pack([bench.root], good, include_code=False)
    crafted = with_member(good, tmp_path / "crafted.tar.gz", name, b"x")
    for argv in (["verify", str(crafted)], ["unpack", str(crafted), "--to", str(tmp_path / "x")]):
        assert cli(argv) == 1, argv
        out = capsys.readouterr().out
        assert "not in the manifest: bench/demo-exam/" in out and not any(c in out for c in RAW), repr(out)
    assert not (tmp_path / "x").exists()


def test_verify_shows_a_planted_file_name_escaped_and_check_an_item_id(tmp_path, bench, capsys):
    from vieval import bundle

    good = tmp_path / "good.tar.gz"
    bundle.pack([bench.root], good, include_code=False)
    folder = tmp_path / "offline"
    assert bundle.unpack(good, folder) == []
    (folder / "bench" / "demo-exam" / "\x1b[2Jplanted\r.jsonl").write_text("{}\n", encoding="utf-8")
    assert cli(["verify", str(folder)]) == 1
    out = capsys.readouterr().out
    assert "not in the manifest" in out and not any(c in out for c in RAW), repr(out)
    items = (bench.root / "test.jsonl").read_text(encoding="utf-8").splitlines()
    item = dict(json.loads(items[0]), id="\x1b[2J\rok", task="nosuch")
    (bench.root / "test.jsonl").write_text("\n".join([json.dumps(item), *items[1:]]) + "\n", encoding="utf-8")
    assert cli(["check", str(bench.root)]) == 1
    out = capsys.readouterr().out
    assert "nosuch" in out and not any(c in out for c in RAW), repr(out)


def test_an_unpack_that_stops_part_way_never_says_nothing_was_extracted(tmp_path, bench, capsys, monkeypatch):
    """The checks pass, then the disk fills up on the third file: the first two are written. unpack said
    "extracting ... stopped" and then "nothing extracted", so the operator took the folder to be untouched."""
    import tarfile

    from vieval import bundle

    good = tmp_path / "good.tar.gz"
    bundle.pack([bench.root], good, include_code=False)
    real, copied = tarfile.copyfileobj, []

    def disk_fills_up(*args, **kwargs):
        copied.append(1)
        if len(copied) == 3:
            raise OSError(28, "No space left on device")
        return real(*args, **kwargs)

    monkeypatch.setattr(tarfile, "copyfileobj", disk_fills_up)
    dest = tmp_path / "dest"
    assert cli(["unpack", str(good), "--to", str(dest)]) == 1
    out = capsys.readouterr().out
    assert len([p for p in dest.rglob("*") if p.is_file()]) >= 2  # written before it stopped, the third in part
    assert "nothing extracted" not in out and "part-way" in out and str(dest) in out, out


@pytest.mark.parametrize("in_the_way", ["folder", "file"])
def test_unpack_with_a_file_or_folder_in_the_way_writes_nothing(tmp_path, bench, capsys, in_the_way):
    """unpack into a folder that holds a folder where the bundle writes a file (or a file where it needs a folder)
    extracted every file before that one, then stopped: unpack checks a link in the way first, and now these."""
    from vieval import bundle

    good = tmp_path / "good.tar.gz"
    bundle.pack([bench.root], good, include_code=False)
    dest = tmp_path / "dest"
    if in_the_way == "folder":
        (dest / "bench" / "demo-exam" / "test.jsonl").mkdir(parents=True)
    else:
        (dest / "bench").mkdir(parents=True)
        (dest / "bench" / "demo-exam").write_text("notes\n", encoding="utf-8")
    before = sorted(dest.rglob("*"))
    assert cli(["unpack", str(good), "--to", str(dest)]) == 1
    out = capsys.readouterr().out
    assert f"a {in_the_way} where the bundle" in out and "nothing extracted" in out, out
    assert sorted(dest.rglob("*")) == before


@pytest.mark.parametrize(
    "alias", ["bench/demo-exam/./test.jsonl", "./bench/demo-exam/test.jsonl", "bench//demo-exam/test.jsonl"]
)
def test_a_member_spelling_a_listed_path_another_way_is_refused(tmp_path, bench, alias):
    """A bundle holding bench/<b>/test.jsonl and, listed with its own hash, bench/<b>/./test.jsonl passed verify
    (the two names differ, so "appears twice" missed them) and unpack wrote both to one file: the second won,
    and the folder no longer matched the manifest's entry for test.jsonl. pack writes each path one way only."""
    from vieval import bundle

    good = tmp_path / "good.tar.gz"
    bundle.pack([bench.root], good, include_code=False)
    crafted = with_member(good, tmp_path / "alias.tar.gz", alias, b'{"id": "planted"}\n', listed=True)
    assert f"unsafe path: {alias}" in bundle.verify(crafted)
    assert bundle.unpack(crafted, tmp_path / "x") and not (tmp_path / "x").exists()


@pytest.mark.parametrize(
    "names",
    [
        ["bench/demo-exam/TEST.jsonl"],  # beside the bundle's own test.jsonl
        ["bench/demo-exam/ghi-chú.txt", "bench/demo-exam/ghi-chú.txt"],  # one name composed, one not
    ],
    ids=["case", "Unicode form"],
)
def test_names_a_folding_file_system_takes_for_one_are_refused(tmp_path, bench, names):
    """A bundle listing bench/<b>/test.jsonl and, with its own hash, bench/<b>/TEST.jsonl passed verify, and unpack
    on macOS (whose file system folds case and Unicode form, as Windows' folds case) kept one of the two: the folder
    then failed verify. Such names are refused by verify and by unpack, before anything is written."""
    from vieval import bundle

    crafted = tmp_path / "good.tar.gz"
    bundle.pack([bench.root], crafted, include_code=False)
    for i, name in enumerate(names):
        crafted = with_member(crafted, tmp_path / f"twin{i}.tar.gz", name, f"x{i}\n".encode(), listed=True)
    problems = bundle.verify(crafted)
    assert [p for p in problems if "only in case or Unicode form" in p and names[-1] in p], problems
    assert bundle.unpack(crafted, tmp_path / "x") and not (tmp_path / "x").exists()


def test_pack_refuses_two_files_a_folding_file_system_would_merge(tmp_path, bench, capsys):
    """pack wrote such a pair as it found it (on a file system that tells them apart), into a bundle no Mac or
    Windows machine could unpack whole. It refuses, naming both, and writes nothing."""
    probe = tmp_path / "probe"
    probe.write_text("x", encoding="utf-8")
    if (tmp_path / "PROBE").exists():
        pytest.skip("this file system folds case: the two files cannot both exist here")
    (bench.root / "Notes.txt").write_text("a", encoding="utf-8")
    (bench.root / "notes.txt").write_text("b", encoding="utf-8")
    out = tmp_path / "b.tar.gz"
    assert cli(["pack", "--bench", str(bench.root), "--no-code", "--out", str(out)]) == 2
    err = one_line(capsys.readouterr().err)
    assert "Notes.txt" in err and "notes.txt" in err and "only in case" in err and not out.exists()


def test_pack_refuses_a_benchmark_whose_split_lies_outside_its_folder(tmp_path, bench, capsys):
    """The bundle carries a benchmark's folder: a split the card places outside it would not cross, and the other
    side would refuse the benchmark (Benchmark.split_file). pack says so before it writes anything."""
    card_path = bench.root / "benchmark.json"
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["splits"] = {"test": {"file": "../shared/test.jsonl"}}
    card_path.write_text(json.dumps(card), encoding="utf-8")
    out = tmp_path / "b.tar.gz"
    assert cli(["pack", "--bench", str(bench.root), "--no-code", "--out", str(out)]) == 2
    err = one_line(capsys.readouterr().err)
    assert "outside the benchmark folder" in err and "would not carry it" in err and not out.exists()


# --- from-tar: a file it cannot convert is said in one line ---------------------------------------------------

TAR_ITEM = {"item_index": 0, "question": "Is there a crash?", "task_type": "bcq", "video_id": "v.mp4", "answer": "yes"}


@pytest.mark.parametrize(
    "flag,content,words",
    [
        ("--gt", b"not json", "JSON"),
        ("--gt", b"\xff\xfe", "JSON"),
        ("--gt", json.dumps({"items": [dict(TAR_ITEM, task_type="nosuch")]}).encode(), "unknown TAR task 'nosuch'"),
        ("--gt", json.dumps({"items": [dict(TAR_ITEM, answer="maybe")]}).encode(), "not yes or no"),
        ("--questions", b"{not json", "JSON"),
    ],
)
def test_from_tar_says_a_file_it_cannot_convert_in_one_line(tmp_path, capsys, flag, content, words):
    """from-tar's own refusals (an unknown TAR task, a yes/no answer that is neither) and a file that is not JSON
    or not UTF-8 ended in a traceback, exit 1: the converter's ValueError was never caught."""
    gt, other = tmp_path / "gt.json", tmp_path / "other.json"
    gt.write_text(json.dumps({"items": [TAR_ITEM]}), encoding="utf-8")
    (gt if flag == "--gt" else other).write_bytes(content)
    out = tmp_path / "bench"
    argv = ["from-tar", "--gt", str(gt), "--out", str(out)] + ([flag, str(other)] if flag != "--gt" else [])
    assert cli(argv) == 2
    assert words in one_line(capsys.readouterr().err)
    assert not out.exists()


# --- what an operator's own files hold: a token file with a BOM, a benchmark moved, an .HTML report -------------


def test_a_token_file_saved_with_a_byte_order_mark_gives_its_token(tmp_path):
    """A token file from an editor that writes a UTF-8 byte order mark (Notepad, PowerShell's Set-Content) was
    refused: "the token must be at least 16 printable characters", of a 32-character token: strip() keeps the
    mark, U+FEFF, which is not printable. A token file that is not UTF-8 was refused without naming it."""
    from vieval.cli import _serve_token, build_parser
    from vieval.web import check_bind

    token = "s3cret-token-for-a-bom-file-0123"
    path = tmp_path / "token"
    path.write_bytes(("﻿" + token + "\r\n").encode("utf-8"))
    path.chmod(0o600)
    a = build_parser().parse_args(["serve", "--runs", str(tmp_path / "runs"), "--token-file", str(path)])
    assert _serve_token(a) == token
    check_bind("0.0.0.0", token, tls=True)  # noqa: S104 - checks a binding, binds nothing
    path.write_bytes(b"\xff\xfe" + token.encode())
    with pytest.raises(ValueError, match=f"--token-file {path}"):
        _serve_token(a)


def test_scoring_a_run_whose_benchmark_moved_says_so(scored, bench, capsys):
    """score said "<run> is not a run folder (No such file ...test.jsonl)" of a run folder whose benchmark had
    moved: the run folder is fine, its benchmark is not where run.json says."""
    bench.root.rename(bench.root.with_name("moved"))
    assert cli(["score", str(scored)]) == 2
    last = capsys.readouterr().err.strip().splitlines()[-1]  # after a warning that test.jsonl is missing now
    assert "not a run folder" not in last
    assert str(bench.root / "test.jsonl") in last  # the file that is gone; run.json records its folder, not it
    assert f"{scored / 'run.json'} records the benchmark folder" in last


@pytest.mark.parametrize("name", ["report.HTML", "report.Html", "report.htm"])
def test_report_writes_html_to_an_out_named_html_in_any_case(scored, tmp_path, name):
    """report chose HTML only for a name ending in .html: report.HTML got Markdown, which a browser shows as text."""
    assert cli(["report", str(scored), "--out", str(tmp_path / name)]) == 0
    assert (tmp_path / name).read_text(encoding="utf-8").startswith("<!doctype html>")
