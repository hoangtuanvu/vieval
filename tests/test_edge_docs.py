"""The documents say what the code and the result files say: the README's measured numbers come from the
JSON files in experiments/results/, and the operator's documents describe what a command or the server
really does. Synthetic data only; servers on ephemeral ports."""

import json
import re
import shlex
import shutil
import socket
import subprocess
import threading
import zipfile
from pathlib import Path

import pytest
from test_web_safety import self_signed

from vieval import __version__, web
from vieval.cli import main as cli
from vieval.demo import build_demo_benches

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def prose(text: str) -> str:
    """Hard-wrapped lines joined: a line that goes on from the one before (not a bullet, a table row, a
    heading, a fence or a blank line) becomes part of it, so a sentence reads whole wherever it wraps."""
    return re.sub(r"\n(?=[ \t]*[^\s\-|#`*>\d])", " ", text)


def fenced(text: str, after: str) -> str:
    """The first ```bash block after the line holding ``after``."""
    return text.split(after, 1)[1].split("```bash\n", 1)[1].split("```", 1)[0]


def table(text: str, header_start: str) -> list[list[str]]:
    """The body rows of the Markdown table whose header row starts with ``header_start``, cell by cell."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header_start))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def number(cell: str) -> float:
    """The first number in a cell: "1,374" is 1374, "0.7%" is 0.7."""
    return float(re.search(r"\d[\d,]*(?:\.\d+)?", cell).group(0).replace(",", ""))


# --- the README's census table -------------------------------------------------------------------

CENSUS = {  # the README's name for a benchmark -> the census it quotes
    "MTVQA-vi": "census_mtvqa-vi.json",
    "ViInfographicVQA": "census_viinfographicvqa.json",
    "ViTextVQA": "census_vitextvqa.json",
    "ViOCRVQA": "census_viocrvqa.json",
    "OpenViVQA": "census_openvivqa-dev.json",
}


def test_the_readme_census_table_is_the_census_files():
    """Every cell of "What the references' own spelling costs" is `vieval census` on that benchmark, as kept
    in experiments/results/census_*.json: OpenViVQA's 23 items of 3,545 (0.65%) were printed as 0.7%."""
    rows = table(read(ROOT / "README.md"), "| Benchmark (split, items) |")
    assert {re.match(r"\S+", r[0]).group(0) for r in rows} == set(CENSUS)
    for name, decomposed, both_ways, lost in rows:
        c = json.loads(read(RESULTS / CENSUS[re.match(r"\S+", name).group(0)]))
        split, items = re.fullmatch(r"\S+ \((\w+), ([\d,]+)\)", name).groups()
        assert (split, int(items.replace(",", ""))) == (c["split"], c["text_items"]), name
        assert number(decomposed) == c["non_nfc_items"], name
        share = re.search(r"\(([\d.]+)%\)", decomposed)
        if share:
            assert share.group(1) == f"{100 * c['non_nfc_items'] / c['text_items']:.1f}", name
        assert number(both_ways) == c["tone"]["words_with_both_spellings"] + c["iy"]["words_with_both_spellings"], name
        assert f"{number(lost):.1f}" == f"{100 * c['ceiling_loss']['any_spelling']:.1f}", name


def test_the_readme_census_examples_are_the_census_files():
    """'"kỹ" 549 times against "kĩ" 32 times ... (ViOCRVQA)': each pair is among that census's top words."""
    text = read(ROOT / "README.md")
    line = next(x for x in text.splitlines() if x.startswith("Examples:") and "against" in x)
    for chunk in line.split(";"):  # one benchmark's examples each, its name last in brackets
        bench = re.findall(r"\((\w+)\)", chunk)[-1]
        c = json.loads(read(RESULTS / CENSUS[bench]))
        words = c["tone"]["top_words"] + c["iy"]["top_words"]
        pairs = re.findall(r'"(\w+)" (\d+)(?: times)? against "(\w+)" (\d+)', chunk)
        assert pairs, chunk
        for a, n, b, m in pairs:
            assert {a: int(n), b: int(m)} in words, (bench, a, b)


# --- docs/operations.md: the offline install -------------------------------------------------------


def test_the_air_gapped_side_checks_the_bundle_it_received(tmp_path, capsys):
    """`pack --wheel` prints two SHA-256 lines to send out of band, the wheel's and the bundle's; the
    air-gapped machine receives the bundle alone, the wheel inside it under wheels/. The documented
    `sha256sum -c` must pass there and say the bundle is OK. As written it stopped on the wheel's line
    ("No such file or directory", exit 1), so the steps could only go on past a FAILED."""
    sha256sum = shutil.which("sha256sum")
    if sha256sum is None:
        pytest.skip("no sha256sum on this machine")
    bench = build_demo_benches(tmp_path / "bench")[0]
    wheel = tmp_path / "dist" / f"vieval-{__version__}-py3-none-any.whl"
    wheel.parent.mkdir()
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("vieval/__init__.py", f'__version__ = "{__version__}"\n')
    bundle = tmp_path / f"vieval-{__version__}-bundle.tar.gz"
    assert cli(["pack", "--bench", str(bench.root), "--wheel", str(wheel), "--out", str(bundle)]) == 0
    printed = capsys.readouterr().out.splitlines()
    lines = printed[printed.index("SHA-256, to check out of band (sha256sum -c):") + 1 :]
    assert [line.split("  ")[1] for line in lines] == [wheel.name, bundle.name]

    airgap = tmp_path / "airgap"  # what crossed the gap: the bundle, and the lines received out of band
    airgap.mkdir()
    shutil.copy(bundle, airgap)
    (airgap / "bundle.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    steps = fenced(read(ROOT / "docs" / "operations.md"), "On the air-gapped machine:")
    check = shlex.split(next(s for s in steps.splitlines() if s.startswith("sha256sum ")), comments=True)
    done = subprocess.run([sha256sum, *check[1:]], cwd=airgap, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert f"{bundle.name}: OK" in done.stdout


# --- the connection limit --------------------------------------------------------------------------


def test_over_the_connection_limit_under_tls_the_connection_is_closed_and_the_docs_say_so(tmp_path):
    """Beyond its handler limit the server answers a 503 with Retry-After in plain HTTP. Under TLS (the
    systemd unit and the compose example serve TLS) it closes the connection before the handshake: a plain
    answer would be noise to a TLS client, and the accepting thread does no handshake. The documents
    promised the 503 either way, so an operator saw handshakes cut under load and found nothing about it."""
    cert, key = self_signed(tmp_path)
    srv = web.make_server(tmp_path / "runs", [], port=0, max_handlers=1, tls_cert=cert, tls_key=key)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    hold = socket.create_connection(("127.0.0.1", port), timeout=10)  # takes the one handler: no ClientHello yet
    extra = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        try:
            got = extra.recv(64)
        except ConnectionResetError:
            got = b""
        assert got == b""  # closed, and no 503: nothing was sent
    finally:
        hold.close()
        extra.close()
        srv.shutdown()
        srv.server_close()

    said = {  # where each document states the limit: the 503, and what a TLS client gets instead
        "README.md": r"503[^.\n]*under TLS[^.\n]*closed",
        "README.vi.md": r"503[^.\n]*TLS[^.\n]*đóng",
        "docs/api.md": r"503[^.\n]*under TLS[^.\n]*closed",
        "SECURITY.md": r"503[^.\n]*under TLS[^.\n]*closed",
        "docs/operations.md": r"\| [^|\n]*TLS[^|\n]* \| More than 32 [^|\n]*under TLS[^|\n]*closed",
    }
    assert [name for name, pattern in said.items() if not re.search(pattern, prose(read(ROOT / name)))] == []


# --- the README's zero-shot runs -------------------------------------------------------------------

NAMES = {"mtvqa-vi": "MTVQA", "viinfographicvqa": "ViInfographicVQA", "vmmu": "VMMU", "openvivqa-dev": "OpenViVQA"}


def laptop_runs() -> dict[str, dict[str, float]]:
    """experiments/results/zero_shot_2026-12-09.txt: per benchmark, each model's fair score on the items
    every model answered."""
    out: dict[str, dict[str, float]] = {}
    bench = None
    for line in read(RESULTS / "zero_shot_2026-12-09.txt").splitlines():
        head = re.match(r"(\S+): (\d+) common items", line)
        if head:
            bench = head.group(1)
            out[bench] = {"_items": int(head.group(2))}
        elif bench and line.startswith("  "):
            model, fair = re.match(r"\s+(\S+)\s+official\s+\S+\s+fair\s+([\d.]+)", line).groups()
            out[bench][model] = float(fair)
    return out


def test_the_first_laptop_runs_rank_the_models_as_the_readme_says():
    """The README said the first laptop runs ranked the models as the GPU table does. On VMMU they did not
    (Qwen3-VL-2B 24.0 above 4B 23.0 on 100 items; 28.0 below 29.6 on the GPU), so the README names each
    benchmark where the order differs, and its item counts are the laptop files' own."""
    gpu = {}
    for f in (RESULTS / "gpu-2026-12-09").glob("metrics_*.json"):
        m = json.loads(read(f))
        gpu[m["model"]] = {b["benchmark"]: b["primary"]["fair"] for b in m["benchmarks"]}
    laptop = laptop_runs()
    differs = []
    for bench, scores in laptop.items():
        models = [k for k in scores if k != "_items"]
        hf = {k: json.loads(read(RESULTS / f"metrics_{k}.json"))["model"] for k in models}
        by_laptop = sorted(models, key=lambda k: -scores[k])
        by_gpu = sorted(models, key=lambda k: -gpu[hf[k]][bench])
        if by_laptop != by_gpu:
            differs.append(NAMES[bench])
    assert differs == ["VMMU"]  # what the files say: the README must say the same
    readme = read(ROOT / "README.md").splitlines()
    claim = next(line for line in readme if line.startswith("**The first laptop runs**"))
    low, high = (int(x) for x in re.search(r"(\d+)–(\d+) items", claim).groups())
    assert (low, high) == (min(s["_items"] for s in laptop.values()), max(s["_items"] for s in laptop.values()))
    if "the same way" in claim:
        assert [name for name in differs if name not in claim] == [], claim


# --- exit codes -----------------------------------------------------------------------------------


def commands_that_exit_1() -> set[str]:
    """The commands whose cmd_* function can return 1 (PROBLEM: a check found a problem)."""
    import ast

    tree = ast.parse(read(ROOT / "vieval" / "cli.py"))
    found = set()
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name.startswith("cmd_"):
            for node in ast.walk(fn):
                if isinstance(node, ast.Return) and node.value is not None:
                    if re.search(r"\bPROBLEM\b|^1\b", ast.unparse(node.value)):
                        found.add(fn.name[len("cmd_") :].replace("_", "-"))
    return found


@pytest.mark.parametrize("readme", ["README.md", "README.vi.md"])
def test_the_exit_code_table_names_every_command_that_exits_1(readme):
    """Exit 1 is "a check found a problem". The tables named check, verify, unpack, doctor and score
    --strict, but `vieval health` exits 1 too when the server does not say ok: that is the exit a
    container's HEALTHCHECK reads (deploy/Dockerfile)."""
    assert commands_that_exit_1() == {"check", "verify", "unpack", "doctor", "score", "health"}
    row = next(line for line in read(ROOT / readme).splitlines() if line.startswith("| 1 |"))
    assert [c for c in sorted(commands_that_exit_1()) if f"`{c}" not in row] == [], row


# --- docs/operations.md: troubleshooting ----------------------------------------------------------


def test_the_troubleshooting_row_quotes_what_serve_says_off_loopback(tmp_path, capsys, monkeypatch):
    """The row for `serve` exiting 2 off loopback quoted "--host ... needs a token", words serve never
    prints: it says "--host 0.0.0.0 makes the app reachable from other machines: give it a token (...)".
    An operator who searches the documents for the line on the screen finds the row only if it quotes it."""
    monkeypatch.delenv("VIEVAL_TOKEN", raising=False)
    token = tmp_path / "token"
    token.write_text("t" * 32, encoding="utf-8")
    token.chmod(0o600)
    said = []
    for extra in ([], ["--token-file", str(token)]):  # no token; then a token and neither TLS nor --insecure-http
        assert cli(["serve", "--runs", str(tmp_path / "runs"), "--host", "0.0.0.0", "--port", "0", *extra]) == 2
        said.append(capsys.readouterr().err.strip())
    lines = read(ROOT / "docs" / "operations.md").splitlines()
    row = next(line for line in lines if line.startswith("| `serve` exits 2"))
    quotes = re.findall(r'"([^"]+)"', row.split(" | ")[0])
    assert len(quotes) == len(said)
    for quote, message in zip(quotes, said, strict=True):
        pattern = ".*".join(re.escape(part.strip()) for part in quote.split("..."))
        assert re.search(pattern, message), (quote, message)


# --- docs/api.md: the audit log -------------------------------------------------------------------


def test_every_field_of_an_audit_record_is_in_the_api_document(tmp_path):
    """docs/api.md lists an audit record's fields. A job.end record carries `message` (why the job ended:
    "the server stopped while this job was running") and a resumed job's job.start carries `resumed_from`;
    neither was listed. `user` is in every record, null without --user-header, not only under it."""
    from vieval.demo import main as demo_main

    assert demo_main(tmp_path / "demo", progress=lambda *_: None) == 0
    runs = tmp_path / "demo" / "runs"
    crashed = {  # a scoring whose server died mid-way: the next one ends it, then resumes it
        "format": 1,
        "id": "s1",
        "kind": "score",
        "run": "round-1",
        "status": "scoring",
        "created": "2026-12-10T00:00:00+00:00",
        "args": {"name": "round-1"},
        "by": {"client": "127.0.0.1", "user": None},
    }
    (runs / "round-1" / web.JOB).write_text(json.dumps(crashed), encoding="utf-8")
    srv = web.make_server(runs, [tmp_path / "demo" / "bench"], port=0, resume_jobs=True)
    try:
        app = srv.app
        resumed = next(j for j in app.jobs.values() if j.resumed_from == "s1")
        resumed.thread.join(30)
        item = app.get_items({}, None, "round-1")["items"][0]
        app.post_review({}, {"benchmark": item["benchmark"], "id": item["id"], "verdict": "dung"}, "round-1")
    finally:
        srv.server_close()
    records = [json.loads(line) for line in read(runs / web.AUDIT).splitlines()]
    assert {r["event"] for r in records} == {"job.start", "job.end", "review.save"}
    assert all(r["user"] is None for r in records)  # no --user-header: the field is there, null
    doc = prose(read(ROOT / "docs" / "api.md")).split("## The audit log", 1)[1]
    keys = sorted({k for r in records for k in r})
    assert [k for k in keys if f"`{k}`" not in doc] == []
    assert "only under `--user-header`" not in doc


# --- the README's measured section: where each number comes from ----------------------------------


def test_the_measured_section_says_where_its_numbers_come_from():
    """The section opened with "Every number below comes from experiments/reference_runs.sh", while its GPU
    table names experiments/gpu_runs.sh. And "In the Qwen3-VL-2B run below, 51 answers were right and scored
    wrong" was written before the GPU run below existed: that run has 27 items between its official and fair
    MTVQA-vi scores (137 and 164 of 500), the laptop run of all 884 questions has 50 (229 and 279). On
    MTVQA-vi an answer the official scorer takes and the fair one refuses is rare (the fair one only
    normalises further), so the count of right answers scored wrong is that gap, give or take an item."""
    text = read(ROOT / "README.md")
    measured = text.split("## Measured", 1)[1].split("\n## ", 1)[0]
    one_source = re.search(r"Every number below comes from `([^`]+)`", measured)
    if one_source:
        cited = set(re.findall(r"`(experiments/[\w./-]+\.(?:sh|py))`", measured))
        assert cited <= {one_source.group(1)}, cited

    claim = next(line for line in measured.splitlines() if "were right and scored wrong" in line)
    n = int(re.search(r"(\d+) answers were right and scored wrong", claim).group(1))
    source = re.search(r"`(experiments/results/[\w./-]+\.json)`", claim)
    assert source, f"the claim names no run file: {claim}"
    (b,) = [b for b in json.loads(read(ROOT / source.group(1)))["benchmarks"] if b["benchmark"] == "mtvqa-vi"]
    gap = round((b["primary"]["fair"] - b["primary"]["official"]) * b["items"])
    assert 0 <= n - gap <= 2, (n, gap)


# --- the results tables: each number is its JSON's ------------------------------------------------


def squash(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def by_model(files) -> dict[str, dict]:
    """Metrics files by the model they ran, keyed by its squashed Hugging Face id."""
    return {squash(m["model"]): m for m in (json.loads(read(f)) for f in files)}


def find(models: dict[str, dict], shown: str) -> dict:
    """The one run whose model id holds the name a table shows ("Qwen3-VL-4B-Instruct", "InternVL3.5-2B")."""
    (hit,) = [m for key, m in models.items() if squash(shown) in key]
    return hit


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def scores(cell: str) -> list[str]:
    return re.findall(r"\d+\.\d", cell)


def test_the_readme_zero_shot_table_is_the_gpu_runs_metrics():
    runs = by_model((RESULTS / "gpu-2026-12-09").glob("metrics_*.json"))
    rows = table(read(ROOT / "README.md"), "| Model | MTVQA-vi (official / fair) |")
    assert len(rows) == len(runs) == 6
    for model, mtvqa, info, vmmu, openvi in rows:
        b = {x["benchmark"]: x["primary"] for x in find(runs, model)["benchmarks"]}
        got = [
            [pct(b["mtvqa-vi"]["official"]), pct(b["mtvqa-vi"]["fair"])],
            [pct(b["viinfographicvqa"]["official"]), pct(b["viinfographicvqa"]["fair"])],
            [pct(b["vmmu"]["fair"])],
            [pct(b["openvivqa-dev"]["fair"])],
        ]
        assert [scores(c) for c in (mtvqa, info, vmmu, openvi)] == got, model


def test_the_full_set_table_of_2026_12_10_is_its_metrics():
    runs = by_model((RESULTS / "gpu-2026-12-10").glob("metrics_full-*.json"))
    rows = table(read(RESULTS / "gpu-2026-12-10" / "README.md"), "| Model | MTVQA-vi (official / fair) |")
    assert len(rows) == len(runs) == 3
    for model, mtvqa, info, vmmu, openvi, _per_second in rows:
        b = {x["benchmark"]: x["primary"] for x in find(runs, model)["benchmarks"]}
        got = [
            [pct(b["mtvqa-vi"]["official"]), pct(b["mtvqa-vi"]["fair"])],
            [pct(b["viinfographicvqa"]["official"]), pct(b["viinfographicvqa"]["fair"])],
            [pct(b["vmmu"]["fair"])],
            [pct(b["openvivqa-dev"]["fair"])],
        ]
        assert [scores(c) for c in (mtvqa, info, vmmu, openvi)] == got, model


def test_the_readme_full_set_table_is_the_2026_12_10_metrics():
    """The README's table of every item of the four sets (2026-12-10), and its note that those scores keep the
    500-item runs' order except on VMMU, within their ±4 points."""
    runs = by_model((RESULTS / "gpu-2026-12-10").glob("metrics_full-*.json"))
    subsets = by_model((RESULTS / "gpu-2026-12-09").glob("metrics_*.json"))
    text = read(ROOT / "README.md")
    rows = table(text, "| Model, every item | MTVQA-vi (official / fair) |")
    assert len(rows) == len(runs) == 3
    benches = ("mtvqa-vi", "viinfographicvqa", "vmmu", "openvivqa-dev")
    for model, mtvqa, info, vmmu, openvi in rows:
        b = {x["benchmark"]: x["primary"] for x in find(runs, model)["benchmarks"]}
        got = [
            [pct(b["mtvqa-vi"]["official"]), pct(b["mtvqa-vi"]["fair"])],
            [pct(b["viinfographicvqa"]["official"]), pct(b["viinfographicvqa"]["fair"])],
            [pct(b["vmmu"]["fair"])],
            [pct(b["openvivqa-dev"]["fair"])],
        ]
        assert [scores(c) for c in (mtvqa, info, vmmu, openvi)] == got, model
        small = {x["benchmark"]: x["primary"] for x in find(subsets, model)["benchmarks"]}
        for bench in benches:
            for key in ("official", "fair"):
                assert abs(b[bench][key] - small[bench][key]) < 0.04, (model, bench, key)

    def order(models, bench):
        def fair(shown):
            return next(x["primary"]["fair"] for x in find(models, shown)["benchmarks"] if x["benchmark"] == bench)

        return sorted((row[0] for row in rows), key=lambda shown: -fair(shown))

    swapped = [bench for bench in benches if order(runs, bench) != order(subsets, bench)]
    note = next(line for line in text.splitlines() if line.startswith("- **Against the 500 items.**"))
    assert swapped == ["vmmu"] and "except on VMMU" in note, swapped


GYM = RESULTS / "gpu-2026-12-10"
FULL_SET = r"Qwen3-VL-\dB|Cosmos3-Edge"  # how that README's notes name the full-set models


@pytest.mark.parametrize(
    "path,start",
    [(GYM / "README.md", "- **VMMU.**"), (ROOT / "README.md", "- **VMMU, every item.**")],
    ids=["results README", "README"],
)
def test_the_vmmu_note_of_2026_12_10_says_what_each_full_set_interval_says(path, start):
    """The note said "Random is 25.9 ... Qwen3-VL-4B is above it (31.0); Qwen3-VL-2B and Cosmos3-Edge are not".
    Cosmos3-Edge scored 26.8, above 25.9: what holds of it, as of Qwen3-VL-2B (24.4), is that its 95% interval
    holds 25.9. Each clause about a model must be true of its full-set VMMU score: "hold" of an interval that
    holds random, "not" of a score at or below it, "above" of a whole interval above it; any number quoted is
    the JSON's. The README repeats the note under its own table of every item."""
    runs = by_model(GYM.glob("metrics_full-*.json"))
    bullet = next(line for line in read(path).splitlines() if line.startswith(start))
    chance = float(re.search(r"Random is (\d+(?:\.\d+)?)", bullet).group(1)) / 100
    told = set()
    for clause in re.split(r"(?<=[.;])\s+", bullet):
        for name in re.findall(FULL_SET, clause):
            (p,) = [b["primary"] for b in find(runs, name)["benchmarks"] if b["benchmark"] == "vmmu"]
            quoted = re.search(rf"{re.escape(name)}(?:(?!{FULL_SET})[^(])*\(([^)]*)\)", clause)
            if quoted:  # its score, then its interval: "(31.0, 95% interval 29.3–32.8)"
                said = scores(quoted.group(1))
                assert said == [pct(p[k]) for k in ("fair", "fair_low", "fair_high")][: len(said)], name
            if "hold" in clause:
                assert p["fair_low"] <= chance <= p["fair_high"], (name, clause)
            elif re.search(r"\bnot\b", clause):
                assert p["fair"] <= chance, (name, clause)
            elif "above" in clause:
                assert p["fair_low"] > chance, (name, clause)
            else:
                continue
            told.add(name)
    assert len(told) == len(runs), told


def test_the_vietnamese_readme_quotes_the_gpu_runs_as_their_files_say():
    """README.vi.md sums up the GPU runs in its own words: each number it quotes is the JSON's (or the English
    README's table, itself checked against its JSON), written with a decimal comma, and each model it says leads
    a benchmark leads it."""
    subsets = by_model((RESULTS / "gpu-2026-12-09").glob("metrics_*.json"))
    full = by_model(GYM.glob("metrics_full-*.json"))
    lines = read(ROOT / "README.vi.md").splitlines()

    def primary(runs, model, bench):
        (p,) = [b["primary"] for b in find(runs, model)["benchmarks"] if b["benchmark"] == bench]
        return p

    def vi(x: float) -> str:
        return pct(x).replace(".", ",")

    def leader(runs, bench, key):
        return runs[max(runs, key=lambda run: primary(runs, run, bench)[key])]

    six = next(line for line in lines if line.startswith("- **Sáu mô hình"))
    for model, bench, key, said in (
        ("Qwen3-VL-4B-Instruct", "mtvqa-vi", "fair", "MTVQA-vi (fair {})"),
        ("Qwen3-VL-4B-Instruct", "viinfographicvqa", "official", "ViInfographicVQA ({} theo code chính thức)"),
        ("Qwen3-VL-2B-Instruct", "openvivqa-dev", "fair", "OpenViVQA ({})"),
    ):
        assert said.format(vi(primary(subsets, model, bench)[key])) in six, (model, bench)
        assert leader(subsets, bench, key) is find(subsets, model), (model, bench)

    four = next(line for line in lines if line.startswith("- **Toàn bộ bốn bộ"))
    p = primary(full, "Qwen3-VL-4B", "vmmu")
    assert f"({vi(p['fair'])}; khoảng tin cậy 95% {vi(p['fair_low'])}–{vi(p['fair_high'])})" in four
    assert p["fair_low"] > 0.259
    for model in ("Qwen3-VL-2B", "Cosmos3-Edge"):  # "không phân biệt được với mức ngẫu nhiên"
        q = primary(full, model, "vmmu")
        assert q["fair_low"] <= 0.259 <= q["fair_high"], model

    tar = next(line for line in lines if line.startswith("- **Video TAR-Bench"))
    row = next(r for r in table(read(ROOT / "README.md"), "| Model | Yes/no |") if r[0] == "Qwen3-VL-8B-Instruct")
    assert f"đạt {row[-1].replace('.', ',')} trên 10 task" in tar, row


GYM_ROWS = {  # the Gym table's rows: the benchmark, then the runs, `vieval run`, Gym and `vieval run` again
    "MTVQA-vi": ("mtvqa-vi", "2b-vieval-match", "2b-gym-file", "2b-vieval-default"),
    "ViInfographicVQA": ("viinfographicvqa", "2b-vieval-match", "2b-gym-file", "2b-vieval-default"),
    "OpenViVQA dev": ("openvivqa-dev", "2b-vieval-match", "2b-gym-file", "2b-vieval-default"),
    "VMMU, no choice constraint": ("vmmu", "2b-vieval-match", "2b-gym-file", None),  # the baseline had one
    "VMMU, the choice constraint on both sides": (
        "vmmu",
        "2b-vieval-vmmu-structured",
        "2b-gym-vmmu-structured",
        "2b-vieval-default",
    ),
}


def share_and_delta(cell: str) -> tuple[float | None, float | None]:
    """A cell's same-answer share and fair difference: "93.2%, −0.4" is (93.2, -0.4), "92.0%" (92.0, None),
    "+0.2" (None, 0.2)."""
    share = re.search(r"(\d+(?:\.\d+)?)%", cell)
    delta = re.search(r"[+−-]?\d+\.\d+", re.sub(r"\d+(?:\.\d+)?%", "", cell))
    return (
        float(share.group(1)) if share else None,
        float(delta.group(0).replace("−", "-")) if delta else None,
    )


def test_the_gym_table_of_2026_12_10_is_parity_json():
    """Each share and difference of the Gym table is its pair's in parity.json. The table gave `vieval run`
    under the choice constraint against 2026-12-09 a 99.2% same-answer share that no pair there holds: that
    cell may give the difference of the two runs' fair scores, but no share the file does not hold."""
    pairs = json.loads(read(GYM / "parity.json"))["pairs"].values()

    def pair(a: str, b: str, bench: str) -> dict | None:
        hits = [p["benchmarks"][bench] for p in pairs if (p["a"], p["b"]) == (a, b) and bench in p["benchmarks"]]
        return hits[0] if hits else None

    baseline = {k: v["a"]["fair"] for p in pairs if p["a"] == "BASELINE" for k, v in p["benchmarks"].items()}
    rows = table(read(GYM / "README.md"), "| Benchmark | Gym and `vieval run`: same answer |")
    assert [r[0] for r in rows] == list(GYM_ROWS)
    for label, same, score, diff, *against in rows:
        bench, ours, gym, again = GYM_ROWS[label]
        both = pair(ours, gym, bench)
        assert share_and_delta(same) == (round(100 * both["same_answer"], 1), None), label
        assert share_and_delta(score) == (round(100 * both["same_fair_score"], 1), None), label
        assert share_and_delta(diff) == (None, round(100 * both["b_minus_a_fair"], 1)), label
        for cell, run in zip(against, (gym, ours, again), strict=True):
            if run is None:
                assert cell == "", label
                continue
            p = pair("BASELINE", run, bench)
            if p:
                want = (round(100 * p["same_answer"], 1), round(100 * p["b_minus_a_fair"], 1))
            else:
                metrics = json.loads(read(GYM / f"metrics_{run}.json"))
                (b,) = [x for x in metrics["benchmarks"] if x["benchmark"] == bench]
                want = (None, round(100 * (b["primary"]["fair"] - baseline[bench]), 1))
            assert share_and_delta(cell) == want, (label, run, cell)


def the_floor() -> str:
    """The README's note on run-to-run agreement under the Gym table."""
    return next(line for line in read(GYM / "README.md").splitlines() if line.startswith("- **The floor.**"))


def test_the_floor_of_2026_12_10_gives_the_rerun_share_of_every_benchmark():
    """`vieval run` again with the baseline's settings "matched 88–95% of its answers": on VMMU, one letter
    under the choice constraint, it matched 99.4% (parity.json, vieval_again_vs_2026_12_09). The range is
    that of the free-text sets, and the share of a set of choice questions is given apart."""
    again = json.loads(read(GYM / "parity.json"))["pairs"]["vieval_again_vs_2026_12_09"]["benchmarks"]
    rerun = json.loads(read(GYM / "metrics_2b-vieval-default.json"))
    tasks = {b["benchmark"]: set(b["by_task"]) for b in rerun["benchmarks"]}  # VMMU's: {"choice"}
    claim = re.search(r"a day later on a new machine, matched (.*?)\.(?:\s|$)", the_floor()).group(1)
    free = sorted(round(100 * v["same_answer"]) for b, v in again.items() if tasks[b] != {"choice"})
    assert re.search(rf"\b{free[0]}–{free[-1]}% of its free-text answers", claim), claim
    choice = [f"{100 * v['same_answer']:.1f}%" for b, v in again.items() if tasks[b] == {"choice"}]
    assert [s for s in choice if s not in claim] == [], claim


def test_the_floor_of_2026_12_10_compares_the_two_paths_as_parity_json_does():
    """The note said "the two paths differ no more than two runs of either". On OpenViVQA, Gym and `vieval run`
    gave the same answer 87.6% of the time, two `vieval run`s a day apart 88.2%, and parity.json holds no two
    Gym runs of it. Read leniently (no more than two runs of one tool or the other), the claim needs, per
    benchmark, an agreement at least the lower of the two tools' own."""
    pairs = json.loads(read(GYM / "parity.json"))["pairs"]
    # VMMU under the constraint on both sides, as the rerun's VMMU was asked
    paths = {**pairs["gym_vs_vieval"]["benchmarks"], **pairs["gym_vs_vieval_structured"]["benchmarks"]}
    twice = [pairs[k]["benchmarks"] for k in ("vieval_again_vs_2026_12_09", "gym_file_twice")]
    loosest = {b: min(t[b]["same_answer"] for t in twice if b in t) for b in paths}
    less = sorted(b for b in paths if paths[b]["same_answer"] < loosest[b])
    if less:
        assert "no more than" not in the_floor(), less


VIDEO = RESULTS / "gpu-2026-12-10-video"
OPEN = ("bcq_openended", "mcq_openended", "open_qa", "causal_linkage", "scene_description")
OPEN += ("temporal_description", "video_summarization")


def tar_rows(split: str) -> dict[str, list[str]]:
    """Per model, TAR's own metrics of its plain run on a split, as the tables print them: yes/no, choice,
    temporal mIoU, the seven open tasks' BERTScore, vieval's open token F1, the 9- and 10-task means, items/s."""
    official = json.loads(read(VIDEO / "tar_official.json"))["results"]
    speed = {r["run"]: r["items_per_s"] for r in json.loads(read(VIDEO / "runs.json"))}
    out = {}
    for r in official:
        if not r["run"].endswith(f"-tar-en-{split}"):
            continue
        t = r["tasks"]
        metrics = json.loads(read(VIDEO / f"metrics_{r['run']}.json"))
        (b,) = metrics["benchmarks"]
        out[squash(r["model"])] = [
            pct(t["bcq"]["tar"]),
            pct(t["mcq"]["tar"]),
            pct(t["temporal_localization"]["tar"]),
            pct(sum(t[k]["tar"] for k in OPEN) / len(OPEN)),
            pct(b["by_task"]["open"]["fair"]),
            pct(r["leaderboard_9"]),
            pct(r["mean_10"]),
            f"{speed[r['run']]:.2f}",
        ]
    return out


@pytest.mark.parametrize("split,header", [("test", "| Model | Yes/no |"), ("dev", "| Model | Yes/no |")])
def test_the_video_readme_tar_tables_are_its_json(split, header):
    text = read(VIDEO / "README.md")
    part = text.split("## TAR-Bench test" if split == "test" else "## TAR dev", 1)[1]
    rows = [r for r in table(part, header) if not r[0].startswith("*")]  # the paper's row is in italics
    want = tar_rows(split)
    assert len(rows) == len(want) == 4
    for row in rows:
        (key,) = [k for k in want if squash(row[0]) in k]
        assert row[1:] == want[key], row[0]


def test_the_readme_tar_table_is_the_video_runs():
    want = tar_rows("test")
    rows = table(read(ROOT / "README.md"), "| Model | Yes/no | Choice | Temporal (mIoU) | TAR, 9 tasks |")
    assert len(rows) == len(want)
    for row in rows:
        (key,) = [k for k in want if squash(row[0]) in k]
        w = want[key]
        assert row[1:] == [w[0], w[1], w[2], w[5], w[6]], row[0]


AGREEMENT = {"file again": "-repeat", "base64": "-base64", "http": "-http", "NeMo Gym": "-gym", "free text": "-none"}


def test_the_video_readme_agreement_table_is_agreement_json():
    pairs = {p["b"]: p for p in json.loads(read(VIDEO / "agreement.json"))}  # by run B: each B is one way
    rows = table(read(VIDEO / "README.md"), "| Comparison | Same answer |")
    assert len(rows) == len(pairs)
    for label, same, score, diff, _verdict in rows:
        (suffix,) = [s for words, s in AGREEMENT.items() if words in label]
        (p,) = [p for b, p in pairs.items() if b.endswith(suffix)]
        n = p["items_both_answered"]  # the shares are kept to four decimals: count the items again
        share = [f"{100 * round(p[k] * n) / n:.1f}%" for k in ("same_answer", "same_score")]
        assert [same, score] == share, label
        assert float(diff.replace("−", "-")) == p["fair_b_minus_a"], label


def test_the_readme_power_table_is_vieval_power():
    from vieval.stats import detectable, half_width

    for _, items, one_run, change in table(read(ROOT / "README.md"), "| Set | Items |"):
        n = int(items.replace(",", ""))
        assert one_run == pct(half_width(n, 0.5)), items
        assert change == f"{pct(detectable(n, 0.10))}–{pct(detectable(n, 0.25))}", items


# --- CONTRIBUTING.md: the release ---------------------------------------------------------------


def ci_jobs() -> dict[str, str]:
    """.gitlab-ci.yml's jobs by name, each its indented lines: a job is a key at column 0 with a `script:`
    under it (the standard library reads no YAML)."""
    blocks: dict[str, str] = {}
    name = None
    for line in read(ROOT / ".gitlab-ci.yml").splitlines():
        key = re.match(r"([\w-]+):", line)
        if key:
            name = key.group(1)
            blocks[name] = ""
        elif name and line.startswith(" "):
            blocks[name] += line + "\n"
    return {name: body for name, body in blocks.items() if re.search(r"^\s+script:", body, re.M)}


def test_contributing_names_the_ci_job_that_builds_the_wheel():
    """CONTRIBUTING said the release job runs ci/release_check.py, "then it builds the wheel and the source
    archive". In .gitlab-ci.yml the build job does (`uv build`), in every pipeline; the release job, on a tag,
    needs it, runs the check and packs the bundle with that wheel. A tag the check refuses still has a wheel."""
    jobs = ci_jobs()
    (builds,) = [name for name, body in jobs.items() if "uv build" in body]
    (checks,) = [name for name, body in jobs.items() if "release_check.py" in body]
    assert builds != checks and re.search(rf"needs: \[{builds}\]", jobs[checks])
    releases = prose(read(ROOT / "CONTRIBUTING.md")).split("## Releases", 1)[1].split("\n## ", 1)[0]
    for sentence in re.split(r"(?<=\.)\s+", releases):
        named = {job for job in jobs if re.search(rf"\b{job}`? job\b", sentence)}
        if "the wheel and the source archive" in sentence:
            assert named == {builds}, sentence
        if checks in named:
            assert not re.search(r"\bbuilds?\b", sentence), sentence
