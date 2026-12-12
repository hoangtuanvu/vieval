"""Edge cases of the web app and its page: item ids that are numbers, damaged run files, the reasons an
incomplete run gives, byte ranges, the page's two word tables. Synthetic data only; the model is vieval.sim."""

import hashlib
import http.client
import json
import threading
from pathlib import Path

import pytest

from vieval import sim, web
from vieval.data import write_benchmark
from vieval.run import Endpoint, run_benchmarks, solid_png
from vieval.score import score_run

QUIET = dict(progress=lambda *_: None)


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=hdrs)
    r = conn.getresponse()
    payload = r.read()
    conn.close()
    is_json = (r.getheader("Content-Type") or "").startswith("application/json")
    return r.status, (json.loads(payload) if is_json and payload else payload), r


@pytest.fixture
def server():
    made = []

    def make(runs, benches=()):
        srv = web.make_server(runs, benches, port=0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        made.append(srv)
        return srv.server_address[1]

    yield make
    for srv in made:
        srv.shutdown()
        srv.server_close()


def bench_and_run(root, items, name="nums", run="r"):
    """A benchmark of ``items`` (each with the one picture), answered by the simulated model and scored."""
    folder = root / "bench" / name
    (folder / "media").mkdir(parents=True)
    (folder / "media" / "a.png").write_bytes(solid_png())
    bench = write_benchmark(folder, {"name": name, "title": "Synthetic"}, {"test": items})
    srv = sim.start(sim.SimModel([bench], seed=1))
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv)), root / "runs" / run, lang="vi", **QUIET)
    finally:
        srv.shutdown()
        srv.server_close()
    score_run(root / "runs" / run)
    return root / "runs", root / "bench"


def yes_no(ids):
    return [
        {"id": i, "task": "yes_no", "question": f"Có xe {i} không?", "image": "media/a.png", "answers": ["Có"]}
        for i in ids
    ]


# --- item ids that are numbers -------------------------------------------------------------------


def test_an_item_numbered_in_its_benchmark_opens_and_takes_a_review(tmp_path, server):
    """A benchmark may number its items ({"id": 0}): a run and a scoring take them, and so must the page,
    which can only send an id back as text (?id=0) or as the number it was given (the review's JSON)."""
    runs, benches = bench_and_run(tmp_path, yes_no(range(6)))
    port = server(runs, [benches])
    status, listed, _ = call(port, "GET", "/api/runs/r/items")
    assert status == 200 and [i["id"] for i in listed["items"]] == [0, 1, 2, 3, 4, 5]
    status, item, _ = call(port, "GET", "/api/runs/r/item?bench=nums&id=0")
    assert status == 200 and item["id"] == 0 and item["question"] == "Có xe 0 không?"
    status, saved, _ = call(port, "POST", "/api/runs/r/review", {"benchmark": "nums", "id": 0, "verdict": "dung"})
    assert status == 200 and saved["saved"]["verdict"] == "dung" and saved["tally"]["reviewed"] == 1
    queue = call(port, "GET", "/api/runs/r/review")[1]["queue"]
    assert {q["id"]: q["verdict"] for q in queue}[0] == "dung"  # the queue shows it reviewed
    assert call(port, "GET", "/api/runs/r/item?bench=nums&id=0")[1]["review"]["verdict"] == "dung"
    assert call(port, "GET", "/api/runs/r")[1]["review"]["reviewed"] == 1
    status, saved, _ = call(port, "POST", "/api/runs/r/review", {"benchmark": "nums", "id": "1", "verdict": "sai"})
    assert status == 200 and saved["tally"]["reviewed"] == 2  # the id as text names the same item
    assert call(port, "GET", "/api/runs/r/item?bench=nums&id=9")[0] == 404
    assert call(port, "POST", "/api/runs/r/review", {"benchmark": "nums", "id": 9, "verdict": "sai"})[0] == 404
    for bad in (True, 1.5, [0], {"id": 0}):
        assert call(port, "POST", "/api/runs/r/review", {"benchmark": "nums", "id": bad, "verdict": "sai"})[0] == 400


# --- why an incomplete run has no answer, for metrics scored before error_kinds ----------------------


def older_run(folder, items=200, failed=None, benches=("b1",)):
    """A run whose metrics were scored before they counted error_kinds: run.json, metrics.json (with the
    answers' digest), scores.jsonl and predictions.jsonl, written as a run and a scoring write them."""
    failed = dict(failed or {"media": 12, "request": 4})
    folder.mkdir(parents=True)
    preds, scores, metrics = [], [], []
    for b in benches:
        kinds = [k for k, n in failed.items() for _ in range(n)]
        for i in range(items):
            kind = kinds[i] if i < len(kinds) else None
            rec = {"id": f"{b}/{i:05d}", "benchmark": b, "prediction": None if kind else "Có", "latency_s": 0.1}
            rec.update({"error": f"failed: {kind}", "error_kind": kind} if kind else {"error": None})
            preds.append(rec)
            scores.append({"id": rec["id"], "benchmark": b, "answered": not kind, "fair": None if kind else 1.0})
        errors = len(kinds)
        metrics.append(
            {
                "benchmark": b,
                "title": b,
                "items": items,
                "answered": items - errors,
                "errors": errors,
                "missing": 0,
                "status": "incomplete",
                "primary": {"metric": "exact", "fair": 1.0, "official": 1.0},
            }
        )
    text = "".join(json.dumps(p) + "\n" for p in preds)
    (folder / "predictions.jsonl").write_text(text, encoding="utf-8")
    (folder / "scores.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scores), encoding="utf-8")
    meta = {"format": 1, "model": "m", "lang": "vi", "status": "incomplete", "started": "2026-12-01T00:00:00Z"}
    meta["benchmarks"] = [{"name": b, "split": "test"} for b in benches]
    (folder / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    m = {"format": 1, "status": "incomplete", "predictions_sha256": digest, "benchmarks": metrics}
    (folder / "metrics.json").write_text(json.dumps(m), encoding="utf-8")


def test_an_older_runs_reasons_are_counted_once_over_its_scored_items_and_keep_none_of_its_answers(
    tmp_path, monkeypatch
):
    """Metrics scored before error_kinds: the page counts them in predictions.jsonl. The leaderboard did it on
    every request, and kept every such run's answers in the cache: 20 runs of 30,000 items took 0.7 s a
    request (1 ms before) and filled the 256 MB budget, evicting what the other pages had."""
    runs = tmp_path / "runs"
    for name in ("a", "b"):
        older_run(runs / name, items=400, failed={"media": 30, "request": 10})
    stranger = {"benchmark": "b1", "id": "b1/not-scored", "prediction": None, "error": "x", "error_kind": "transport"}
    with open(runs / "a" / "predictions.jsonl", "a", encoding="utf-8") as f:  # asked after the scoring
        f.write(json.dumps(stranger) + "\n")
    reads = []
    real = web.read_predictions
    monkeypatch.setattr(web, "read_predictions", lambda p: reads.append(Path(p).parent.name) or real(p))
    app = web.App(runs, [], cache_mb=0.05)  # room for the reasons, none for two runs' answers
    for _ in range(3):
        cells = {r["name"]: r["benchmarks"]["b1"] for r in app.get_leaderboard({}, None)["runs"]}
        assert cells["a"]["error_kinds"] == {"media": 30, "request": 10} == cells["b"]["error_kinds"]
    assert sorted(reads) == ["a", "b"]  # once a run, not once a request
    assert not [k for k in app.cache.keys() if k[0] == "preds"]  # and no run's answers kept for it
    assert app.get_run({}, None, "a")["benchmarks"][0]["error_kinds"] == {"media": 30, "request": 10}


UNREADABLE_LINES = {  # a predictions.jsonl line run.py's reader raised on (TypeError, ValueError, RecursionError): now skipped
    "a record keyed on a list": json.dumps({"benchmark": "b1", "id": ["x"], "prediction": None, "error": "x"}),
    "a number too long to read": '{"benchmark": "b1", "id": "b1/x", "latency_s": ' + "9" * 5000 + "}",
    "a line nested too deep": "[" * 100_000 + "]" * 100_000,
}


PREDICTION_DAMAGES = [*UNREADABLE_LINES, "a folder", "a file it may not read"]


def damage_predictions(pred, damage, monkeypatch):
    if damage in UNREADABLE_LINES:
        with open(pred, "a", encoding="utf-8") as f:
            f.write(UNREADABLE_LINES[damage] + "\n")
    elif damage == "a folder":
        pred.unlink()
        pred.mkdir()
    else:  # its permissions keep this server's user out (a test as root reads anything: simulated)

        def denied(real):
            def read(path, *a, **kw):
                if Path(path) == pred:
                    raise PermissionError(13, "Permission denied", str(path))
                return real(path, *a, **kw)

            return read

        monkeypatch.setattr(web, "read_predictions", denied(web.read_predictions))
        monkeypatch.setattr(web, "sha256", denied(web.sha256))


@pytest.mark.parametrize("damage", PREDICTION_DAMAGES)
def test_a_predictions_file_the_leaderboard_cannot_read_costs_its_reasons_never_the_page(tmp_path, monkeypatch, damage):
    """5852d70 made the leaderboard read predictions.jsonl for an older incomplete run: one such file it
    could not read answered 500 for every run, where the page had shown them all."""
    runs = tmp_path / "runs"
    older_run(runs / "healthy")
    older_run(runs / "damaged")
    damage_predictions(runs / "damaged" / "predictions.jsonl", damage, monkeypatch)
    board = {r["name"]: r for r in web.App(runs, []).get_leaderboard({}, None)["runs"]}
    assert board["healthy"]["benchmarks"]["b1"]["error_kinds"] == {"media": 12, "request": 4}
    kinds = board["damaged"]["benchmarks"]["b1"]["error_kinds"]
    assert isinstance(kinds, dict) and all(isinstance(n, int) for n in kinds.values())
    assert board["damaged"]["status"] in ("stale", "incomplete")


def finished_before_the_digest(folder):
    """A finished run, every item answered, scored before metrics held the answers' digest: whether its
    answers changed since, the page tells by counting them in predictions.jsonl."""
    older_run(folder, items=50, failed={"media": 0})
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    meta.update(status="complete", finished="2026-12-01T01:00:00Z")
    (folder / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    m = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    del m["predictions_sha256"]
    m["status"] = "complete"
    m["benchmarks"] = [{**b, "status": "complete"} for b in m["benchmarks"]]
    (folder / "metrics.json").write_text(json.dumps(m), encoding="utf-8")


@pytest.mark.parametrize("damage", PREDICTION_DAMAGES)
def test_a_finished_run_scored_before_the_digest_whose_answers_cannot_be_read_is_stale_never_a_500(
    tmp_path, monkeypatch, damage
):
    """The leaderboard asks every finished run whether its answers changed since the scoring; for metrics
    from before the digest it counts them in predictions.jsonl, and one such file it could not read answered
    500 for every run. The digest's way already calls an answers file it cannot read stale. A damaged line
    is skipped, as `vieval score` skips it: the answers it counts are the scoring's, and the run stays done."""
    runs = tmp_path / "runs"
    finished_before_the_digest(runs / "healthy")
    finished_before_the_digest(runs / "damaged")
    damage_predictions(runs / "damaged" / "predictions.jsonl", damage, monkeypatch)
    board = {r["name"]: r["status"] for r in web.App(runs, []).get_leaderboard({}, None)["runs"]}
    assert board == {"healthy": "done", "damaged": "done" if damage in UNREADABLE_LINES else "stale"}


def test_only_whole_positive_counts_of_a_metrics_error_kinds_reach_the_page(tmp_path):
    """The page adds the counts up: "12" as text became "012 with no clip or image", and -3 added 3 to the
    "failed calls" it shows for what the kinds leave out. A count that is not a whole positive number is
    left out; an unknown kind keeps its count (the page says "failed calls" for it)."""
    runs = tmp_path / "runs"
    older_run(runs / "r", failed={"media": 12, "request": 4})
    mf = runs / "r" / "metrics.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    weird = {"media": "12", "request": -3, "transport": 2.5, "refused": True, "nested": {"a": 1}, "huge": 10**30}
    m["benchmarks"][0]["error_kinds"] = {**weird, "response": 2, "gpu <b>oom</b>": 1}
    mf.write_text(json.dumps(m), encoding="utf-8")
    app = web.App(runs, [])
    want = {"response": 2, "gpu <b>oom</b>": 1, "huge": 10**30}
    assert app.get_leaderboard({}, None)["runs"][0]["benchmarks"]["b1"]["error_kinds"] == want
    assert app.get_run({}, None, "r")["benchmarks"][0]["error_kinds"] == want


def test_only_whole_counts_of_a_benchmark_or_a_run_reach_the_page(tmp_path):
    """The page adds a benchmark's errors and missing items up, and a run's counts on an unscored run's page:
    "missing": "2" as text showed "02 not asked", as error_kinds did before. Items, answered, errors and
    missing reach the page as whole counts, 0 for anything else; a run written as vieval writes it is shown
    as it is."""
    runs = tmp_path / "runs"
    for name in ("odd", "plain"):
        older_run(runs / name)
        rf = runs / name / "run.json"
        meta = json.loads(rf.read_text(encoding="utf-8"))
        meta["counts"] = {"items": 200, "answered": 184, "errors": 16, "missing": 0}
        rf.write_text(json.dumps(meta), encoding="utf-8")
    m = json.loads((runs / "odd" / "metrics.json").read_text(encoding="utf-8"))
    m["benchmarks"][0].update(errors="16", missing="2", answered=184.0)
    (runs / "odd" / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    meta = json.loads((runs / "odd" / "run.json").read_text(encoding="utf-8"))
    meta["counts"] = {"items": "200", "answered": 184, "errors": -16, "missing": True}
    (runs / "odd" / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    app = web.App(runs, [])
    keys = ("items", "answered", "errors", "missing")
    cells = {r["name"]: r["benchmarks"]["b1"] for r in app.get_leaderboard({}, None)["runs"]}
    assert {k: cells["odd"][k] for k in keys} == {"items": 200, "answered": 0, "errors": 0, "missing": 0}
    assert {k: cells["plain"][k] for k in keys} == {"items": 200, "answered": 184, "errors": 16, "missing": 0}
    assert cells["odd"]["error_kinds"] == {} and cells["plain"]["error_kinds"] == {"media": 12, "request": 4}
    odd, plain = app.get_run({}, None, "odd"), app.get_run({}, None, "plain")
    assert {k: odd["benchmarks"][0][k] for k in keys} == {k: cells["odd"][k] for k in keys}
    assert {k: plain["benchmarks"][0][k] for k in keys} == {k: cells["plain"][k] for k in keys}
    assert odd["meta"]["counts"] == {"items": 0, "answered": 184, "errors": 0, "missing": 0}
    assert plain["meta"]["counts"] == {"items": 200, "answered": 184, "errors": 16, "missing": 0}


# --- damaged lines in scores.jsonl ---------------------------------------------------------------


def test_a_damaged_line_of_scores_jsonl_costs_its_own_row_never_the_runs_pages(tmp_path):
    """scores.jsonl skipped a line that is not a JSON object, but a row with the wrong types answered 500 on
    the run's page, its answers, its review and the comparisons (an id that is a list, leaks that are not a
    list, meta that is not an object, a score that is text, a row naming no benchmark); one byte that is not
    UTF-8 hid every row, a line nested a few thousand deep raised RecursionError, and a number of more than
    4,300 digits raised ValueError."""
    runs, benches = bench_and_run(tmp_path, yes_no(f"nums/{i}" for i in range(6)))
    run = runs / "r"
    good = json.loads((run / "scores.jsonl").read_text(encoding="utf-8").splitlines()[0])
    damaged = [
        {**good, "id": ["a", "list"]},
        {**good, "benchmark": ["nums"], "id": "x1"},
        {**good, "id": "x2", "leaks": 5},
        {**good, "id": "x3", "untranslated": "word"},
        {**good, "id": "x4", "meta": [1, 2]},
        {**good, "id": "x5", "fair": "1.0"},
        {**good, "id": "x6", "official": [1]},
        {**good, "id": True},
        {"fair": 1.0, "answered": True},
    ]
    with open(run / "scores.jsonl", "ab") as f:
        f.write(b"".join(json.dumps(d).encode("utf-8") + b"\n" for d in damaged))
        f.write(b"\xff\xfe not text\n" + b"[" * 5000 + b"\n")
        f.write(b'{"benchmark": "nums", "id": "z", "fair": ' + b"9" * 5000 + b"}\n")
    app = web.App(runs, [benches])
    listed = app.get_items({"size": ["200"]}, None, "r")
    assert listed["total"] == 6 and {i["id"] for i in listed["items"]} == {f"nums/{i}" for i in range(6)}
    assert app.get_run({}, None, "r")["scored"]
    assert len(app.get_review({}, None, "r")["queue"]) == 6
    assert app.get_item({"bench": ["nums"], "id": ["nums/0"]}, None, "r")["id"] == "nums/0"
    assert [r["items"] for r in app.get_compare({"a": ["r"], "b": ["r"]}, None)["rows"]] == [6]
    assert app.get_card({"a": ["r"]}, None)["runs"] == ["r"]
    assert [r["name"] for r in app.get_leaderboard({}, None)["runs"]] == ["r"]


LINES_A_SCORING_SKIPS = {  # json.loads raises plain ValueError or RecursionError; a list or an object is no key;
    # vieval writes an answer as text (or null for a failed call), never as another kind
    "a number too long to read": b'{"benchmark": "nums", "id": "z", "n": ' + b"9" * 5000 + b"}",
    "nested too deep": b"[" * 100_000 + b"]" * 100_000,
    "an id that is a list": b'{"benchmark": "nums", "id": ["nums/0"], "prediction": "Kh\xc3\xb4ng", "error": null}',
    "a benchmark that is an object": b'{"benchmark": {"a": 1}, "id": "nums/0", "prediction": "Kh\xc3\xb4ng", "error": null}',
    "an answer that is a number": b'{"benchmark": "nums", "id": "nums/0", "prediction": 42, "error": null}',
    "an answer that is a list": b'{"benchmark": "nums", "id": "nums/0", "prediction": ["Kh\xc3\xb4ng"], "error": null}',
    "an answer that is an object": b'{"benchmark": "nums", "id": "nums/0", "prediction": {"text": "C\xc3\xb3"}, "error": null}',
    "an answer that is true": b'{"benchmark": "nums", "id": "nums/0", "prediction": true, "error": null}',
}


def scored_row(run, item_id):
    lines = (run / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    return next(row for row in map(json.loads, lines) if row["id"] == item_id)


@pytest.mark.parametrize("damage", list(LINES_A_SCORING_SKIPS))
def test_a_predictions_line_json_loads_or_a_key_refuses_costs_that_line_never_the_runs_pages(tmp_path, damage):
    """run.py's reader skipped a predictions.jsonl line cut short, but a number of more than 4,300 digits
    (ValueError), a line nested past the parser (RecursionError) or an id or benchmark that is a list or an
    object (unhashable as a key) stopped `vieval score` and answered 500 on the run's own pages. A hand-made
    line whose answer is not text (a number, a list, an object, true) was taken as the item's latest answer
    and stopped `vieval score` with a traceback: the run could not be scored again."""
    runs, benches = bench_and_run(tmp_path, yes_no(f"nums/{i}" for i in range(6)))
    run = runs / "r"
    before = scored_row(run, "nums/0")
    with open(run / "predictions.jsonl", "ab") as f:
        f.write(LINES_A_SCORING_SKIPS[damage] + b"\n")
    score_run(run)
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert [(b["items"], b["answered"]) for b in metrics["benchmarks"]] == [(6, 6)]
    assert scored_row(run, "nums/0") == before  # the model's own answer still stands
    app = web.App(runs, [benches])
    assert app.get_run({}, None, "r")["scored"]
    assert app.get_items({"size": ["200"]}, None, "r")["total"] == 6
    assert app.get_item({"bench": ["nums"], "id": ["nums/0"]}, None, "r")["id"] == "nums/0"
    assert len(app.get_review({}, None, "r")["queue"]) == 6
    assert [r["items"] for r in app.get_compare({"a": ["r"], "b": ["r"]}, None)["rows"]] == [6]


FIELDS_OF_ANOTHER_KIND = {  # vieval writes lang as text, latency_s as seconds and a token count as a whole number
    "a language that is a list": ("lang", ["vi"]),
    "a latency given as text": ("latency_s", "1.2 s"),
    "a latency of Infinity": ("latency_s", float("inf")),
    "a negative latency": ("latency_s", -3.0),
    "a token count given as text": ("completion_tokens", "12"),
    "a token count of Infinity": ("completion_tokens", float("inf")),
}


@pytest.mark.parametrize("damage", list(FIELDS_OF_ANOTHER_KIND))
def test_a_record_field_of_a_kind_vieval_never_writes_counts_as_unknown_never_stops_score(tmp_path, damage):
    """A hand-made record whose answer is text but whose lang is a list, or whose latency or token count is text,
    stopped `vieval score` with a traceback (a dict key, a sort). A latency of Infinity reached metrics.json as
    `Infinity`, which no strict JSON reader takes (the browser's JSON.parse refuses it)."""
    runs, _ = bench_and_run(tmp_path, yes_no(f"nums/{i}" for i in range(6)))
    run = runs / "r"
    first = json.loads((run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    field, value = FIELDS_OF_ANOTHER_KIND[damage]
    with open(run / "predictions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({**first, field: value}, ensure_ascii=False) + "\n")
    score_run(run)

    def refuse(constant):
        raise AssertionError(f"metrics.json holds {constant}, which is no JSON")

    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"), parse_constant=refuse)
    assert [(b["items"], b["answered"]) for b in metrics["benchmarks"]] == [(6, 6)]
    row = scored_row(run, first["id"])
    assert row["answered"]
    if field != "lang":
        assert row[field] is None  # unknown, not a number made up


def test_every_error_kind_a_run_records_has_its_own_reason_and_remedy_on_the_page():
    """A run records error_kind "local" for an item this machine could not build or send (run.py: a media
    path that leaves its folder, a task this vieval does not know, text UTF-8 cannot carry). The page knew
    only the kinds a server causes, and counted those items as plain "failed calls"."""
    import re

    from vieval import run as run_module

    script, en, vi = _tables()
    shown = set(re.findall(r"'(\w+)'", re.search(r"const GAP_KINDS = \[(.*?)\];", script).group(1)))
    source = Path(run_module.__file__).read_text(encoding="utf-8")
    recorded = {"media", "local", "transport", "request", "response", "refused"}
    assert all(f'"{kind}"' in source for kind in recorded), "run.py's error kinds moved: update this list"
    assert recorded <= shown, sorted(recorded - shown)
    assert {"gap.local", "fix.local"} <= set(en) & set(vi)


RUN_FILE_DAMAGES = {  # what json.loads raises on with plain ValueError and RecursionError, not JSONDecodeError
    "a number too long to read": lambda text: text.rstrip()[:-1] + ', "x": ' + "9" * 5000 + "}",
    "nested too deep": lambda text: "[" * 100_000 + "]" * 100_000,
}


@pytest.mark.parametrize("damage", list(RUN_FILE_DAMAGES))
@pytest.mark.parametrize("name", ["run.json", "metrics.json", "review.json"])
def test_a_run_file_json_loads_refuses_reads_as_damaged_never_a_500(tmp_path, server, name, damage):
    """A run's run.json, metrics.json and review.json read as absent while they are damaged (cut short, not
    JSON). But json.loads raises plain ValueError on a number of more than 4,300 digits and RecursionError on
    a file nested a few thousand deep: one such run.json answered 500 on every page (the leaderboard, the
    benchmarks, every run's page, answers and pictures), one such metrics.json on the leaderboard, one such
    review.json on its run's pages."""
    import shutil

    runs, benches = bench_and_run(tmp_path, yes_no(f"nums/{i}" for i in range(4)))
    shutil.copytree(runs / "r", runs / "other")
    review = {"format": 1, "run": "r", "verdicts": {"nums": {"nums/0": {"verdict": "dung", "note": ""}}}}
    (runs / "r" / "review.json").write_text(json.dumps(review), encoding="utf-8")
    f = runs / "r" / name
    f.write_text(RUN_FILE_DAMAGES[damage](f.read_text(encoding="utf-8")), encoding="utf-8")
    port = server(runs, [benches])
    status, board, _ = call(port, "GET", "/api/leaderboard")
    assert status == 200 and {r["name"] for r in board["runs"]} == {"r", "other"}
    status, data, _ = call(port, "GET", "/api/benchmarks")
    assert status == 200 and [b["name"] for b in data["benchmarks"]] == ["nums"]
    status, listed, _ = call(port, "GET", "/api/runs/other/items")
    assert status == 200 and listed["total"] == 4 and call(port, "GET", listed["items"][0]["images"][0])[0] == 200
    unscored = 409 if name == "metrics.json" else 200  # no metrics: nothing to compare
    want = {
        "/api/runs/other": 200,
        "/api/runs/r": 200,
        "/api/runs/r/items": 200,
        "/api/runs/r/review": 200,
        "/api/compare?a=other&b=r": unscored,
        "/api/card?a=other&b=r": unscored,
    }
    assert {path: call(port, "GET", path)[0] for path in want} == want
    status, run, _ = call(port, "GET", "/api/runs/r")
    assert run["scored"] == (name != "metrics.json")
    status, queue, _ = call(port, "GET", "/api/runs/r/review")
    assert queue["unreadable"] == (name == "review.json")
    verdict = {"benchmark": "nums", "id": "nums/1", "verdict": "sai"}
    assert call(port, "POST", "/api/runs/r/review", verdict)[0] == (409 if name == "review.json" else 200)


# --- a damaged run.json ----------------------------------------------------------------------------


def test_a_run_json_whose_benchmarks_are_not_a_list_breaks_no_other_page(tmp_path, server):
    """Every page that finds a benchmark's folder reads every run's run.json: one whose "benchmarks" was a
    number (another tool's run.json in the runs folder, an edit) answered 500 on the benchmarks page, every
    run's page and answers, and every picture; an entry naming its benchmark with a list broke its run."""
    import shutil

    runs, benches = bench_and_run(tmp_path, yes_no(f"nums/{i}" for i in range(4)))
    for name, damage in (("count", 5), ("flag", True), ("listed-name", None)):
        shutil.copytree(runs / "r", runs / name)
        meta = json.loads((runs / name / "run.json").read_text(encoding="utf-8"))
        if damage is None:
            meta["benchmarks"][0]["name"] = ["nums"]
        else:
            meta["benchmarks"] = damage
        (runs / name / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    port = server(runs, [benches])
    status, data, _ = call(port, "GET", "/api/benchmarks")
    assert status == 200 and [b["name"] for b in data["benchmarks"]] == ["nums"]
    status, listed, _ = call(port, "GET", "/api/runs/r/items")
    assert status == 200 and listed["total"] == 4
    assert call(port, "GET", listed["items"][0]["images"][0])[0] == 200
    for name in ("r", "count", "flag", "listed-name"):
        status, run, _ = call(port, "GET", f"/api/runs/{name}")
        assert status == 200 and run["scored"], name
        assert call(port, "GET", f"/api/runs/{name}/items")[0] == 200, name
        assert call(port, "GET", f"/api/runs/{name}/review")[0] == 200, name
    assert call(port, "GET", "/api/leaderboard")[0] == 200


# --- byte ranges -----------------------------------------------------------------------------------


def test_a_byte_range_with_a_number_too_long_for_int_is_answered_never_a_500(tmp_path, server):
    """int() refuses a string of more than 4,300 digits: a Range header with one answered 500 and logged a
    stack trace. Such a number is past the end of any file: a start there is unsatisfiable (416), an end
    there is the file's last byte, a suffix that long is the whole file."""
    runs, benches = bench_and_run(tmp_path, yes_no(["nums/0"]))
    port = server(runs, [benches])
    url = call(port, "GET", "/api/runs/r/items")[1]["items"][0]["images"][0]
    whole = call(port, "GET", url)[1]
    huge = "9" * 5000
    status, _, r = call(port, "GET", url, headers={"Range": f"bytes={huge}-"})
    assert status == 416 and r.getheader("Content-Range") == f"bytes */{len(whole)}"
    for rng in (f"bytes=0-{huge}", f"bytes=-{huge}"):
        status, body, r = call(port, "GET", url, headers={"Range": rng})
        assert (
            status == 206 and body == whole and r.getheader("Content-Range") == f"bytes 0-{len(whole) - 1}/{len(whole)}"
        )
    status, body, _ = call(port, "GET", url, headers={"Range": "bytes=2-5"})
    assert status == 206 and body == whole[2:6]
    zeros = "0" * 30  # leading zeros name the same position (RFC 9110 allows them), however many
    status, body, _ = call(port, "GET", url, headers={"Range": f"bytes={zeros}2-{zeros}5"})
    assert status == 206 and body == whole[2:6]
    status, body, _ = call(port, "GET", url, headers={"Range": f"bytes=-{zeros}3"})
    assert status == 206 and body == whole[-3:]


# --- the page's two word tables ----------------------------------------------------------------------


def _tables():
    """The page's English and Vietnamese word tables, read from app.js: {key: text} each."""
    import re

    script = (Path(web.__file__).parent / "static" / "app.js").read_text(encoding="utf-8")
    en = re.search(r"\n    en: \{\n(.*?)\n    \},\n    vi: \{\n", script, re.S)
    vi = re.search(r"\n    vi: \{\n(.*?)\n    \},\n  \};\n", script, re.S)
    assert en and vi, "app.js's I18N tables moved: update this reader"
    pair = re.compile(r"'([\w.]+)':\s*'((?:[^'\\]|\\.)*)'")

    def table(block):
        entries = pair.findall(block)
        assert len(entries) == len({k for k, _ in entries}), "a key twice in one table"
        return dict(entries)

    return script, table(en.group(1)), table(vi.group(1))


def test_the_pages_english_and_vietnamese_words_have_the_same_keys_and_placeholders():
    """A key one table lacks shows the other language (or the bare key) mid-sentence, and a placeholder one
    side lacks prints "{n}" or drops a number: both tables must name the same keys and the same {fields}."""
    import re

    script, en, vi = _tables()
    assert len(en) > 300 and set(en) == set(vi), (sorted(set(en) - set(vi)), sorted(set(vi) - set(en)))

    def fields(text):
        return sorted(re.findall(r"\{(\w+)\}", text))

    assert {k: fields(en[k]) for k in en if fields(en[k]) != fields(vi[k])} == {}
    used = set(re.findall(r"\bt\('([\w.]+)'[,)]", script))
    assert used and used <= set(en), sorted(used - set(en))
    # Keys built at run time: every value the page or the API can give them.
    js_list = {
        name: re.findall(r"'(\w+)'", re.search(rf"const {name} = \[(.*?)\];", script).group(1))
        for name in ("STATUSES", "RUNGS", "GAP_KINDS")
    }
    built = {f"status.{s}" for s in js_list["STATUSES"]} | {f"rung.{r}" for r in [*js_list["RUNGS"], "fold"]}
    for kind in [*js_list["GAP_KINDS"], "other", "notAsked", "noRollout"]:
        built |= {f"gap.{kind}", f"fix.{kind}"}
    states = {
        *web.ACTIVE,
        "done",
        "failed",
        "stopped",
        "interrupted",
        "incomplete",
        "unscored",
        "unfinished",
        "stale",
        "newer",
    }
    built |= (
        {f"st.{s}" for s in states}
        | {f"why.{n}" for n in range(8)}
        | {f"verdict.{v}" for v in ("better", "worse", "same")}
    )
    built |= {f"langname.{x}" for x in ("vi", "en", "mixed", "other", "short")}
    assert built <= set(en), sorted(built - set(en))


def test_a_metrics_json_benchmark_the_pages_cannot_read_is_left_out_never_the_leaderboard(tmp_path, server):
    """The leaderboard reads every run's metrics.json: one entry whose primary, format, language or latency
    was not an object (another tool's {"primary": "accuracy"}, {"format": "json"}) or whose benchmark was not
    named by text answered 500 for every run."""
    import shutil

    runs, benches = bench_and_run(tmp_path, yes_no(f"nums/{i}" for i in range(4)))
    shutil.copytree(runs / "r", runs / "foreign")
    mf = runs / "foreign" / "metrics.json"
    m = json.loads(mf.read_text(encoding="utf-8"))
    good = m["benchmarks"][0]
    m["benchmarks"] = [
        {**good, "primary": "accuracy"},
        {**good, "benchmark": {"name": "nums"}},
        {**good, "benchmark": ["nums"]},
        {**good, "format": "json"},
        {**good, "language": "vi"},
        {**good, "latency": 1.2},
        "not an entry",
        good,
    ]
    mf.write_text(json.dumps(m), encoding="utf-8")
    port = server(runs, [benches])
    status, board, _ = call(port, "GET", "/api/leaderboard")
    assert status == 200 and {r["name"]: list(r["benchmarks"]) for r in board["runs"]} == {
        "r": ["nums"],
        "foreign": ["nums"],
    }
    status, run, _ = call(port, "GET", "/api/runs/foreign")
    assert status == 200 and [b["benchmark"] for b in run["benchmarks"]] == ["nums"]
    for path in ("/api/compare?a=r&b=foreign", "/api/card?a=r&b=foreign", "/api/runs/foreign/items"):
        assert call(port, "GET", path)[0] == 200, path


def test_an_unscored_runs_page_says_why_items_have_no_answer_as_a_scored_one_does():
    """`import-gym` scores only with --score: an imported run is unscored, and its page said "N not asked ...
    run it again to ask the rest" for items with no Gym rollout. A Gym run calls them "no Gym rollout"
    (CHANGELOG); the unscored page now lists the same reasons, from the run's source, as the scored one."""
    import re

    script, en, vi = _tables()
    unscored = re.search(r"\n    if \(!run\.scored\) \{\n(.*?)\n      return;\n    \}\n", script, re.S)
    assert unscored, "pageRun's unscored branch moved: update this reader"
    assert "gapParts(" in unscored.group(1) and "m.source" in unscored.group(1)
    assert "'run.incomplete'" not in script  # the sentence that called every missing item "not asked"


def test_a_json_body_python_cannot_read_is_a_400_never_a_500(tmp_path, server):
    """A body that is not JSON answers 400, but json.loads raises plain ValueError for an integer longer than
    4,300 digits and RecursionError for a body nested a few thousand deep: both answered 500 and logged a
    stack trace."""
    runs, benches = bench_and_run(tmp_path, yes_no(["nums/0"]))
    port = server(runs, [benches])
    for raw in (
        b'{"id": ' + b"9" * 5000 + b"}",
        b"[" * 100_000 + b"]" * 100_000,
        b'{"a":' * 50_000 + b"1" + b"}" * 50_000,
    ):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("POST", "/api/runs/r/review", body=raw, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        body = json.loads(r.read())
        conn.close()
        assert r.status == 400 and "JSON" in body["error"], (raw[:20], r.status, body)


def test_an_endpoints_file_json_loads_refuses_is_named_in_one_line_never_a_traceback(tmp_path, capsys):
    """`serve --endpoints FILE` names a file that is not JSON in one line (exit 2). json.loads raises plain
    ValueError for a number of more than 4,300 digits (the line did not name the file) and RecursionError
    for a file nested a few thousand deep (a traceback)."""
    from vieval.cli import main as cli

    f = tmp_path / "endpoints.json"
    for text in ('{"gpu": {"url": "http://gpu-7:8000/v1", "n": ' + "9" * 5000 + "}}", "[" * 100_000 + "]" * 100_000):
        f.write_text(text, encoding="utf-8")
        assert cli(["serve", "--runs", str(tmp_path / "runs"), "--port", "0", "--endpoints", str(f)]) == 2
        assert f"--endpoints {f}: " in capsys.readouterr().err


ODD_CARDS = {
    "naming it with a number": json.dumps({"name": 2024, "title": "Numbered"}),
    "nested too deep to read": "[" * 100_000 + "]" * 100_000,
}


@pytest.mark.parametrize("card", list(ODD_CARDS))
def test_a_benchmark_card_the_registry_cannot_key_or_read_is_left_out_never_every_page(tmp_path, server, card):
    """The registry keys each benchmark folder by its name: a card saying {"name": 2024} raised TypeError
    there, and a card nested a few thousand deep raised RecursionError (its guard caught OSError and
    ValueError only). Every page that finds a benchmark's folder (the benchmarks page, each run's answers,
    every picture) answered 500. Like an unreadable card, each is left out until it is fixed."""
    runs, benches = bench_and_run(tmp_path, yes_no(["nums/0"]))
    odd = benches / "odd"
    odd.mkdir()
    (odd / "benchmark.json").write_text(ODD_CARDS[card], encoding="utf-8")
    (odd / "test.jsonl").write_text(json.dumps(yes_no(["n/0"])[0]) + "\n", encoding="utf-8")
    port = server(runs, [benches])
    status, data, _ = call(port, "GET", "/api/benchmarks")
    assert status == 200 and [b["name"] for b in data["benchmarks"]] == ["nums"]
    status, listed, _ = call(port, "GET", "/api/runs/r/items")
    assert status == 200 and call(port, "GET", listed["items"][0]["images"][0])[0] == 200


SPLIT_DAMAGES = {
    "a line cut short": '{"id": "nums/9", "task": "yes_no", "question": "Có',
    "a number too long to read": '{"id": "nums/9", "task": "yes_no", "n": ' + "9" * 5000 + "}",
    "a line nested too deep": "[" * 100_000 + "]" * 100_000,
}


@pytest.mark.parametrize("damage", list(SPLIT_DAMAGES))
def test_a_damaged_line_in_a_benchmarks_split_costs_its_items_never_a_500(tmp_path, server, damage):
    """A run's pages read its benchmark's split for each answer's question and pictures, and leave them out
    while the split cannot be read. A line nested a few thousand deep raised RecursionError instead: 500 on
    every run of the benchmark, its answers and review, its pictures and a new run of it. And the census
    answered 500 for any damaged line; it now says which file cannot be read."""
    runs, benches = bench_and_run(tmp_path, yes_no(f"nums/{i}" for i in range(4)))
    port = server(runs, [benches])
    picture = call(port, "GET", "/api/runs/r/items")[1]["items"][0]["images"][0]
    key = call(port, "GET", "/api/benchmarks")[1]["benchmarks"][0]["key"]
    assert call(port, "GET", f"/api/benchmarks/{key}/census")[0] == 200
    with open(benches / "nums" / "test.jsonl", "a", encoding="utf-8") as f:
        f.write(SPLIT_DAMAGES[damage] + "\n")
    pages = ("/api/runs/r", "/api/runs/r/items", "/api/runs/r/review", "/api/benchmarks", "/api/leaderboard")
    assert {p: call(port, "GET", p)[0] for p in pages} == dict.fromkeys(pages, 200)
    assert call(port, "GET", picture)[0] == 404  # a split it cannot read names no picture until it is fixed
    status, err, _ = call(port, "GET", f"/api/benchmarks/{key}/census")
    assert status == 409 and err["error"].startswith("nums: test.jsonl cannot be read: "), err
    status, err, _ = call(port, "POST", "/api/runs", {"name": "fresh", "benchmarks": [key]})
    assert status == 400 and err["error"].startswith("nums: "), err
