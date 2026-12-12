"""Small hardening of the second production-readiness pass: an unauthenticated health route that says nothing
else, media served only when a benchmark's items name them, a configurable cap on jobs at once, review
sheets safe from spreadsheet formulas, and no credentials in a URL run.json stores. Synthetic data only."""

import csv
import http.client
import json
import shutil
import threading
import time
from urllib.parse import quote

import pytest

from vieval import sim, web
from vieval.cli import build_parser
from vieval.data import write_benchmark
from vieval.demo import build_demo_benches
from vieval.run import Endpoint, solid_png

TOKEN = "s3cret-token-for-hardening"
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
def server(tmp_path):
    made = []

    def make(runs, benches=(), **kw):
        srv = web.make_server(runs, benches, port=0, **kw)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        made.append(srv)
        return srv

    yield make
    for srv in made:
        srv.shutdown()
        srv.server_close()


def test_the_health_route_needs_no_token_and_says_nothing_else(tmp_path, server):
    srv = server(tmp_path / "runs", token=TOKEN)
    port = srv.server_address[1]
    status, body, r = call(port, "GET", "/healthz")
    assert (status, body) == (200, {"status": "ok"}) and r.getheader("Cache-Control") == "no-store"
    assert r.getheader("Set-Cookie") is None and r.getheader("X-Content-Type-Options") == "nosniff"
    assert call(port, "GET", "/healthz", headers={"Host": "rebound.example"})[:2] == (200, {"status": "ok"})
    status, body, r = call(port, "GET", "/healthz?token=" + TOKEN)
    assert status == 200 and r.getheader("Set-Cookie") is None  # no exchange: the token buys nothing here
    status, body, _ = call(port, "HEAD", "/healthz")
    assert status == 200 and body == b""
    assert call(port, "POST", "/healthz", {})[0] == 405
    assert call(port, "GET", "/api/info")[0] == 401  # everything else still needs the token
    srv.app.closing = True
    assert call(port, "GET", "/healthz")[:2] == (503, {"status": "stopping"})
    srv.app.closing = False
    shutil.rmtree(tmp_path / "runs")
    assert call(port, "GET", "/healthz")[:2] == (503, {"status": "unavailable"})


def test_media_are_only_the_files_a_benchmarks_items_name(tmp_path, server):
    shared = tmp_path / "shared"  # a clip collection kept once, outside the benchmark folder (media_root)
    (shared / "cam").mkdir(parents=True)
    for name in ("used.mp4", "other.mp4"):
        (shared / "cam" / name).write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\0" * 64)
    clips = tmp_path / "bench" / "clips"
    item = {"id": "clips/0", "task": "yes_no", "question": "Có xe không?", "video": "cam/used.mp4", "answers": ["Có"]}
    write_benchmark(clips, {"name": "clips", "media_root": "../../shared"}, {"test": [item]})
    pics = tmp_path / "bench" / "pics"
    (pics / "media").mkdir(parents=True)
    for name in ("a.png", "unlisted.png"):
        (pics / "media" / name).write_bytes(solid_png())
    shot = {
        "id": "pics/0",
        "task": "yes_no",
        "question": "Có người không?",
        "image": ["media/a.png"],
        "answers": ["Có"],
    }
    write_benchmark(pics, {"name": "pics"}, {"test": [shot]})
    srv = server(tmp_path / "runs", [tmp_path / "bench"])
    port = srv.server_address[1]
    keys = {ref.bench.name: ref.key for ref in srv.app.registry().values()}
    assert call(port, "GET", f"/media/{keys['clips']}/cam/used.mp4")[0] == 200
    assert call(port, "GET", f"/media/{keys['pics']}/media/a.png")[0] == 200
    assert call(port, "GET", f"/media/{keys['clips']}/cam/other.mp4")[0] == 404  # in media_root, named by no item
    assert call(port, "GET", f"/media/{keys['pics']}/media/unlisted.png")[0] == 404
    assert call(port, "GET", f"/media/{keys['clips']}/media/a.png")[0] == 404  # another benchmark's
    write_benchmark(
        clips,
        {"name": "clips", "media_root": "../../shared"},
        {"test": [item, {**item, "id": "clips/1", "video": "cam/other.mp4"}]},
    )
    assert call(port, "GET", f"/media/{keys['clips']}/cam/other.mp4")[0] == 200  # named now: served


def test_serve_caps_the_jobs_at_once_with_max_jobs(tmp_path):
    benches = build_demo_benches(tmp_path / "bench")
    hang = sim.SimModel(benches, seed=1)
    srv = sim.start(hang)
    gate = threading.Event()
    real = hang.answer
    hang.answer = lambda body: (gate.wait(10), real(body))[1]  # every answer waits for the gate
    try:
        app = web.App(tmp_path / "runs", [tmp_path / "bench"], max_jobs=1)
        key = next(k for k, ref in app.registry().items() if ref.bench.name == "demo-exam")
        form = {"server": sim.url(srv), "model": sim.MODEL_ID, "benchmarks": [key], "limit": 2}
        assert app.post_runs({}, {**form, "name": "first"})[0] == 202
        with pytest.raises(web.ApiError) as refused:
            app.post_runs({}, {**form, "name": "second"})
        assert refused.value.status == 429 and "1 jobs" in str(refused.value)
    finally:
        gate.set()
        app.shutdown(grace=10)
        srv.shutdown()
        srv.server_close()
    assert build_parser().parse_args(["serve", "--runs", "r", "--max-jobs", "5"]).max_jobs == 5
    with pytest.raises(SystemExit):
        build_parser().parse_args(["serve", "--runs", "r", "--max-jobs", "0"])


def test_review_sheets_never_start_a_cell_with_a_formula(tmp_path):
    from vieval.report import load_run, review_sheet
    from vieval.run import run_benchmarks
    from vieval.score import score_run

    root = tmp_path / "bench" / "sheet"
    (root / "media").mkdir(parents=True)
    (root / "media" / "a.png").write_bytes(solid_png())
    risky = ['=HYPERLINK("http://x")', "+1", "-2+3", "@SUM(A1)", "\tlead", "\rlead", "plain"]
    items = [
        {"id": f"=id{i}", "task": "short", "question": q, "image": "media/a.png", "answers": [q]}
        for i, q in enumerate(risky)
    ]
    bench = write_benchmark(root, {"name": "sheet"}, {"test": items})
    model = sim.SimModel([bench], seed=1)
    model.answer = lambda body: "=1+1"
    srv = sim.start(model)
    try:
        run_benchmarks([bench], Endpoint(url=sim.url(srv)), tmp_path / "run", lang="vi", **QUIET)
    finally:
        srv.shutdown()
        srv.server_close()
    score_run(tmp_path / "run")
    review_sheet(load_run(tmp_path / "run"), tmp_path / "review.csv")
    with open(tmp_path / "review.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(risky)
    for row in rows:
        for column, cell in row.items():
            assert not cell or cell[0] not in "=+-@\t\r", (column, cell)
    by_question = {row["question"]: row for row in rows}
    assert '\'=HYPERLINK("http://x")' in by_question and "plain" in by_question
    assert all(row["answer"] == "'=1+1" and row["id"].startswith("'=id") for row in rows)


def test_run_json_never_stores_credentials_in_a_url(tmp_path):
    benches = build_demo_benches(tmp_path / "bench")
    srv = sim.start(sim.SimModel(benches, seed=1))
    port = srv.server_address[1]
    try:
        from vieval.run import run_benchmarks

        url = f"http://user:pa55word@127.0.0.1:{port}/v1?api_key=sk-in-the-url&region=vn"
        run_benchmarks(
            [benches[1]], Endpoint(url=url, model=sim.MODEL_ID), tmp_path / "run", lang="vi", limit=2, **QUIET
        )
    finally:
        srv.shutdown()
        srv.server_close()
    text = (tmp_path / "run" / "run.json").read_text(encoding="utf-8")
    assert "pa55word" not in text and "user:" not in text and "sk-in-the-url" not in text
    assert json.loads(text)["endpoint"] == f"http://127.0.0.1:{port}/v1?api_key=[redacted]&region=vn"


# --- from the independent reviews ------------------------------------------------------------------


def test_no_model_server_address_carries_credentials_a_query_or_a_fragment(tmp_path, server, capsys):
    from vieval.cli import main as cli

    port = server(tmp_path / "runs").server_address[1]
    for far in ("http://127.0.0.1:9/v1?api_key=sk-1", "http://127.0.0.1:9/v1#k", "http://u:p@127.0.0.1:9/v1"):
        status, body, _ = call(port, "POST", "/api/models", {"server": far})
        assert status == 400 and "sk-1" not in json.dumps(body), far
        with pytest.raises(ValueError):
            web.parse_endpoints([f"x={far}"], None)
        with pytest.raises(SystemExit) as refused:
            cli(["doctor", "--server", far])
        assert refused.value.code == 2
    assert "sk-1" not in capsys.readouterr().err


def test_the_health_probe_follows_no_redirect_and_opens_only_http(tmp_path, capsys):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from vieval.cli import main as cli

    seen = []

    class Redirect(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            seen.append(self.path)
            target = "/healthz-elsewhere" if self.path == "/healthz" else None
            self.send_response(302 if target else 200)
            self.send_header("Location", target or "")
            self.send_header("Content-Length", "15")
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert cli(["health", "--url", f"http://127.0.0.1:{srv.server_address[1]}/healthz"]) == 1
        assert seen == ["/healthz"]  # the 302 is an answer, not a place to go
    finally:
        srv.shutdown()
        srv.server_close()
    with pytest.raises(SystemExit):
        cli(["health", "--url", (tmp_path / "x").as_uri()])


def test_a_token_is_at_least_16_characters():
    with pytest.raises(ValueError, match="16"):
        web.check_bind("127.0.0.1", "fifteen-chars-x")
    web.check_bind("127.0.0.1", "sixteen-chars-xy")


def test_a_user_is_named_only_after_the_request_is_let_in_and_only_with_plain_characters(tmp_path, server):
    import io

    from vieval import logs

    buf = io.StringIO()
    logs.setup("info", "json", stream=buf)
    try:
        port = server(tmp_path / "runs", token=TOKEN, user_header="X-Remote-User").server_address[1]
        bearer = {"Authorization": f"Bearer {TOKEN}"}
        assert call(port, "GET", "/api/info?n=1", headers={"X-Remote-User": "mallory"})[0] == 401
        assert call(port, "GET", "/api/info?n=2", headers={**bearer, "X-Remote-User": 'eve" GET /x 200'})[0] == 200
        assert call(port, "GET", "/api/info?n=3", headers={**bearer, "X-Remote-User": "user@example.com"})[0] == 200
        deadline = time.time() + 5
        while buf.getvalue().count("vieval.access") < 3 and time.time() < deadline:
            time.sleep(0.02)
    finally:
        logs.reset()
    # Each request's thread writes its record after the answer has gone, so the records can come
    # in any order: match them by the request they name, never by their place in the log.
    records = [r for r in map(json.loads, buf.getvalue().splitlines()) if r["logger"] == "vieval.access"]
    users = {r["path"]: (r["status"], r["user"]) for r in records}
    assert len(records) == 3
    assert users == {
        "/api/info?n=1": (401, None),
        "/api/info?n=2": (200, None),
        "/api/info?n=3": (200, "user@example.com"),
    }


def test_a_review_file_with_a_damaged_benchmark_entry_is_refused_not_a_500(tmp_path, server):
    from vieval.demo import main as demo_main

    assert demo_main(tmp_path / "demo", progress=lambda *_: None) == 0
    run = tmp_path / "demo" / "runs" / "round-1"
    port = server(tmp_path / "demo" / "runs", [tmp_path / "demo" / "bench"]).server_address[1]
    q = call(port, "GET", "/api/runs/round-1/review")[1]["queue"][0]
    (run / "review.json").write_text(json.dumps({"verdicts": {q["benchmark"]: ["not", "a", "map"]}}), encoding="utf-8")
    status, body, _ = call(
        port, "POST", "/api/runs/round-1/review", {"benchmark": q["benchmark"], "id": q["id"], "verdict": "dung"}
    )
    assert status == 409 and "review.json" in body["error"]


def test_media_named_with_a_dot_segment_or_in_another_unicode_form_are_still_served(tmp_path, server):
    import unicodedata

    root = tmp_path / "bench" / "dots"
    (root / "media").mkdir(parents=True)
    nfc = unicodedata.normalize("NFC", "ảnh.png")
    (root / "media" / nfc).write_bytes(solid_png())
    items = [
        {"id": "dots/0", "task": "yes_no", "question": "Có không?", "image": "./media/" + nfc, "answers": ["Có"]},
        {
            "id": "dots/1",
            "task": "yes_no",
            "question": "Có không?",
            "image": "media/" + unicodedata.normalize("NFD", "ảnh.png"),
            "answers": ["Có"],
        },
    ]
    write_benchmark(root, {"name": "dots"}, {"test": items})
    srv = server(tmp_path / "runs", [tmp_path / "bench"])
    key = next(iter(srv.app.registry()))
    port = srv.server_address[1]
    # A browser drops the "./"; the second item names the file in NFD, the request asks in NFC.
    assert call(port, "GET", f"/media/{key}/media/{quote(nfc)}")[0] == 200
    assert web._media_rel("./media/" + unicodedata.normalize("NFD", "ảnh.png")) == "media/" + nfc
    assert call(port, "GET", f"/media/{key}/media/other.png")[0] == 404
