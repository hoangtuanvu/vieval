"""The web app (`python -m vieval serve`): its JSON API, media, access rules, a run started from the
page, the native reviewer and the progress card. Synthetic data only; the model is vieval.sim."""

import csv
import http.client
import json
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote, urlencode

import pytest

from vieval import __version__, sim, web
from vieval.bundle import pack
from vieval.cli import main as cli
from vieval.data import load_benchmark, write_benchmark
from vieval.demo import main as demo_main
from vieval.report import load_run, progress_card, review_sheet
from vieval.run import Endpoint, run_benchmarks, solid_png
from vieval.score import score_run
from vieval.stats import detectable, half_width

TOKEN = "s3cret-token-for-tests"
QUIET = dict(progress=lambda *_: None)


def serve(runs, benches, token=None):
    srv = web.make_server(runs, benches, port=0, token=token)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def call(port, method, path, body=None, headers=None, raw=None):
    """One request with the standard library; JSON answers come back parsed."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    hdrs = dict(headers or {})
    data = raw
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn.request(method, path, body=data, headers=hdrs)
    r = conn.getresponse()
    payload = r.read()
    conn.close()
    is_json = (r.getheader("Content-Type") or "").startswith("application/json")
    return r.status, (json.loads(payload) if is_json else payload), r


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The demo's three benchmarks and two runs, a camera set whose items carry meta, and one server."""
    base = tmp_path_factory.mktemp("web")
    assert demo_main(base / "demo", **QUIET) == 0
    runs, bench_dir = base / "demo" / "runs", base / "demo" / "bench"
    root = bench_dir / "cam"
    (root / "media").mkdir(parents=True)
    (root / "media" / "a.png").write_bytes(solid_png())
    items = [
        {
            "id": f"cam/{i}",
            "task": "yes_no",
            "question": f"Có sự cố {i} không?",
            "image": "media/a.png",
            "answers": ["Có"],
            "meta": {"event": ["fight", "sidewalk"][i % 2]},
        }
        for i in range(20)
    ]
    cam = write_benchmark(root, {"name": "cam", "title": "Camera (invented)"}, {"test": items})
    model = sim.SimModel([cam], seed=3)
    srv = sim.start(model)
    try:
        run_benchmarks([cam], Endpoint(url=sim.url(srv)), runs / "cam-run", lang="vi", **QUIET)
    finally:
        srv.shutdown()
        srv.server_close()
    score_run(runs / "cam-run")
    app = serve(runs, [bench_dir])
    yield {"base": base, "runs": runs, "bench": bench_dir, "port": app.server_address[1]}
    app.shutdown()
    app.server_close()


def items(site, run="round-0", **q):
    status, data, _ = call(site["port"], "GET", f"/api/runs/{run}/items?" + urlencode(q))
    assert status == 200, data
    return data


def test_the_leaderboard_lists_every_run_with_its_fair_score_and_interval(site):
    status, data, _ = call(site["port"], "GET", "/api/leaderboard")
    assert status == 200
    runs = {r["name"]: r for r in data["runs"]}
    assert {"round-0", "round-1", "cam-run"} <= set(runs)
    cell = runs["round-1"]["benchmarks"]["demo-scene-text"]
    assert cell["fair_low"] <= cell["fair"] <= cell["fair_high"] and cell["items"] == 24 and "official" in cell
    assert runs["round-1"]["status"] == "done" and runs["round-1"]["model"] == "simulated-round-1"
    assert {"demo-scene-text", "demo-exam", "demo-camera", "cam"} <= {c["name"] for c in data["benchmarks"]}


def test_a_run_shows_its_ladder_language_health_and_meta_slices(site):
    port = site["port"]
    status, run, _ = call(port, "GET", "/api/runs/round-1")
    assert status == 200 and run["scored"] and run["meta"]["model"] == "simulated-round-1"
    scene = {b["benchmark"]: b for b in run["benchmarks"]}["demo-scene-text"]
    assert set(scene["ladders"]["exact"]) == {"raw", "nfc", "basic", "tone", "iy", "number", "fold"}
    assert scene["language"]["checked"] > 0 and "p50_s" in scene["latency"] and "unparsed" in scene["format"]
    assert scene["found"] and scene["key"] and scene["by_task"]["short"]["n"] == 24
    status, cam, _ = call(port, "GET", "/api/runs/cam-run")
    (field,) = cam["benchmarks"][0]["slices"]
    assert field["field"] == "event" and {v["value"]: v["n"] for v in field["values"]} == {"fight": 10, "sidewalk": 10}
    assert call(port, "GET", "/api/runs/no-such-run")[0] == 404


def test_items_filter_by_benchmark_and_status_search_and_page(site):
    everything = items(site, bench="demo-scene-text", size=200)
    assert everything["total"] == 24 and len(everything["items"]) == 24
    page = items(site, bench="demo-scene-text", size=5, page=2)
    assert (page["page"], page["pages"], page["total"]) == (2, 5, 24)
    assert [i["id"] for i in page["items"]] == [i["id"] for i in everything["items"][5:10]]
    assert items(site, bench="demo-scene-text", size=5, page=99)["page"] == 5  # past the end: the last page
    counts = everything["counts"]
    assert counts["all"] == 24 and counts["wrong"] + counts["right"] == 24
    wrong = items(site, bench="demo-scene-text", status="wrong", size=200)["items"]
    assert len(wrong) == counts["wrong"] and all(i["fair"] < 0.5 for i in wrong)
    assert all(i["fair"] >= 0.5 for i in items(site, bench="demo-scene-text", status="right", size=200)["items"])
    differ = items(site, status="differ", size=200)["items"]
    assert all(abs(i["official"] - i["fair"]) > 1e-9 for i in differ)
    diacritics = items(site, status="diacritics", size=200)["items"]
    assert diacritics and all(i["diacritic_only"] for i in diacritics)
    for i in items(site, status="language", size=200)["items"]:
        assert i["leaks"] or (i["lang_ref"] == "vi" and i["lang_answer"] in ("mixed", "en", "other"))
    assert all(i["answered"] and i["parsed"] is False for i in items(site, status="unparsed", size=200)["items"])
    first = everything["items"][0]
    assert first["images"][0].startswith("/media/") and first["question"] and first["answers"]
    assert "_hay" not in first and "rank" in first and first["why"]


def test_search_ignores_accents_typed_without_them_and_keeps_them_otherwise(site):
    full = items(site, size=200)["items"]

    def hay(i):
        return unicodedata.normalize(
            "NFC", "\n".join([i["id"], i["question"], *i["answers"], i["prediction"] or ""])
        ).casefold()

    plain = {i["id"] for i in items(site, q="thuy", size=200)["items"]}
    assert plain == {i["id"] for i in full if "thuy" in web._fold(hay(i))}
    assert {"demo-scene-text/test/0001", "demo-scene-text/test/0012"} <= plain  # "Thuỷ sản" and "Thủy Nguyên"
    exact = {i["id"] for i in items(site, q="Thủy", size=200)["items"]}
    assert exact == {i["id"] for i in full if "thủy" in hay(i)} and exact < plain
    assert items(site, q="không có từ này")["total"] == 0


def test_bad_item_queries_are_refused_with_a_message(site):
    port = site["port"]
    for query in ("status=bogus", "page=0", "size=1000", "bench=nope", "page=x"):
        status, body, _ = call(port, "GET", f"/api/runs/round-0/items?{query}")
        assert status == 400 and body["error"]
    item = items(site, bench="demo-scene-text", size=1)["items"][0]
    status, d, _ = call(port, "GET", f"/api/runs/round-0/item?bench=demo-scene-text&id={quote(item['id'], safe='')}")
    assert status == 200 and d["prompt"].startswith(d["question"]) and "exact" in d["ladder"]
    assert call(port, "GET", "/api/runs/round-0/item?bench=demo-scene-text&id=nope")[0] == 404
    assert call(port, "GET", "/api/runs/round-0/item")[0] == 400


def test_compare_pairs_the_items_and_lists_those_that_flipped(site):
    port = site["port"]
    status, data, _ = call(port, "GET", "/api/compare?a=round-0&b=round-1")
    assert status == 200
    rows = {r["benchmark"]: r for r in data["rows"]}
    assert set(rows) == {"demo-scene-text", "demo-exam", "demo-camera"}
    for r in rows.values():
        assert r["verdict"] in ("better", "worse", "same") and r["low"] <= r["diff"] <= r["high"] and 0 <= r["p"] <= 1
        assert r["b_mean"] - r["a_mean"] == pytest.approx(r["diff"]) and r["detectable"] > 0
    fair_a = {(i["benchmark"], i["id"]): i["fair"] for i in items(site, "round-0", size=200)["items"]}
    fair_b = {(i["benchmark"], i["id"]): i["fair"] for i in items(site, "round-1", size=200)["items"]}
    for f in data["flips"]:
        for e in f["a_right_b_wrong"]:
            assert fair_a[(f["benchmark"], e["id"])] >= 0.5 > fair_b[(f["benchmark"], e["id"])]
            assert e["images"][0].startswith("/media/") and e["question"]
        for e in f["b_right_a_wrong"]:
            assert fair_b[(f["benchmark"], e["id"])] >= 0.5 > fair_a[(f["benchmark"], e["id"])]
    flipped = sum(1 for k in fair_a if (fair_a[k] >= 0.5) != (fair_b[k] >= 0.5))
    assert sum(f["a_right_b_wrong_total"] + f["b_right_a_wrong_total"] for f in data["flips"]) == flipped > 0
    assert call(port, "GET", "/api/compare?a=round-0")[0] == 400
    # The API keeps the machine value; the page and the card say what it means.
    same = call(port, "GET", "/api/compare?a=round-1&b=round-1")[1]["rows"]
    assert same and {r["verdict"] for r in same} == {"same"}
    script = (Path(web.__file__).parent / "static" / "app.js").read_text(encoding="utf-8")
    assert "'verdict.same': 'no evidence of a change'" in script
    card = call(port, "GET", "/api/card?a=round-1&b=round-1")[1]["markdown"]
    assert "| no evidence of a change |" in card and "| same |" not in card
    # Two runs generated alike: no settings to warn about; the page shows the list when there is one.
    assert call(port, "GET", "/api/compare?a=round-0&b=round-1")[1]["settings"] == []
    assert "data.settings" in script and "'cmp.settings'" in script
    assert call(port, "GET", "/api/compare?a=round-0&b=nope")[0] == 404


def test_benchmarks_census_and_power(site):
    port = site["port"]
    status, data, _ = call(port, "GET", "/api/benchmarks")
    assert status == 200
    benches = {b["name"]: b for b in data["benchmarks"]}
    assert {"demo-scene-text", "demo-exam", "demo-camera", "cam"} <= set(benches)
    scene = benches["demo-scene-text"]
    assert scene["title"] == "Demo: scene text (invented)" and scene["licence"] == "CC0" and scene["official"]
    assert scene["splits"] == [{"name": "test", "items": 24}] and scene["listed"] and not scene["text_only"]
    assert {"round-0", "round-1"} <= set(scene["used_by"]) and scene["power"]["items"] == 24
    status, c, _ = call(port, "GET", f"/api/benchmarks/{scene['key']}/census")
    assert status == 200 and c["census"]["text_items"] == 24 and {"tone", "iy", "ceiling_loss"} <= set(c["census"])
    assert call(port, "GET", f"/api/benchmarks/{scene['key']}/census?split=nope")[0] == 400
    assert call(port, "GET", "/api/benchmarks/nope/census")[0] == 404
    status, p, _ = call(port, "GET", "/api/power?n=100&n=400")
    custom = {r["items"]: r for r in p["rows"] if r.get("custom")}
    assert custom[100]["half_width"] == pytest.approx(half_width(100, 0.5))
    assert custom[400]["detectable_10"] == pytest.approx(detectable(400, 0.10))
    assert any(r["name"] == "demo-exam" and r["items"] == 12 for r in p["rows"])
    assert call(port, "GET", "/api/power?n=0")[0] == 400
    status, p, _ = call(port, "GET", "/api/power?n=&n=50")  # a blank n (an emptied form field) is no row, not a 500
    assert status == 200 and [r["items"] for r in p["rows"] if r.get("custom")] == [50]


def test_media_come_only_from_benchmark_folders(site):
    port = site["port"]
    url = items(site, "round-1", bench="demo-exam", size=1)["items"][0]["images"][0]
    status, body, r = call(port, "GET", url)
    assert status == 200 and r.getheader("Content-Type") == "image/png" and body.startswith(b"\x89PNG")
    status, body, r = call(port, "GET", url, headers={"Range": "bytes=0-7"})
    assert status == 206 and body == b"\x89PNG\r\n\x1a\n" and r.getheader("Content-Range").startswith("bytes 0-7/")
    key = url.split("/")[2]
    secret = site["base"] / "secret.png"
    secret.write_bytes(b"not for the browser")
    link = site["bench"] / "demo-exam" / "media" / "link.png"
    link.symlink_to(secret)
    try:
        for bad in (
            f"/media/{key}/../../runs/round-1/run.json",
            f"/media/{key}/%2e%2e/%2e%2e/secret.png",
            f"/media/{key}/..%2F..%2F..%2Fsecret.png",
            f"/media/{key}/%2F{quote(str(secret))}",
            f"/media/{key}/media/link.png",
            f"/media/{key}/test.jsonl",
            f"/media/{key}/benchmark.json",
            "/media/no-such-key/media/0000.png",
            f"/media/{key}/media/%00.png",
        ):
            status, body, _ = call(port, "GET", bad)
            assert status in (403, 404), bad
            assert b"not for the browser" not in (body if isinstance(body, bytes) else json.dumps(body).encode())
    finally:
        link.unlink()


def test_every_request_needs_the_token_when_there_is_one(site):
    srv = serve(site["runs"], [site["bench"]], token=TOKEN)
    port = srv.server_address[1]
    auth = {"Authorization": f"Bearer {TOKEN}"}
    try:
        assert call(port, "GET", "/api/leaderboard")[0] == 401
        assert call(port, "GET", "/api/leaderboard", headers={"Authorization": "Bearer wrong-token-1"})[0] == 401
        assert call(port, "GET", "/api/leaderboard?token=wrong-token-1")[0] == 401
        assert call(port, "GET", "/api/leaderboard", headers=auth)[0] == 200
        assert call(port, "GET", f"/api/leaderboard?token={TOKEN}")[0] == 401  # only the page takes ?token=
        status, page, _ = call(port, "GET", "/")
        assert status == 401 and b"token" in page
        status, _, r = call(port, "GET", f"/?token={TOKEN}")  # once: a cookie, then the page
        cookie = {"Cookie": r.getheader("Set-Cookie").split(";")[0]}
        assert status == 303 and r.getheader("Location") == "/"
        status, page, _ = call(port, "GET", "/", headers=cookie)
        assert status == 200 and f'src="app.js?v={__version__}"'.encode() in page and b"token" not in page
        assert call(port, "GET", "/app.css")[0] == 401 and call(port, "GET", "/app.css", headers=cookie)[0] == 200
        url = call(port, "GET", "/api/runs/round-1/items?size=1", headers=auth)[1]["items"][0]["images"][0]
        assert call(port, "GET", url)[0] == 401 and call(port, "GET", url, headers=cookie)[0] == 200
        assert call(port, "GET", f"{url}?token={TOKEN}")[0] == 401
        assert call(port, "POST", "/api/models", {"server": "http://127.0.0.1:9/v1"})[0] == 401
        # with a token, the address the page was opened under doesn't matter (a LAN name, say)
        assert call(port, "GET", "/api/info", headers={**auth, "Host": "gpu-node-7:8765"})[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_an_address_beyond_loopback_needs_a_token(tmp_path, monkeypatch):
    monkeypatch.delenv("VIEVAL_TOKEN", raising=False)
    with pytest.raises(ValueError, match="token"):
        web.make_server(tmp_path / "runs", host="0.0.0.0", port=0)
    assert cli(["serve", "--runs", str(tmp_path / "runs"), "--host", "0.0.0.0", "--port", "0"]) == 2
    with pytest.raises(ValueError, match="16"):
        web.check_bind("127.0.0.1", "short")
    web.check_bind("0.0.0.0", TOKEN, insecure_http=True)
    for host in ("127.0.0.1", "localhost", "::1", "[::1]"):
        web.check_bind(host, None)


def test_without_a_token_only_loopback_names_and_the_page_origin_get_in(site):
    port = site["port"]
    assert call(port, "GET", "/api/leaderboard", headers={"Host": "rebound.example:8765"})[0] == 403
    assert call(port, "GET", "/api/leaderboard", headers={"Host": f"localhost:{port}"})[0] == 200
    review = {"benchmark": "demo-exam", "id": "demo-exam/test/0000", "verdict": None}
    assert call(port, "POST", "/api/runs/round-0/review", review, headers={"Origin": "http://evil.example"})[0] == 403
    assert call(port, "POST", "/api/models", raw=b"server=x", headers={"Content-Type": "text/plain"})[0] == 415
    assert call(port, "POST", "/api/models", raw=b"{", headers={"Content-Type": "application/json"})[0] == 400
    big = {"Content-Type": "application/json", "Content-Length": str(5 << 20)}
    assert call(port, "POST", "/api/models", raw=b"{}", headers=big)[0] == 413
    assert call(port, "DELETE", "/api/leaderboard")[0] == 405
    assert call(port, "GET", "/api/models")[0] == 405
    status, body, _ = call(port, "GET", "/api/nothing-here")
    assert status == 404 and body == {"error": "not found"}


def test_an_internal_error_reaches_the_client_without_its_trace(site, monkeypatch):
    monkeypatch.setattr(web.App, "get_info", lambda self, q, body: 1 / 0)
    status, body, _ = call(site["port"], "GET", "/api/info")
    assert status == 500 and "Division" not in json.dumps(body) and "Traceback" not in json.dumps(body)


def test_a_run_started_from_the_page_answers_and_scores(site):
    port = site["port"]
    benches = [load_benchmark(site["bench"] / n) for n in ("demo-exam", "demo-camera")]
    model = sim.SimModel(benches, seed=5)
    simsrv = sim.start(model)
    try:
        server = sim.url(simsrv)
        status, data, _ = call(port, "POST", "/api/models", {"server": server})
        assert status == 200 and data["models"] == [sim.MODEL_ID]
        status, data, _ = call(port, "POST", "/api/doctor", {"server": server, "thinking": "off"})
        checks = {c["name"]: c["ok"] for c in data["checks"]}
        assert checks["models"] and checks["image input"] and checks["structured outputs (structured)"]
        assert not any(c["doubt"] for c in data["checks"])
        real_answer = model.answer
        model.answer = lambda body: (body.get("structured_outputs") or {}).get("choice", ["Có"])[0]
        status, data, _ = call(port, "POST", "/api/doctor", {"server": server, "thinking": "off"})
        image = next(c for c in data["checks"] if c["name"] == "image input")
        assert (image["ok"], image["doubt"]) == (False, True)  # answered, but not what a red square is
        model.answer = real_answer
        assert call(port, "POST", "/api/models", {"server": "http://127.0.0.1:9/v1"})[0] == 502
        keys = {b["name"]: b["key"] for b in call(port, "GET", "/api/benchmarks")[1]["benchmarks"]}
        form = {
            "server": server,
            "model": sim.MODEL_ID,
            "so_style": "structured",
            "thinking": "off",
            "lang": "vi",
            "benchmarks": [keys["demo-exam"], keys["demo-camera"]],
            "limit": 5,
            "name": "web-run",
        }
        for bad, word in (
            ({"so_style": "magic"}, "so_style"),
            ({"name": "../escape"}, "name"),
            ({"benchmarks": ["nope"]}, "benchmark"),
            ({"server": "file:///etc/passwd"}, "server"),
            ({"limit": 0}, "limit"),
            ({"lang": "fr"}, "lang"),
            ({"benchmarks": []}, "benchmarks"),
        ):
            status, err, _ = call(port, "POST", "/api/runs", {**form, **bad})
            assert status == 400 and word in err["error"], (bad, err)
        probes = model.misses  # the doctor's own questions are not benchmark items
        status, data, _ = call(port, "POST", "/api/runs", form)
        assert status == 202
        job = data["job"]
        deadline = time.time() + 12
        while job["status"] in ("queued", "running", "scoring") and time.time() < deadline:
            time.sleep(0.05)
            job = call(port, "GET", f"/api/jobs/{job['id']}")[1]["job"]
        assert job["status"] == "done", job
        assert (job["total"], job["answered"], job["errors"]) == (10, 10, 0) and model.misses == probes
        status, run, _ = call(port, "GET", "/api/runs/web-run")
        assert run["status"] == "done" and run["meta"]["thinking"] is False and run["meta"]["model"] == sim.MODEL_ID
        assert [b["items"] for b in run["benchmarks"]] == [5, 5]
        assert "web-run" in {r["name"] for r in call(port, "GET", "/api/leaderboard")[1]["runs"]}
        assert call(port, "POST", f"/api/jobs/{job['id']}/stop", {})[0] == 409
        assert call(port, "GET", "/api/jobs/nope")[0] == 404
        assert call(port, "POST", "/api/runs", {**form, "model": "another-model"})[0] == 409
        status, data, _ = call(port, "POST", "/api/runs/web-run/score", {})
        assert status == 202 and data["job"]["kind"] == "score"
        deadline = time.time() + 10
        while (
            call(port, "GET", f"/api/jobs/{data['job']['id']}")[1]["job"]["status"] != "done" and time.time() < deadline
        ):
            time.sleep(0.05)
        assert call(port, "GET", f"/api/jobs/{data['job']['id']}")[1]["job"]["status"] == "done"
    finally:
        simsrv.shutdown()
        simsrv.server_close()


def test_review_verdicts_are_saved_tallied_and_ordered_like_the_sheet(site, tmp_path):
    port = site["port"]
    status, data, _ = call(port, "GET", "/api/runs/round-1/review")
    assert status == 200
    queue = data["queue"]
    assert [q["rank"] for q in queue] == sorted(q["rank"] for q in queue)
    review_sheet(load_run(site["runs"] / "round-1"), tmp_path / "sheet.csv", n=1000)
    with open(tmp_path / "sheet.csv", encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))
    for bench in data["benchmarks"]:
        assert [r["id"] for r in sheet if r["benchmark"] == bench] == [
            q["id"] for q in queue if q["benchmark"] == bench
        ]

    def post(q, verdict, note=""):
        return call(
            port,
            "POST",
            "/api/runs/round-1/review",
            {"benchmark": q["benchmark"], "id": q["id"], "verdict": verdict, "note": note},
        )

    right = next(q for q in queue if q["fair"] >= 0.5)
    wrong = next(q for q in queue if q["fair"] < 0.5)
    other = next(q for q in queue if q is not right and q is not wrong)
    assert post(right, "dung")[0] == 200  # the reader agrees with the score
    status, res, _ = post(wrong, "dung", "đúng, chỉ khác cách viết")  # the reader says right, the score wrong
    assert status == 200 and res["saved"]["note"] == "đúng, chỉ khác cách viết"
    tally = post(other, "kho_hieu")[1]["tally"]
    assert (tally["reviewed"], tally["judged"], tally["agree"], tally["human_right_auto_wrong"], tally["kho_hieu"]) == (
        3,
        2,
        1,
        1,
        1,
    ) and tally["agreement"] == pytest.approx(0.5)
    saved = json.loads((site["runs"] / "round-1" / "review.json").read_text(encoding="utf-8"))
    assert saved["verdicts"][wrong["benchmark"]][wrong["id"]]["verdict"] == "dung"
    assert not list((site["runs"] / "round-1").glob(".review.json.*"))
    assert call(port, "GET", "/api/runs/round-1")[1]["review"]["reviewed"] == 3
    status, res, _ = post(other, None)
    assert res["saved"] is None and res["tally"]["reviewed"] == 2
    marks = {(q["benchmark"], q["id"]): q["verdict"] for q in call(port, "GET", "/api/runs/round-1/review")[1]["queue"]}
    assert marks[(right["benchmark"], right["id"])] == "dung" and marks[(other["benchmark"], other["id"])] is None
    assert post(right, "maybe")[0] == 400
    assert (
        call(port, "POST", "/api/runs/round-1/review", {"benchmark": "demo-exam", "id": "nope", "verdict": "sai"})[0]
        == 404
    )


def test_the_progress_card_defaults_to_the_latest_two_runs(site):
    port = site["port"]
    status, data, _ = call(port, "GET", "/api/card")
    assert status == 200 and data["runs"] == data["choices"][-2:]
    assert "| Benchmark | Fair | Official | Change | Verdict |" in data["markdown"]
    data = call(port, "GET", "/api/card?a=round-0&b=round-1")[1]
    assert data["runs"] == ["round-0", "round-1"]
    assert data["markdown"] == progress_card([load_run(site["runs"] / "round-0"), load_run(site["runs"] / "round-1")])
    assert "first run" in call(port, "GET", "/api/card?a=round-1")[1]["markdown"]
    assert call(port, "GET", "/api/card?a=round-0&b=nope")[0] == 404


def test_scores_reload_when_their_files_change(site):
    metrics = site["runs"] / "round-0" / "metrics.json"
    original = metrics.read_text(encoding="utf-8")
    data = json.loads(original)
    name = data["benchmarks"][0]["benchmark"]
    try:
        data["benchmarks"][0]["primary"]["fair"] = 0.123456
        metrics.write_text(json.dumps(data), encoding="utf-8")
        st = metrics.stat()
        os.utime(metrics, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
        runs = {r["name"]: r for r in call(site["port"], "GET", "/api/leaderboard")[1]["runs"]}
        assert runs["round-0"]["benchmarks"][name]["fair"] == pytest.approx(0.123456)
    finally:
        metrics.write_text(original, encoding="utf-8")
        st = metrics.stat()
        os.utime(metrics, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000_000))
    runs = {r["name"]: r for r in call(site["port"], "GET", "/api/leaderboard")[1]["runs"]}
    assert runs["round-0"]["benchmarks"][name]["fair"] != pytest.approx(0.123456)


def test_the_page_and_its_files_come_from_the_package_alone(site, tmp_path):
    port = site["port"]
    status, page, r = call(port, "GET", "/")
    assert status == 200 and f'src="app.js?v={__version__}"'.encode() in page
    assert "script-src 'self'" in r.getheader("Content-Security-Policy") and r.getheader("X-Frame-Options") == "DENY"
    for name, ctype in (("app.js", "text/javascript"), ("app.css", "text/css"), ("favicon.svg", "image/svg+xml")):
        status, body, r = call(port, "GET", "/" + name)
        assert status == 200 and r.getheader("Content-Type").startswith(ctype) and body
    assert call(port, "GET", "/web.py")[0] == 404
    static = Path(web.__file__).parent / "static"
    allowed = ("http://www.w3.org/2000/svg", "http://localhost:8000/v1")  # a namespace, the form's example
    for f in static.iterdir():
        text = f.read_text(encoding="utf-8")
        for allow in allowed:
            text = text.replace(allow, "")
        assert not re.search(r"(?<![\\/])https?://", text), f.name  # no CDN, no web font, no outside script
        assert "@import" not in text and "innerHTML" not in text, f.name
    manifest = pack([], tmp_path / "code.tar.gz")
    assert {"vieval/web.py", "vieval/static/index.html", "vieval/static/app.js", "vieval/static/app.css"} <= set(
        manifest["files"]
    )


def test_a_run_copied_with_fresh_times_is_not_out_of_date_and_new_answers_are(tmp_path):
    """ "Scores out of date" comes from the answers' content (metrics.json records predictions.jsonl's
    SHA-256 when it scores), never from file times: a run copied to another machine gets fresh times,
    its answers newer than its scores, and still reads done. An answer added after scoring makes it stale.
    Metrics from before the digest compare counts, never times."""
    import shutil

    assert demo_main(tmp_path / "demo", **QUIET) == 0
    metrics = json.loads((tmp_path / "demo" / "runs" / "round-1" / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["predictions_sha256"]) == 64
    copied = tmp_path / "elsewhere" / "runs"
    shutil.copytree(tmp_path / "demo" / "runs", copied, copy_function=shutil.copy)  # times: now, not the source's
    for run in ("round-0", "round-1"):  # the answers end up newer than the scores, as a copy can leave them
        later = (copied / run / "metrics.json").stat().st_mtime + 60
        os.utime(copied / run / "predictions.jsonl", (later, later))
    srv = serve(copied, [tmp_path / "demo" / "bench"])
    try:
        port = srv.server_address[1]

        def statuses():
            return {r["name"]: r["status"] for r in call(port, "GET", "/api/leaderboard")[1]["runs"]}

        assert statuses() == {"round-0": "done", "round-1": "done"}
        pred = copied / "round-1" / "predictions.jsonl"
        first = json.loads(pred.read_text(encoding="utf-8").splitlines()[0])
        with open(pred, "a", encoding="utf-8") as f:  # an answer after scoring: a resumed run, say
            f.write(json.dumps(dict(first, prediction="Đáp án: A"), ensure_ascii=False) + "\n")
        assert statuses()["round-1"] == "stale"
        assert call(port, "GET", "/api/runs/round-1")[1]["status"] == "stale"
        # Metrics written before the digest: the counts decide.
        old = copied / "round-0" / "metrics.json"
        legacy = json.loads(old.read_text(encoding="utf-8"))
        legacy.pop("predictions_sha256")
        old.write_text(json.dumps(legacy), encoding="utf-8")
        later = old.stat().st_mtime + 60
        os.utime(copied / "round-0" / "predictions.jsonl", (later, later))
        assert statuses()["round-0"] == "done"
        pred0 = copied / "round-0" / "predictions.jsonl"
        lines = pred0.read_text(encoding="utf-8").splitlines()
        failed = dict(json.loads(lines[0]), prediction=None, error="EndpointError: HTTP 500")
        pred0.write_text("\n".join([json.dumps(failed, ensure_ascii=False), *lines]) + "\n", encoding="utf-8")
        assert statuses()["round-0"] == "done"  # an earlier failed call of an answered item: the counts hold
        stranger = dict(json.loads(lines[0]), id="demo-exam/test/not-in-this-run")  # an item the scoring never had
        pred0.write_text("\n".join([*lines, json.dumps(stranger, ensure_ascii=False)]) + "\n", encoding="utf-8")
        assert statuses()["round-0"] == "done"  # only the scored items count
        pred0.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")  # one answer fewer than scored
        assert statuses()["round-0"] == "stale"
    finally:
        srv.shutdown()
        srv.server_close()
