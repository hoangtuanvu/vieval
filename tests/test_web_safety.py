"""The web app's safety: which model servers the page may reach and with which key, redirects,
upstream error bodies, link-local and metadata addresses. Local servers on ephemeral ports only."""

import http.client
import json
import select
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vieval import run as runmod
from vieval import web
from vieval.cli import main as cli
from vieval.demo import main as demo_main
from vieval.run import Endpoint, EndpointError, models

QUIET = dict(progress=lambda *_: None)
SECRET_BODY = "body of an internal admin service: do not show"


class Catcher(BaseHTTPRequestHandler):
    """Records every request; /redirect sends a 302 to ``server.redirect_to``; POSTs fail with 500."""

    def log_message(self, *a):
        pass

    def _reply(self, code, obj, headers=()):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.server.seen.append(("GET", self.path, self.headers.get("Authorization")))
        if self.path.startswith("/redirect"):
            return self._reply(302, {}, [("Location", self.server.redirect_to)])
        self._reply(200, {"data": [{"id": "model-a"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.server.seen.append(("POST", self.path, self.headers.get("Authorization")))
        if self.path.startswith("/redirect"):
            return self._reply(307, {}, [("Location", self.server.redirect_to)])
        self._reply(self.server.post_status, {"internal": SECRET_BODY, "message": SECRET_BODY})


def catcher(post_status=500, redirect_to="http://127.0.0.1:9/"):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Catcher)
    srv.daemon_threads = True
    srv.seen, srv.redirect_to, srv.post_status = [], redirect_to, post_status
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def base(srv, path="/v1"):
    return f"http://127.0.0.1:{srv.server_address[1]}{path}"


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
    return r.status, (json.loads(payload) if is_json else payload), r


@pytest.fixture
def keys(monkeypatch):
    """The keys an operator's shell may hold: none may reach a server the page names."""
    for name, value in (
        ("VIEVAL_API_KEY", "sk-vieval"),
        ("NVIDIA_API_KEY", "sk-nvidia"),
        ("OPENAI_API_KEY", "sk-openai"),
        ("MY_ENDPOINT_KEY", "sk-registered"),
    ):
        monkeypatch.setenv(name, value)


@pytest.fixture
def app_server(tmp_path):
    servers = []

    def make(endpoints=None, **kw):
        srv = web.make_server(tmp_path / "runs", [], port=0, endpoints=endpoints, **kw)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return srv.server_address[1]

    yield make
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def test_an_address_typed_on_the_page_must_be_this_machine_and_gets_no_key(keys, app_server):
    port = app_server()
    for far in ("http://10.1.2.3:8000/v1", "http://example.com/v1", "http://0.0.0.0:8000/v1"):
        status, body, _ = call(port, "POST", "/api/models", {"server": far})
        assert status == 400 and "this machine" in body["error"], far
    c = catcher()
    try:
        status, body, _ = call(port, "POST", "/api/models", {"server": base(c, "/any/path")})
        assert status == 200 and body["models"] == ["model-a"]
        assert c.seen == [("GET", "/any/path/models", None)]  # no key of any kind
        assert call(port, "POST", "/api/models", {"server": base(c, "/any/path?x=")})[0] == 400  # no query
    finally:
        c.shutdown()


def test_a_registered_endpoint_gets_its_own_key_and_no_other(keys, app_server):
    c = catcher()
    try:
        reg = web.parse_endpoints(
            [], None, {"lab": {"url": base(c), "key_env": "MY_ENDPOINT_KEY"}, "open": {"url": base(c, "/open")}}
        )
        port = app_server(endpoints=reg)
        status, body, _ = call(port, "GET", "/api/endpoints")
        assert status == 200 and body["endpoints"] == [
            {"name": "lab", "url": base(c), "key": True},
            {"name": "open", "url": base(c, "/open"), "key": False},
        ]
        assert "sk-" not in json.dumps(body) and "MY_ENDPOINT_KEY" not in json.dumps(body)
        assert call(port, "POST", "/api/models", {"endpoint": "lab"})[0] == 200
        assert call(port, "POST", "/api/models", {"endpoint": "open"})[0] == 200
        assert c.seen == [("GET", "/v1/models", "Bearer sk-registered"), ("GET", "/open/models", None)]
        status, body, _ = call(port, "POST", "/api/models", {"endpoint": "nope"})
        assert status == 400 and "nope" in body["error"]
    finally:
        c.shutdown()


def test_no_call_follows_a_redirect_from_the_page_or_the_command_line(keys, app_server, tmp_path):
    other = catcher()
    c = catcher(redirect_to=base(other, "/elsewhere/models"))
    try:
        reg = web.parse_endpoints([f"lab={base(c, '/redirect')}"], None)
        reg = {"lab": web.Registered("lab", reg["lab"].url, "MY_ENDPOINT_KEY")}
        port = app_server(endpoints=reg)
        status, body, _ = call(port, "POST", "/api/models", {"endpoint": "lab"})
        assert status == 502 and "redirect" in body["error"]
        status, body, _ = call(port, "POST", "/api/models", {"server": base(c, "/redirect")})
        assert status == 502 and "redirect" in body["error"]
        with pytest.raises(EndpointError, match="redirect"):
            models(Endpoint(url=base(c, "/redirect"), api_key="sk-cli"))
        with pytest.raises(EndpointError, match="redirect"):
            runmod.post(Endpoint(url=base(c, "/redirect"), api_key="sk-cli", retries=0), "/chat/completions", {})
        assert cli(["doctor", "--server", base(c, "/redirect")]) == 1
        assert other.seen == []  # nothing, and no key, reached the target
    finally:
        c.shutdown()
        other.shutdown()


def test_an_upstream_error_body_never_reaches_the_page(keys, app_server):
    c = catcher(post_status=500)
    try:
        port = app_server()
        status, body, _ = call(port, "POST", "/api/doctor", {"server": base(c)})
        assert status == 200 and SECRET_BODY not in json.dumps(body)
        image = {x["name"]: x for x in body["checks"]}["image input"]
        assert not image["ok"] and "HTTP 500" in image["detail"]
        c.post_status = 400
        status, body, _ = call(port, "POST", "/api/doctor", {"server": base(c)})
        assert SECRET_BODY not in json.dumps(body) and "HTTP 400" in json.dumps(body)
    finally:
        c.shutdown()


def test_the_command_line_keeps_a_short_excerpt_of_its_own_servers_error(keys):
    c = catcher(post_status=400)
    try:
        with pytest.raises(EndpointError) as e:
            runmod.post(Endpoint(url=base(c), retries=0), "/chat/completions", {})
        assert "HTTP 400" in str(e.value) and SECRET_BODY in str(e.value) and e.value.status == 400
        with pytest.raises(EndpointError) as e:
            runmod.post(Endpoint(url=base(c), retries=0, echo_errors=False), "/chat/completions", {})
        assert SECRET_BODY not in str(e.value)
    finally:
        c.shutdown()


def test_link_local_and_metadata_addresses_are_refused_before_any_connection(keys, app_server, monkeypatch):
    reg = web.parse_endpoints(
        [],
        None,
        {
            "meta": "http://169.254.169.254/latest",
            "v6meta": "http://[fd00:ec2::254]/v1",
            "ll6": "http://[fe80::1]/v1",
            "mapped": "http://[::ffff:169.254.169.254]/v1",
            "named": "http://metadata.invalid/v1",
        },
    )
    real = socket.getaddrinfo

    def resolve(host, *a, **kw):  # a name that resolves to the metadata service
        if host == "metadata.invalid":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))]
        return real(host, *a, **kw)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    port = app_server(endpoints=reg)
    for name in reg:
        status, body, _ = call(port, "POST", "/api/models", {"endpoint": name})
        assert status == 400 and "link-local" in body["error"], (name, body)
    for addr in ("169.254.169.254", "169.254.0.1", "fe80::1", "fe80::1%lo0", "fd00:ec2::254", "::ffff:169.254.169.254"):
        assert runmod.refusal(addr, "public"), addr
    for addr in ("127.0.0.1", "10.0.0.5", "::1", "192.168.1.7"):
        assert runmod.refusal(addr, "public") is None, addr
    assert runmod.refusal("10.0.0.5", "loopback") and runmod.refusal("127.0.0.1", "loopback") is None


def test_a_name_that_turns_into_a_metadata_address_at_connect_time_is_refused(keys, monkeypatch):
    """The page's endpoints are checked again when the connection is made (a DNS answer can change)."""
    real = socket.getaddrinfo
    answers = {"flip.invalid": "169.254.169.254", "lan.invalid": "10.0.0.5"}
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, *a, **kw: (
            [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (answers[host], 80))]
            if host in answers
            else real(host, *a, **kw)
        ),
    )
    with pytest.raises(EndpointError, match="link-local"):
        models(Endpoint(url="http://flip.invalid/v1", guard="public", echo_errors=False))
    with pytest.raises(EndpointError, match="this machine"):
        models(Endpoint(url="http://lan.invalid/v1", guard="loopback", echo_errors=False))


def test_serve_reads_the_endpoint_registry_and_refuses_a_bad_one(tmp_path, capsys):
    f = tmp_path / "endpoints.json"
    f.write_text(
        json.dumps(
            {"hosted": {"url": "https://api.example.com/v1", "key_env": "HOSTED_KEY"}, "gpu": "http://gpu-7:8000/v1"}
        ),
        encoding="utf-8",
    )
    reg = web.parse_endpoints(["local=http://localhost:8000/v1"], f)
    assert {n: (r.url, r.key_env) for n, r in reg.items()} == {
        "local": ("http://localhost:8000/v1", None),
        "hosted": ("https://api.example.com/v1", "HOSTED_KEY"),
        "gpu": ("http://gpu-7:8000/v1", None),
    }
    for bad in (
        ["nourl"],
        ["x=ftp://h/v1"],
        ["x=http://user:pw@h/v1"],
        ["bad name=http://h/v1"],
        ["x=http://h/v1", "x=http://h2/v1"],
    ):
        with pytest.raises(ValueError):
            web.parse_endpoints(bad, None)
    with pytest.raises(ValueError, match="key_env"):
        web.parse_endpoints([], None, {"x": {"url": "http://h/v1", "key_env": "not a var"}})
    assert cli(["serve", "--runs", str(tmp_path / "runs"), "--port", "0", "--endpoint", "nourl"]) == 2
    assert "--endpoint" in capsys.readouterr().err


def test_a_run_started_from_the_page_records_no_upstream_body(keys, tmp_path):
    """A failed call's record shows the status; the server's answer stays out of predictions.jsonl."""
    demo_main(tmp_path / "demo", **QUIET)
    c = catcher(post_status=400)
    srv = web.make_server(tmp_path / "demo" / "runs", [tmp_path / "demo" / "bench"], port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        key = {b["name"]: b["key"] for b in call(port, "GET", "/api/benchmarks")[1]["benchmarks"]}["demo-exam"]
        status, data, _ = call(
            port,
            "POST",
            "/api/runs",
            {"server": base(c), "model": "model-a", "benchmarks": [key], "limit": 2, "name": "failing"},
        )
        assert status == 202
        job = data["job"]
        deadline = time.time() + 20
        while job["status"] in ("queued", "running", "scoring") and time.time() < deadline:
            time.sleep(0.05)
            job = call(port, "GET", f"/api/jobs/{job['id']}")[1]["job"]
        preds = (tmp_path / "demo" / "runs" / "failing" / "predictions.jsonl").read_text(encoding="utf-8")
        assert "HTTP 400" in preds and SECRET_BODY not in preds
        assert all(seen[2] is None for seen in c.seen)
    finally:
        srv.shutdown()
        srv.server_close()
        c.shutdown()


# --- connections -----------------------------------------------------------------------------------


def wait_until(check, seconds=5.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return check()


def test_idle_connections_cannot_take_every_thread(app_server):
    """The audit: 300 idle sockets held 300 handler threads, with no timeout, before any auth."""
    assert web.Handler.timeout == 30 and web.Server.request_queue_size == 64 and web.Server.max_handlers == 32
    port = app_server(max_handlers=4)
    before = threading.active_count()
    idle = [socket.create_connection(("127.0.0.1", port), timeout=5) for _ in range(60)]
    try:
        assert sum(1 for s in idle[4:] if s.recv(64, socket.MSG_PEEK)) == 56  # each answered at once
        assert threading.active_count() - before <= 4 + 1
        reply = idle[-1].recv(4096)
        assert reply.startswith(b"HTTP/1.0 503") and b"Retry-After: 1" in reply
        t = time.perf_counter()
        status, body, _ = call(port, "GET", "/api/info")
        assert status == 503 and "busy" in body["error"] and time.perf_counter() - t < 2
    finally:
        for s in idle:
            s.close()
    assert wait_until(lambda: call(port, "GET", "/api/info")[0] == 200)  # the slots come back


def test_a_connection_that_sends_nothing_is_closed_after_the_timeout(app_server, monkeypatch):
    monkeypatch.setattr(web.Handler, "timeout", 0.5)
    port = app_server(max_handlers=2)
    idle = [socket.create_connection(("127.0.0.1", port)) for _ in range(2)]
    try:
        for s in idle:
            s.settimeout(5)
            t = time.perf_counter()
            assert s.recv(64) == b"" and time.perf_counter() - t < 3  # the server hung up on it
        assert call(port, "GET", "/api/info")[0] == 200
    finally:
        for s in idle:
            s.close()


# --- the token and TLS -----------------------------------------------------------------------------

TOKEN = "s3cret-token-for-tests"


def _der_len(n):
    if n < 0x80:
        return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(b)]) + b


def _tlv(tag, content):
    return bytes([tag]) + _der_len(len(content)) + content


def _int(v):
    return _tlv(0x02, v.to_bytes(max(1, (v.bit_length() + 8) // 8), "big"))


def _seq(*parts):
    return _tlv(0x30, b"".join(parts))


def _oid(dotted):
    nums = [int(x) for x in dotted.split(".")]
    body = bytes([40 * nums[0] + nums[1]])
    for n in nums[2:]:
        chunk = [n & 0x7F]
        n >>= 7
        while n:
            chunk.append(0x80 | (n & 0x7F))
            n >>= 7
        body += bytes(reversed(chunk))
    return _tlv(0x06, body)


_SMALL_PRIMES = tuple(p for p in range(3, 2000, 2) if all(p % q for q in range(3, int(p**0.5) + 1, 2)))


def _prime(bits, small=_SMALL_PRIMES):
    import secrets

    while True:
        n = secrets.randbits(bits) | (3 << (bits - 2)) | 1
        if any(n % p == 0 for p in small):
            continue
        d, r = n - 1, 0
        while d % 2 == 0:
            d, r = d // 2, r + 1
        for _ in range(20):  # Miller-Rabin
            x = pow(secrets.randbelow(n - 3) + 2, d, n)
            if x in (1, n - 1):
                continue
            for _ in range(r - 1):
                x = pow(x, 2, n)
                if x == n - 1:
                    break
            else:
                break
        else:
            return n


def self_signed(folder):
    """A throwaway RSA key and self-signed certificate for 'localhost', in the standard library alone
    (no openssl binary, no key committed to the repository)."""
    import base64
    import datetime
    import hashlib
    import math
    import secrets

    e = 65537
    while True:
        p, q = _prime(1024), _prime(1024)
        if p != q and math.gcd(e, (p - 1) * (q - 1)) == 1:
            break
    n, d = p * q, pow(e, -1, (p - 1) * (q - 1))
    sha256_rsa = _seq(_oid("1.2.840.113549.1.1.11"), b"\x05\x00")
    name = _seq(_tlv(0x31, _seq(_oid("2.5.4.3"), _tlv(0x0C, b"localhost"))))
    now = datetime.datetime.now(datetime.timezone.utc)
    validity = _seq(
        *[
            _tlv(0x17, t.strftime("%y%m%d%H%M%SZ").encode())
            for t in (now - datetime.timedelta(days=1), now + datetime.timedelta(days=30))
        ]
    )
    spki = _seq(_seq(_oid("1.2.840.113549.1.1.1"), b"\x05\x00"), _tlv(0x03, b"\x00" + _seq(_int(n), _int(e))))
    tbs = _seq(_tlv(0xA0, _int(2)), _int(secrets.randbits(63) | 1), sha256_rsa, name, validity, name, spki)
    digest = _seq(_seq(_oid("2.16.840.1.101.3.4.2.1"), b"\x05\x00"), _tlv(0x04, hashlib.sha256(tbs).digest()))
    k = (n.bit_length() + 7) // 8
    sig = pow(int.from_bytes(b"\x00\x01" + b"\xff" * (k - 3 - len(digest)) + b"\x00" + digest, "big"), d, n)
    cert = _seq(tbs, sha256_rsa, _tlv(0x03, b"\x00" + sig.to_bytes(k, "big")))
    key = _seq(*map(_int, (0, n, e, d, p, q, d % (p - 1), d % (q - 1), pow(q, -1, p))))

    def pem(der, label):
        b64 = base64.b64encode(der).decode()
        return (
            f"-----BEGIN {label}-----\n"
            + "\n".join(b64[i : i + 64] for i in range(0, len(b64), 64))
            + f"\n-----END {label}-----\n"
        )

    (folder / "cert.pem").write_text(pem(cert, "CERTIFICATE"), encoding="ascii")
    (folder / "key.pem").write_text(pem(key, "RSA PRIVATE KEY"), encoding="ascii")
    return folder / "cert.pem", folder / "key.pem"


def cookie_of(r):
    raw = r.getheader("Set-Cookie") or ""
    return raw, raw.split(";", 1)[0]


@pytest.fixture
def demo_site(tmp_path_factory):
    base = tmp_path_factory.mktemp("site")
    demo_main(base / "demo", **QUIET)
    return base / "demo"


def test_the_token_is_exchanged_once_for_a_cookie_and_never_rides_in_a_url(demo_site, app_server):
    srv = web.make_server(demo_site / "runs", [demo_site / "bench"], port=0, token=TOKEN)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        assert call(port, "GET", "/")[0] == 401
        assert call(port, "GET", "/?token=wrong-token-1")[0] == 401
        assert call(port, "GET", f"/api/leaderboard?token={TOKEN}")[0] == 401  # a token in an API URL: no
        status, _, r = call(port, "GET", f"/?token={TOKEN}&lang=vi")
        raw, cookie = cookie_of(r)
        assert status == 303 and r.getheader("Location") == "/?lang=vi"
        assert {"HttpOnly", "SameSite=Strict", "Path=/"} <= {p.strip() for p in raw.split(";")}
        assert "Secure" not in raw and TOKEN not in raw  # plain HTTP; a derived value
        jar = {"Cookie": cookie}
        status, page, _ = call(port, "GET", "/", headers=jar)
        assert status == 200 and b"token" not in page and TOKEN.encode() not in page
        status, js, _ = call(port, "GET", "/app.js", headers=jar)
        assert status == 200 and b"withToken" not in js and b"get('token')" not in js and b"Authorization" not in js
        assert call(port, "GET", "/app.css")[0] == 401 and call(port, "GET", "/app.css", headers=jar)[0] == 200
        status, data, _ = call(port, "GET", "/api/runs/round-1/items?size=1", headers=jar)
        assert status == 200
        media = data["items"][0]["images"][0]
        assert "token" not in media
        assert call(port, "GET", media, headers=jar)[0] == 200
        assert call(port, "GET", f"{media}?token={TOKEN}")[0] == 401
        assert call(port, "GET", "/api/leaderboard", headers={"Authorization": f"Bearer {TOKEN}"})[0] == 200
        assert call(port, "GET", "/api/leaderboard", headers={"Cookie": "vieval_session=forged"})[0] == 401
        review = {"benchmark": "demo-exam", "id": "demo-exam/test/0000", "verdict": None}
        assert (
            call(
                port,
                "POST",
                "/api/runs/round-1/review",
                review,
                headers={**jar, "Origin": f"http://127.0.0.1:{port}", "Host": f"127.0.0.1:{port}"},
            )[0]
            == 200
        )
    finally:
        srv.shutdown()
        srv.server_close()


def test_tls_serves_https_with_a_secure_cookie_and_survives_a_plain_http_client(tmp_path, monkeypatch):
    import ssl

    cert, key = self_signed(tmp_path)
    srv = web.make_server(tmp_path / "runs", [], port=0, token=TOKEN, tls_cert=cert, tls_key=key)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    ctx = ssl._create_unverified_context()

    def https(path, headers=None):
        conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=ctx)
        conn.request("GET", path, headers=headers or {})
        r = conn.getresponse()
        r.read()
        conn.close()
        return r

    try:
        r = https(f"/?token={TOKEN}")
        raw, cookie = cookie_of(r)
        assert r.status == 303 and "Secure" in raw and "HttpOnly" in raw
        assert https("/api/info", {"Cookie": cookie}).status == 200
        plain = socket.create_connection(("127.0.0.1", port), timeout=5)  # plain HTTP to the TLS port
        plain.sendall(b"GET / HTTP/1.0\r\n\r\n")
        try:
            assert b"200" not in plain.recv(4096)
        except OSError:
            pass
        plain.close()
        assert https("/api/info", {"Cookie": cookie}).status == 200  # and the server still serves
    finally:
        srv.shutdown()
        srv.server_close()
    with pytest.raises(ValueError, match="--tls-key"):
        web.make_server(tmp_path / "runs", [], port=0, tls_cert=cert)
    (tmp_path / "bad.pem").write_text("not a certificate", encoding="ascii")
    with pytest.raises(ValueError, match="--tls-cert"):
        web.make_server(tmp_path / "runs", [], port=0, tls_cert=tmp_path / "bad.pem", tls_key=key)


def test_beyond_loopback_the_server_needs_a_token_and_tls_or_an_explicit_insecure_http(tmp_path):
    for host in ("127.0.0.1", "localhost", "::1", "[::1]"):
        web.check_bind(host, None)
    with pytest.raises(ValueError, match="token"):
        web.check_bind("0.0.0.0", None, tls=True)
    with pytest.raises(ValueError, match="--tls-cert"):
        web.check_bind("0.0.0.0", TOKEN)
    web.check_bind("0.0.0.0", TOKEN, tls=True)
    web.check_bind("0.0.0.0", TOKEN, insecure_http=True)
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n", encoding="utf-8")
    assert (
        cli(
            [
                "serve",
                "--runs",
                str(tmp_path / "r"),
                "--host",
                "0.0.0.0",
                "--port",
                "0",
                "--token-file",
                str(token_file),
            ]
        )
        == 2
    )
    assert (
        cli(["serve", "--runs", str(tmp_path / "r"), "--port", "0", "--token", TOKEN, "--token-file", str(token_file)])
        == 2
    )


def serve_banner(args, env=None, seconds=20):
    """Start `vieval serve` in a process, read its banner, stop it with Ctrl-C."""
    import os
    import signal
    import subprocess
    import sys

    proc = subprocess.Popen(
        [sys.executable, "-m", "vieval", "serve", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, **(env or {})},
        cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
    )
    lines = []
    deadline = time.time() + seconds
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        lines.append(line)
        if line.startswith("open "):
            break
    proc.send_signal(signal.SIGINT)
    out, err = proc.communicate(timeout=20)
    return "".join(lines) + out, err, proc.returncode


def test_the_token_comes_from_a_file_or_the_environment_and_is_never_printed(tmp_path):
    token_file = tmp_path / "token"
    token_file.write_text(TOKEN + "\n", encoding="utf-8")
    token_file.chmod(0o600)
    out, err, code = serve_banner(["--runs", str(tmp_path / "runs"), "--port", "0", "--token-file", str(token_file)])
    assert code == 0 and "open http://127.0.0.1:" in out and TOKEN not in out + err and "?token=" in out
    out, err, code = serve_banner(["--runs", str(tmp_path / "runs"), "--port", "0"], env={"VIEVAL_TOKEN": TOKEN})
    assert code == 0 and TOKEN not in out + err
    out, err, code = serve_banner(["--runs", str(tmp_path / "runs"), "--port", "0", "--token", TOKEN])
    assert code == 0 and "ps" in err and TOKEN not in out


# --- from a review: proxies, slow clients, the token exchange, doctor's answers -----------------------


def test_the_pages_calls_never_go_through_an_environment_proxy(keys, monkeypatch):
    """A proxy resolves the target itself, past the connect-time address check, and an http proxy
    would see a registered key in clear: the page's calls always go direct."""
    proxy = catcher()
    try:
        monkeypatch.setenv("http_proxy", base(proxy, ""))
        monkeypatch.setenv("HTTP_PROXY", base(proxy, ""))
        monkeypatch.delenv("no_proxy", raising=False)
        monkeypatch.delenv("NO_PROXY", raising=False)
        for guard in ("public", "loopback"):
            opener = runmod._opener(guard)
            req = __import__("urllib.request").request.Request(
                "http://169.254.169.254/v1/models", headers={"Authorization": "Bearer sk-registered"}
            )
            with pytest.raises(EndpointError, match="link-local"):
                opener.open(req, timeout=5)
        assert proxy.seen == []
    finally:
        proxy.shutdown()


def test_a_client_that_trickles_its_request_is_cut_off(app_server, monkeypatch):
    """One byte every so often kept a handler forever (each read was within the idle timeout)."""
    monkeypatch.setattr(web.Server, "request_deadline", 1.0)
    monkeypatch.setattr(web.Server, "reap_every", 0.1)
    port = app_server(max_handlers=2)
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    t = time.perf_counter()
    closed = False
    for b in b"GET /api/info HTTP/1.0\r\nX-Slow: " + b"a" * 200:
        try:
            s.sendall(bytes([b]))
            if select.select([s], [], [], 0.05)[0]:
                closed = s.recv(1024) == b""  # the server hung up (it sends nothing first)
        except OSError:
            closed = True
        if closed or time.perf_counter() - t > 4:
            break
    s.close()
    assert closed and time.perf_counter() - t < 4
    assert call(port, "GET", "/api/info")[0] == 200


def test_only_a_get_of_the_page_exchanges_the_token(demo_site):
    srv = web.make_server(demo_site / "runs", [demo_site / "bench"], port=0, token=TOKEN)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        for method in ("POST", "PUT", "DELETE"):
            status, _, r = call(port, method, f"/?token={TOKEN}")
            assert status in (401, 405) and r.getheader("Set-Cookie") is None, method
        status, _, r = call(port, "HEAD", f"/?token={TOKEN}")
        assert status == 303 and r.getheader("Set-Cookie")
    finally:
        srv.shutdown()
        srv.server_close()


class Chatty(Catcher):
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        content = "Đỏ" + " filler" * 12 + " SECRET-PAST-FORTY-CHARACTERS"
        self._reply(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})


def test_the_page_doctor_shows_only_the_start_of_an_answer(keys, app_server):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Chatty)
    srv.daemon_threads, srv.seen = True, []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        port = app_server()
        status, body, _ = call(port, "POST", "/api/doctor", {"server": base(srv)})
        assert status == 200 and "Đỏ" in json.dumps(body, ensure_ascii=False)
        assert "SECRET" not in json.dumps(body)
    finally:
        srv.shutdown()
