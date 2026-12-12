"""Air-gapped deployment: `pack --wheel` carries the built wheel and prints SHA-256s for an out-of-band check;
`vieval health` probes the health route the way a container's HEALTHCHECK does; the Dockerfile, the
systemd unit and the compose example run commands the CLI accepts, hardened as documented. Synthetic
data; local servers on ephemeral ports."""

import hashlib
import json
import re
import shlex
import socket
import tarfile
import threading
import zipfile
from pathlib import Path

import pytest
from test_web_safety import self_signed

from vieval import __version__, web
from vieval.bundle import unpack, verify
from vieval.cli import build_parser
from vieval.cli import main as cli
from vieval.demo import build_demo_benches

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy"
TOKEN = "s3cret-token-for-deploy"


def fake_wheel(folder, version=__version__):
    path = folder / f"vieval-{version}-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("vieval/__init__.py", f'__version__ = "{version}"\n')
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pack_carries_the_wheel_and_prints_sha256s_to_check_out_of_band(tmp_path, capsys):
    benches = build_demo_benches(tmp_path / "bench")
    wheel = fake_wheel(tmp_path)
    out = tmp_path / "bundle.tar.gz"
    assert cli(["pack", "--bench", str(benches[0].root), "--wheel", str(wheel), "--out", str(out)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert f"{digest(wheel)}  {wheel.name}" in printed and f"{digest(out)}  {out.name}" in printed
    with tarfile.open(out) as tar:
        (name,) = [n for n in tar.getnames() if n.startswith("MANIFEST-")]  # the bundle's own manifest
        manifest = json.loads(tar.extractfile(name).read())
    assert manifest["files"][f"wheels/{wheel.name}"]["sha256"] == digest(wheel)
    assert verify(out) == [] and unpack(out, tmp_path / "offline") == []
    assert digest(tmp_path / "offline" / "wheels" / wheel.name) == digest(wheel)
    assert cli(["pack", "--no-code", "--wheel", str(wheel), "--out", str(tmp_path / "only.tar.gz")]) == 0

    other = fake_wheel(tmp_path, "9.9.9")
    not_a_wheel = tmp_path / f"vieval-{__version__}-py3-none-any.whl.txt"
    not_a_wheel.write_text("x", encoding="utf-8")
    broken = tmp_path / "broken" / wheel.name
    broken.parent.mkdir()
    broken.write_text("not a zip", encoding="utf-8")
    for bad, word in ((other, "9.9.9"), (not_a_wheel, "wheel"), (broken, "zip"), (tmp_path / "nope.whl", "nope")):
        assert cli(["pack", "--wheel", str(bad), "--out", str(tmp_path / "x.tar.gz")]) == 2
        assert word in capsys.readouterr().err
    assert not (tmp_path / "x.tar.gz").exists()


@pytest.fixture
def served(tmp_path):
    made = []

    def make(**kw):
        srv = web.make_server(tmp_path / "runs", [], port=0, **kw)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        made.append(srv)
        return srv

    yield make
    for srv in made:
        srv.shutdown()
        srv.server_close()


def test_the_health_command_probes_https_then_http_on_this_machine(served, tmp_path, capsys):
    plain = served(token=TOKEN)
    assert cli(["health", "--port", str(plain.server_address[1])]) == 0
    assert capsys.readouterr().out.strip() == "ok"
    cert, key = self_signed(tmp_path)
    tls = served(token=TOKEN, tls_cert=cert, tls_key=key)
    port = tls.server_address[1]
    assert cli(["health", "--port", str(port)]) == 0  # a loopback probe sends nothing: the cert is not checked
    assert cli(["health", "--url", f"https://127.0.0.1:{port}/healthz"]) == 0
    tls.app.closing = True
    assert cli(["health", "--port", str(port)]) == 1 and "stopping" in capsys.readouterr().out
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    closed = s.getsockname()[1]
    s.close()
    assert cli(["health", "--port", str(closed), "--timeout", "1"]) == 1
    assert "unreachable" in capsys.readouterr().err


def test_a_failed_health_probe_says_why_and_a_certificate_can_be_trusted(served, tmp_path, capsys, monkeypatch):
    """`vieval health --url https://<LAN address>:9443/healthz` against a self-signed certificate said only
    `unreachable: <url>`; the cause, CERTIFICATE_VERIFY_FAILED, was lost. Each address now says why it failed, a
    certificate failure names the remedy, and --cafile trusts the server's own certificate (or its CA). A loopback
    probe still skips the check, and a failed probe still exits 1."""
    cert, key = self_signed(tmp_path)  # issued for localhost
    port = served(token=TOKEN, tls_cert=cert, tls_key=key).server_address[1]
    url = f"https://localhost:{port}/healthz"
    assert cli(["health", "--url", url]) == 0  # a loopback name: the certificate is not checked
    capsys.readouterr()
    monkeypatch.setattr(web, "is_loopback", lambda host: False)  # as a probe of another host does, it checks it
    assert cli(["health", "--url", url]) == 1
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1 and "unreachable" not in err
    assert re.search(rf"{re.escape(url)}: certificate verify failed \(self.signed certificate\)", err), err
    assert "--cafile" in err and "SSL_CERT_FILE" in err
    assert cli(["health", "--url", url, "--cafile", str(cert)]) == 0  # the server's own certificate, trusted
    assert capsys.readouterr().out.strip() == "ok"
    assert cli(["health", "--url", url, "--cafile", str(tmp_path / "nope.pem")]) == 2  # a bad argument: one line
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1 and "--cafile" in err and "nope.pem" in err and "Traceback" not in err
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    closed = s.getsockname()[1]
    s.close()
    assert cli(["health", "--port", str(closed), "--timeout", "1"]) == 1
    assert capsys.readouterr().err.strip() == (
        f"unreachable: https://127.0.0.1:{closed}/healthz: connection refused; "
        f"http://127.0.0.1:{closed}/healthz: connection refused"
    )


def serve_args(argv: list[str]):
    """The serve command a deploy file runs, parsed by the real CLI."""
    a = build_parser().parse_args(argv)
    assert a.cmd == "serve"
    return a


def test_the_dockerfile_is_slim_non_root_offline_and_checks_its_health():
    text = (DEPLOY / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"(?m)^ARG PYTHON_IMAGE=python:3\.\d+-slim", text) and "FROM ${PYTHON_IMAGE}" in text
    assert re.search(r"pip install --no-index --no-deps /tmp/wheels/vieval-", text)
    assert re.search(r"(?m)^USER 10001:10001$", text) and "STOPSIGNAL SIGTERM" in text
    assert re.search(r"(?m)^HEALTHCHECK .*\n\s+CMD \[\"vieval\", \"health\"", text)
    entry = json.loads(re.search(r"(?m)^ENTRYPOINT (\[.*\])$", text).group(1))
    cmd = json.loads(re.search(r"(?ms)^CMD (\[.*?\])$", text).group(1).replace("\\\n", ""))
    assert entry == ["vieval", "serve"]
    a = serve_args(["serve", *cmd])
    assert a.host == "0.0.0.0" and a.token_file and a.tls_cert and a.tls_key and a.log_format == "json"


def unit_settings(text: str) -> dict:
    settings: dict = {}
    for line in text.replace("\\\n", " ").splitlines():
        if "=" in line and not line.lstrip().startswith(("#", ";", "[")):
            k, v = line.split("=", 1)
            settings.setdefault(k.strip(), []).append(v.strip())
    return settings


def test_the_systemd_unit_is_hardened_and_runs_a_command_serve_accepts():
    s = unit_settings((DEPLOY / "vieval.service").read_text(encoding="utf-8"))
    for key, value in (
        ("ProtectSystem", "strict"),
        ("NoNewPrivileges", "yes"),
        ("PrivateTmp", "yes"),
        ("KillSignal", "SIGTERM"),
        ("User", "vieval"),
        ("ProtectHome", "yes"),
    ):
        assert s[key] == [value], key
    assert s["EnvironmentFile"] == ["/etc/vieval/vieval.env"] and s["CapabilityBoundingSet"] == [""]
    assert int(s["TimeoutStopSec"][0]) > web.SHUTDOWN_GRACE + 10  # serve's own drain fits in the stop timeout
    argv = shlex.split(s["ExecStart"][0])
    assert argv[0].endswith("/vieval")
    a = serve_args(argv[1:])
    assert s["ReadWritePaths"] == [a.runs] and a.tls_cert and a.tls_key and not a.token and not a.token_file
    env = (DEPLOY / "vieval.env.example").read_text(encoding="utf-8")
    assert re.search(r"(?m)^VIEVAL_TOKEN=", env) and "0600" in env


def test_the_compose_example_runs_read_only_without_privileges():
    text = (DEPLOY / "compose.yaml").read_text(encoding="utf-8")
    for needle in (
        "read_only: true",
        "cap_drop: [ALL]",
        "no-new-privileges:true",
        "stop_signal: SIGTERM",
        "dockerfile: deploy/Dockerfile",
        "/run/secrets/vieval_token",
    ):
        assert needle in text, needle
    grace = int(re.search(r"stop_grace_period: (\d+)s", text).group(1))
    assert grace > web.SHUTDOWN_GRACE
    command = json.loads(re.search(r"(?s)command: (\[.*?\])\n", text).group(1))
    a = serve_args(["serve", *command])
    assert a.token_file == "/run/secrets/vieval_token" and a.runs == "/data/runs" and a.resume_jobs


def test_a_recreated_container_keeps_its_hostname_so_its_old_lock_is_seen_as_stale():
    """From the reviews: a lock names its host; a container recreated under a new hostname could never take
    over the lock its killed predecessor left. compose pins the hostname, and the Dockerfile says to."""
    text = (DEPLOY / "compose.yaml").read_text(encoding="utf-8")
    assert re.search(r"(?m)^    hostname: vieval$", text)
    assert "--hostname vieval" in (DEPLOY / "Dockerfile").read_text(encoding="utf-8")
    ops = (ROOT / "docs" / "operations.md").read_text(encoding="utf-8")
    assert "one server per runs folder" in ops.lower() and "hostname" in ops


def test_nginx_keeps_the_first_visit_token_out_of_its_own_access_log():
    text = (DEPLOY / "nginx.conf").read_text(encoding="utf-8")
    assert "map $request_uri $vieval_logged_uri" in text and "[redacted]" in text
    assert re.search(r"access_log \S+ vieval_redacted;", text) and "$request " not in text
    assert "server_tokens off;" in text
