"""The documents keep up with the code: every command, flag and environment variable the code reads is in
docs/configuration.md; every route, with its methods, access and statuses, is in docs/api.md; the
operations, security, contributing and reverse-proxy documents hold what an operator must know."""

import argparse
import re
from pathlib import Path

from vieval import web
from vieval.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def commands():
    sub = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    for name, parser in sub.choices.items():
        names = []
        for action in parser._actions:
            if isinstance(action, argparse._HelpAction):
                continue
            names += action.option_strings or [action.dest]
        yield name, names


def section(text: str, command: str) -> str:
    m = re.search(rf"(?ms)^### `{re.escape(command)}`\n(.*?)(?=^##)", text + "\n##")
    assert m, f"docs/configuration.md has no section ### `{command}`"
    return m.group(1)


def test_every_command_and_flag_is_in_the_configuration_document():
    text = (DOCS / "configuration.md").read_text(encoding="utf-8")
    missing = []
    for command, names in commands():
        body = section(text, command)
        missing += [f"{command} {n}" for n in names if not re.search(rf"`{re.escape(n)}[` =]", body)]
    assert not missing, missing


def test_every_environment_variable_the_code_reads_is_documented():
    text = (DOCS / "configuration.md").read_text(encoding="utf-8")
    code = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "vieval").rglob("*.py"))
    names = set(re.findall(r"os\.environ\.get\(\"([A-Z_][A-Z0-9_]*)\"", code))
    assert {"VIEVAL_TOKEN", "VIEVAL_API_KEY", "NVIDIA_API_KEY", "OPENAI_API_KEY"} <= names
    names |= {"http_proxy", "https_proxy", "no_proxy", "key_env"}  # urllib's proxies; the endpoint registry's keys
    assert not [n for n in sorted(names) if f"`{n}`" not in text]


def test_every_route_is_in_the_api_document_with_its_access_and_statuses():
    text = (DOCS / "api.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| `")]
    missing = []
    for rx, name in web.ROUTES:
        path = re.escape(rx.pattern).replace(re.escape("([^/]+)"), r"\{[a-z_]+\}")
        for method in ("get", "post"):
            if not hasattr(web.App, f"{method}_{name}"):
                continue
            row = next((r for r in rows if re.match(rf"\| `{method.upper()}` \| `{path}` \|", r)), None)
            if row is None or not re.search(r"\| [^|]*\b[2-5]\d\d\b[^|]*\|", row):
                missing.append(f"{method.upper()} {rx.pattern}")
    assert not missing, missing
    for needle in (
        "`/healthz`",
        "`/media/{key}/{path}`",
        "`/?token=",
        "`/app.js`",
        "Authorization: Bearer",
        "vieval_session",
        "429",
        "503",
    ):
        assert needle in text, needle


def test_operations_security_contributing_and_the_reverse_proxy_say_what_matters():
    ops = (DOCS / "operations.md").read_text(encoding="utf-8")
    for heading in (
        "Install",
        "Offline install",
        "Upgrade",
        "Backup",
        "Restart and resume",
        "Rollback",
        "Troubleshooting",
    ):
        assert re.search(rf"(?m)^## {heading}\b", ops), heading
    assert "pip install --no-index" in ops and "sha256sum -c" in ops and "--resume-jobs" in ops
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    for heading in ("Threat model", "What is defended", "What is not defended", "Reporting"):
        assert re.search(rf"(?m)^## {heading}", security), heading
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    for needle in ("--python 3.10", "--python 3.12", "ruff", "mypy", "test_offline_contract", "synthetic"):
        assert needle in contributing, needle
    proxy = (DOCS / "reverse-proxy.md").read_text(encoding="utf-8")
    nginx = (ROOT / "deploy" / "nginx.conf").read_text(encoding="utf-8")
    for needle in ("proxy_set_header Host $http_host;", "proxy_cookie_flags", "X-Remote-User"):
        assert needle in nginx and needle in proxy, needle
    assert "--insecure-http" in proxy and "403" in proxy and "TLS" in proxy
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for link in (
        "docs/configuration.md",
        "docs/api.md",
        "docs/operations.md",
        "docs/quality.md",
        "SECURITY.md",
        "CONTRIBUTING.md",
    ):
        assert link in readme, link


def test_the_prepare_extra_is_installed_from_the_wheel_not_a_registry():
    """vieval is published to no registry: `pip install "vieval[prepare]"` would find nothing, or another
    package of that name. The docs install the extra from vieval's own wheel."""
    wheel = 'pip install "./vieval-<version>-py3-none-any.whl[prepare]"'
    paths = [
        ROOT / "README.md",
        ROOT / "README.vi.md",
        *sorted(DOCS.glob("*.md")),
        ROOT / "vieval" / "bench" / "__init__.py",
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert 'install "vieval[prepare]"' not in text, path.name
    for path in (ROOT / "README.md", ROOT / "README.vi.md", DOCS / "operations.md", DOCS / "configuration.md"):
        assert wheel in path.read_text(encoding="utf-8"), path.name
