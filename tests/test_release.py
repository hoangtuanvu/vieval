"""Release discipline: one version source, a changelog entry for it, and a CI that tests the oldest
supported Python, builds, and releases from tags only. Text checks (no TOML or YAML parser: the
standard library of Python 3.10 has neither)."""

import re
import tarfile
from pathlib import Path

import pytest

from vieval import __version__
from vieval.bundle import verify
from vieval.cli import main as cli

ROOT = Path(__file__).resolve().parents[1]


def project_table() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return text.split("[project]", 1)[1].split("\n[", 1)[0]


def test_the_version_lives_in_one_place():
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)
    project = project_table()
    assert not re.search(r"(?m)^version\s*=", project)  # no second copy to drift
    assert re.search(r'(?m)^dynamic\s*=\s*\["version"\]', project)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'(?m)^version\s*=\s*\{\s*attr\s*=\s*"vieval\.__version__"\s*\}', pyproject)


def test_the_changelog_has_an_entry_for_this_version_and_the_first():
    log = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert re.search(rf"(?m)^## \[{re.escape(__version__)}\]", log)
    assert re.search(r"(?m)^## \[0\.1\.0\]", log)


def test_ci_tests_every_supported_python_builds_and_releases_from_tags_only():
    ci = (ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
    assert re.search(r'PY:\s*\["3\.10",\s*"3\.12",\s*"3\.13"\]', ci)
    assert 'uv run --no-project --python "$PY" --with pytest' in ci
    assert "workflow:" in ci and "$CI_OPEN_MERGE_REQUESTS" in ci  # no duplicate MR + branch pipelines
    assert "python3 -m vieval demo --out demo-out" in ci and "uv build" in ci
    release = ci.split("\nrelease:", 1)[1]
    assert "$CI_COMMIT_TAG" in release and "vieval pack" in release and "vieval verify" in release
    assert "tags: [perflab, os/linux, type/docker, size/medium]" in ci
    assert "ghcr.io/astral-sh/uv:" in ci
    commands = "\n".join(line for line in ci.splitlines() if not line.lstrip().startswith("#"))
    assert not re.search(r"twine|uv publish|pypi|registry", commands, re.I)  # nothing published outside


def job(ci: str, name: str) -> str:
    """A top-level job's block of .gitlab-ci.yml, up to the next top-level key."""
    m = re.search(rf"(?ms)^{re.escape(name)}:\n(.*?)(?=^\S)", ci + "\nend:")
    assert m, f".gitlab-ci.yml has no job {name}"
    return m.group(1)


def test_ci_lints_formats_type_checks_and_reports_tests_and_coverage():
    ci = (ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.ruff]" in pyproject and "[tool.ruff.lint]" in pyproject and "[tool.mypy]" in pyproject
    ruff, mypy = re.search(r"ruff@(\d+\.\d+\.\d+)", pyproject).group(1), re.search(r"mypy@(\S+)`", pyproject).group(1)
    lint, types = job(ci, "lint"), job(ci, "typecheck")
    assert f"uvx ruff@{ruff} check ." in lint and f"uvx ruff@{ruff} format --check ." in lint  # the versions pinned
    assert f"uvx mypy@{mypy}" in types
    test = job(ci, "test")
    assert "--junitxml=junit.xml" in test and "--cov=vieval" in test and "--cov-report=xml:coverage.xml" in test
    assert "junit: junit.xml" in test and "coverage_format: cobertura" in test and "path: coverage.xml" in test
    assert re.search(r"(?m)^\s+coverage: '/TOTAL", test) and "when: always" in test


def test_ci_runs_gitlabs_scanners_and_a_manual_gym_job_without_blocking():
    ci = (ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")
    assert "- template: Jobs/SAST.gitlab-ci.yml" in ci and "- template: Jobs/Secret-Detection.gitlab-ci.yml" in ci
    for name in ("sast", "secret_detection"):
        assert "allow_failure: true" in job(ci, name), name
    gym = job(ci, "gym")
    assert "when: manual" in gym and "allow_failure: true" in gym
    assert "--python 3.13.14" in gym and "nemo-gym==0.7.0" in gym and "cd gym" in gym
    assert "gym env test --resources-server vieval_vqa --search-dir ." in gym
    assert "gym env validate --resources-server vieval_vqa --search-dir ." in gym
    assert "python3 tools/validate_examples.py" in gym
    # A fresh checkout has no prepared benchmark rows (they are dataset items, never committed): the job
    # must not run what needs them.
    commands = [line for line in gym.splitlines() if line.strip().startswith("- ")]
    assert not [c for c in commands if re.search(r"gym env (test|validate) (?!--resources-server)", c)], commands
    assert "tags: [perflab, os/linux, type/docker, size/medium]" in ci and "ghcr.io/astral-sh/uv:" in ci


def test_a_code_only_bundle_needs_no_benchmark(tmp_path):
    out = tmp_path / f"vieval-v{__version__}-bundle.tar.gz"
    assert cli(["pack", "--out", str(out)]) == 0
    assert verify(out) == []
    with tarfile.open(out) as tar:
        names = tar.getnames()
    assert (
        "vieval/__init__.py" in names
        and "vieval/static/app.js" in names
        and not any(n.startswith("bench/") for n in names)
    )


# --- the release job: a tag needs a dated changelog entry --------------------------------------------


def release_check():
    """ci/release_check.py, the script the release job runs (loaded by path: it is not a package)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("release_check", ROOT / "ci" / "release_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHANGES = """# Changelog

## [{version}] - {date}

### Added

- Something.

## [0.1.0] - 2026-12-09

The first version.
"""


@pytest.mark.parametrize(
    "date,tag,ok",
    [
        ("2027-01-15", "v1.2.3", True),
        ("unreleased", "v1.2.3", False),  # the entry is not dated yet
        ("", "v1.2.3", False),
        ("2027-13-45", "v1.2.3", False),  # not a date
        ("15/01/2027", "v1.2.3", False),
        ("2027-01-15", "v1.2.4", False),  # the tag names another version
        ("2027-01-15", "1.2.3", False),
    ],
)
def test_the_release_job_needs_a_tag_that_matches_and_a_dated_changelog_entry(tmp_path, capsys, date, tag, ok):
    log = tmp_path / "CHANGELOG.md"
    log.write_text(CHANGES.format(version="1.2.3", date=date).replace(" - \n", "\n"), encoding="utf-8")
    code = release_check().main([tag, "--version", "1.2.3", "--changelog", str(log)])
    assert code == (0 if ok else 1)
    if not ok:
        assert capsys.readouterr().err.strip()  # one line saying why


def test_the_release_job_refuses_a_version_without_an_entry(tmp_path, capsys):
    log = tmp_path / "CHANGELOG.md"
    log.write_text(CHANGES.format(version="1.2.2", date="2027-01-15"), encoding="utf-8")
    assert release_check().main(["v1.2.3", "--version", "1.2.3", "--changelog", str(log)]) == 1
    assert "no entry for 1.2.3" in capsys.readouterr().err


def test_the_release_job_runs_the_check_and_this_version_is_0_1_0():
    release = job((ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8"), "release")
    assert 'python3 ci/release_check.py "$CI_COMMIT_TAG"' in release
    assert __version__ == "0.1.0"
    log = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    # The development builds labelled 0.2.0 and 1.0.0 were never released: folded into 0.1.0, the first release,
    # whose entry is the one the check reads (the 2026-12-09 build's notes keep no version heading of their own).
    assert not re.search(r"(?m)^## \[(0\.2\.0|1\.0\.0)\]", log)
    assert len(re.findall(r"(?m)^## \[0\.1\.0\]", log)) == 1
    # Until the release commit dates it, the entry says unreleased, and the check refuses to release it.
    entry = re.search(rf"(?m)^## \[{re.escape(__version__)}\] - (.+)$", log).group(1)
    assert entry == "unreleased" or re.fullmatch(r"\d{4}-\d{2}-\d{2}", entry)


def test_the_release_checklist_is_in_contributing():
    text = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    checklist = text.split("## Releases", 1)[1]
    for needle in ("unreleased", "date", "v<version>", "git tag", "ci/release_check.py"):
        assert needle in checklist, needle


def test_the_docs_name_no_version_in_file_names():
    """A version bump must not leave the docs naming the old files: they say vieval-<version>-..."""
    found = []
    for path in [ROOT / "README.md", ROOT / "README.vi.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = path.read_text(encoding="utf-8")
        found += [f"{path.name}: {m}" for m in re.findall(r"vieval[-:]v?\d+\.\d+\.\d+\S*", text)]
    dockerfile = (ROOT / "deploy" / "Dockerfile").read_text(encoding="utf-8")
    found += [f"Dockerfile: {m}" for m in re.findall(r"vieval:\d+\.\d+\.\d+", dockerfile)]
    assert not found, found


def test_the_compose_example_tags_the_image_with_this_version():
    compose = (ROOT / "deploy" / "compose.yaml").read_text(encoding="utf-8")
    assert re.search(r"(?m)^\s+image: vieval:(\S+)", compose).group(1) == __version__


def test_the_release_check_refuses_in_one_line_when_it_cannot_read_what_it_checks(tmp_path, capsys):
    check = release_check()
    assert check.main(["v1.2.3", "--version", "1.2.3", "--changelog", str(tmp_path / "missing.md")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("release refused:") and "Traceback" not in err


def test_the_release_check_refuses_a_version_with_two_changelog_entries(tmp_path, capsys):
    """A dated entry with a stale "## [1.2.3] - unreleased" below it (a merge that kept both) released: only the
    first heading was read, so the order decided, and the reverse order was refused as not dated."""
    log = tmp_path / "CHANGELOG.md"
    dated, stale = "## [1.2.3] - 2027-01-15\n\n- x\n", "## [1.2.3] - unreleased\n\n- y\n"
    for body in (dated + "\n" + stale, stale + "\n" + dated, dated + "\n" + dated):
        log.write_text("# Changelog\n\n" + body, encoding="utf-8")
        assert release_check().main(["v1.2.3", "--version", "1.2.3", "--changelog", str(log)]) == 1
        assert "2 entries for 1.2.3" in capsys.readouterr().err
