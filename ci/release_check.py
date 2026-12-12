"""The release job's gate: a tag v<version> releases only a commit whose vieval/__init__.py says that version
and whose CHANGELOG.md entry for it is dated (``## [<version>] - YYYY-MM-DD``). An entry that says
"unreleased", or has no date, stops the release. Standard library only.

    python3 ci/release_check.py "$CI_COMMIT_TAG"           # exit 0, or 1 with one line saying why

CONTRIBUTING.md ("Releases") has the checklist this enforces.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def version_of(root: Path = ROOT) -> str:
    """``__version__`` as vieval/__init__.py writes it (read as text: nothing is imported)."""
    text = (root / "vieval" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'(?m)^__version__\s*=\s*"([^"]+)"', text)
    if not m:
        raise ValueError("vieval/__init__.py sets no __version__")
    return m.group(1)


def problem(tag: str, version: str, changelog: str) -> str | None:
    """Why ``tag`` may not release ``version`` with this changelog, or None."""
    if tag != f"v{version}":
        return f"tag {tag!r} does not match vieval {version}: tag the commit v{version}"
    entries = re.findall(rf"(?m)^## \[{re.escape(version)}\](.*)$", changelog)
    if not entries:
        return f"CHANGELOG.md has no entry for {version} (## [{version}] - YYYY-MM-DD)"
    if len(entries) > 1:  # a merge that kept a dated entry and a stale one: which holds is not the order's to say
        return f"CHANGELOG.md has {len(entries)} entries for {version}: keep one, dated"
    when = entries[0].strip()
    when = when[1:].strip() if when.startswith("-") else when
    if not when or when.lower() == "unreleased":
        return f"CHANGELOG.md's entry for {version} is not dated ({when or 'no date'}): date it, commit, tag again"
    try:  # the form first: Python 3.11's fromisoformat also takes 20270115 and week dates
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", when):
            raise ValueError(when)
        date.fromisoformat(when)
    except ValueError:
        return f"CHANGELOG.md's entry for {version} has {when!r} where a date (YYYY-MM-DD) belongs"
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Refuse a release whose tag, version or changelog date disagree.")
    p.add_argument("tag", help="the tag being released (CI_COMMIT_TAG), v<version>")
    p.add_argument("--version", default=None, help="default: vieval/__init__.py's __version__")
    p.add_argument("--changelog", default=str(ROOT / "CHANGELOG.md"))
    a = p.parse_args(argv)
    try:
        version = a.version or version_of()
        why = problem(a.tag, version, Path(a.changelog).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:  # what it checks cannot be read: no release either
        why = f"{type(e).__name__}: {e}"
    if why:
        print(f"release refused: {why}", file=sys.stderr)
        return 1
    print(f"release {a.tag}: vieval {version}, CHANGELOG.md entry dated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
