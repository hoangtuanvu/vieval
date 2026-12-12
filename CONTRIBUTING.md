# Contributing

## Ground rules

- **The standard library only** in `vieval/`: the evaluation side runs on an air-gapped GPU cluster with
  Python and nothing else. `tests/test_offline_contract.py` fails on any third-party import outside the
  connected-side preparers (`vieval/bench`, which import `datasets` and `huggingface_hub` lazily).
- **Python 3.10 is the floor**: nothing that needs 3.11 or later (`tomllib`, `except*`, `typing.Self`,
  `datetime.UTC`...). Ruff targets 3.10 and CI tests 3.10, 3.12 and 3.13.
- **Synthetic data only** in tests, fixtures and docs: invented questions, one-colour PNGs, sparse clips.
  Never a customer's or partner's name, never real benchmark items or model answers. Benchmarks, runs and
  bundles stay out of git (`.gitignore`).
- **No secrets** anywhere in the repository, tests included: tests make their own fake tokens.

## Setup and checks

[uv](https://docs.astral.sh/uv/) runs everything without installing into your Python:

```bash
uv run --no-project --python 3.12 --with pytest python -m pytest        # the whole suite
uv run --no-project --python 3.10 --with pytest python -m pytest        # the floor
uvx ruff@0.17.6 check .                                                  # lint (pyproject.toml: [tool.ruff])
uvx ruff@0.17.6 format --check .                                         # format (`format .` to apply)
uvx mypy@2.4.1                                                           # types (pyproject.toml: [tool.mypy])
python3 -m vieval demo --out /tmp/vieval-demo                            # the whole loop, bare Python
```

CI runs the same, plus coverage, a JUnit report, GitLab's SAST and secret detection, the build and, on a tag,
the release bundle. The NeMo Gym server's own tests run in Gym's venv (`gym/README.md`; a manual CI job). On
GitHub, `.github/workflows/ci.yml` runs the same checks, the demo, the build and, on a tag, the bundle.

`git config blame.ignoreRevsFile .git-blame-ignore-revs` keeps the reformatting commit out of `git blame`.

## How a change lands

- **Test first.** A failing test that shows the problem (synthetic data, a temporary folder, port 0 for any
  server), then the fix. A web change is tested through HTTP or `web.App`; a run against `vieval.sim`, the
  simulated model server.
- **One logical change per commit**; the message says what changed and why, and names the tests.
- **CHANGELOG.md**: every change a user or a script can see goes under the unreleased version (Added,
  Changed, Fixed). "Changed" is for what breaks or reads differently: say what to do.
- **Docs follow the code.** A new flag or environment variable goes into `docs/configuration.md`, a new route
  into `docs/api.md`; `tests/test_docs.py` checks both. README.md and README.vi.md say the same things.
- **Files on disk** go through `vieval.fsio` (atomic writes, the run-folder lock). Change `FORMAT` only when
  an older vieval would misread a file, and keep reading the format of the release before (N-1).
- **The web page** loads nothing from elsewhere: no CDN, no web font, no outside script.
- **The README's teasers** (`docs/assets/teaser/`) are built from vieval's own output: the demo, the scorer
  and the web page (`docs/teaser/build_teasers.py`; its docstring has the one command). Build them again when a
  change moves what they show; `tests/test_teaser.py` fails when the verdicts they show change.

## Releases

One version source, `__version__` in `vieval/__init__.py`. A release is a tag `v<version>` on a commit whose
`__version__` matches and whose CHANGELOG entry is dated. In every pipeline the `build` job builds the wheel
and the source archive (`uv build`). On a tag the `release` job then runs `ci/release_check.py`, which refuses
a tag that names another version and an entry that has no date or still says "unreleased"; then it packs the
air-gap bundle with that wheel, checks it with `vieval verify`, writes `SHA256SUMS` and keeps it all as job
artifacts. A tag the check refuses still has the `build` job's wheel, but no bundle. Nothing is published to
a registry. Between releases, the entry on top is `## [<version>] - unreleased` and `__version__` is already
the next version.

The checklist, on the commit that becomes the release:

1. **Date the entry:** `## [<version>] - unreleased` becomes `## [<version>] - YYYY-MM-DD` (today, UTC).
   `deploy/compose.yaml`'s `image: vieval:<version>` names the same version (`tests/test_release.py` checks it).
2. **Commit** that change alone: `git commit -am "Release <version>"`, and run the checks above on it.
3. **Tag** it: `git tag -a v<version> -m "vieval <version>"`, then push the tag. `python3 ci/release_check.py
   v<version>` runs the release job's check locally first.
4. **Open the next version:** set `__version__` to it and add `## [<next>] - unreleased` on top.
