# How vieval was checked

Beyond its tests, vieval went through five passes that looked for what the tests had not caught: two
independent reviews, a production-readiness audit and a second pass on what it left, and an edge-case
sweep. Every finding is fixed and has a test. [CHANGELOG.md](../CHANGELOG.md) lists each fix and every change
of behaviour; what is checked on every commit (the tests, CI, the real runs) is in the README's "Status".

## An independent code review (2026-12-09)

It found 9 bugs; each is fixed and has a test:

- the paired p-value;
- hh:mm:ss spans;
- interrupted runs;
- "mười một";
- negated yes/no;
- guessed option letters;
- "TP.HCM";
- decimal formats;
- symlinks in bundles.

## A production-readiness audit (2026-12-09)

It found eight P0 gaps (an API key sent to any address the web page typed, failed runs that looked like
results, `demo --out` deleting a folder, no run-folder lock, half-written files, unbounded connections, the
token in every URL, no release discipline); each is fixed and tested, with three of its P1 items (interrupt
and retry, provenance, file formats).

## An independent release check (2026-12-10)

It found a version that did not match the planned tag, a release job that never read the changelog's date,
failed Gym calls imported as wrong answers, a manifest overwritten by the README's own air-gap steps, a
dataset row that could copy any local file, unpinned public benchmarks, Gym rows that asked without the
constraint a default run sends, and tracebacks where one line and exit 2 were promised, among others; each
is fixed and tested (CHANGELOG.md, "From an independent release check").

## A second pass (2026-12-10)

It closed the audit's other P1 items: restart and shutdown (jobs written to job.json, stopped cleanly on
SIGTERM, resumed with `--resume-jobs`), memory (a base64 media cap, chunked bundles, a cache bounded in
bytes), logs (a redacted access log, JSON lines, an audit log, `--user-header`), air-gapped deployment
(`pack --wheel`, `vieval health`, `deploy/`), the documents in `docs/`, SECURITY.md and CONTRIBUTING.md, and
CI hygiene; and six P2 items (a health route, media only as items name them, `--max-jobs`, formula-safe
review sheets, no credentials in run.json, size checks in `unpack`).

## An edge-case sweep (2026-12-11)

One agent on each of seven areas (scoring, the runner, data and reports, the command line, NeMo Gym, the web
app, the docs) looked for inputs that crash, hang, miscount or lose an answer, and fixed each with a test
that failed before the fix; a second agent reviewed each area, and a repair round settled what the reviews
found. Over a hundred fixes, among them a label reader that slowed to minutes on a long, degenerate answer, a
damaged line that answered 500 on every page, and a demo that deleted a reader's review.json. CHANGELOG.md
lists them, and the behaviour changes ("From an edge-case sweep").
