# Changelog

Every release of vieval, newest first. The version lives in one place, `__version__` in
`vieval/__init__.py` (pyproject.toml reads it). A release is a tag `v<version>` on a commit whose
`__version__` matches and whose entry here is dated; CI checks both, builds the wheel and the source
archive, packs the air-gap bundle and keeps them as job artifacts (`ci/release_check.py` refuses a tag
whose entry still says "unreleased"). Nothing is published to a registry.

## [0.1.0] - 2026-12-12

The first release. Development builds before it were labelled 0.1.0 (2026-12-09), 0.2.0 and 1.0.0; none was
tagged or released, and the GPU results in `experiments/results/` name the build each one ran. This entry lists
what changed since the first of those builds, whose own notes close this file.

### Added

- **Licence: Apache License 2.0** (`LICENSE`), with `NOTICE.md`. It lists each public benchmark's own licence (some
  are non-commercial), says the repository holds scores and counts of them and never their data, and names the
  teasers' typeface. The package metadata says `License-Expression: Apache-2.0`; building it needs setuptools 77.
- **GitHub Actions** (`.github/workflows/ci.yml`): the checks GitLab CI runs, the demo, the build and, on a tag, the
  air-gap bundle with its SHA256SUMS.
- **Teasers.** The READMEs open with two short animations: one answer scored twice (official 0, fair 1, and 0
  both ways without its diacritics), and the web page on the demo. With two stills, they are built by
  `docs/teaser/build_teasers.py` from vieval's own output: `vieval demo` with a drawn picture for each item, the
  scorer, and `vieval serve` in a headless browser. `provenance.json` lists every value they show, and
  `tests/test_teaser.py` checks those values against today's scorer. The font is Be Vietnam Pro (SIL OFL 1.1).
- **Video question answering end to end.** An item's `video` is one `video_url` part; `--video-mode`
  sends it as a `file://` path, base64 or an `http` URL under `--media-base-url`; `doctor --video`
  checks that the server reads a clip the way the run will. The web page plays clips (byte ranges) and
  shows a frame of each as its thumbnail.
- **Benchmarks whose references are withheld** (`"references": "withheld"`, or `"partial"`): answered
  and measured (answered, parsed, valid form, language, latency, cut answers), not scored; a native
  reader judges them on the review page. `from-tar` reads TAR-Bench's test format.
- **`experiments/tar_official.py`: TAR-Bench's own metrics for a run.** It re-implements the rules of TAR's
  `evaluate.py` and never runs TAR's code:
  - the yes/no and letter readers;
  - temporal mean IoU over the answers TAR can parse;
  - BERTScore F1 for the open-ended tasks, with `--bertscore`;
  - the nine-task leaderboard mean and the ten-task research mean.

  It puts these beside vieval's scores and counts the answers the two read differently. The results of the
  first GPU video runs (four models on TAR-Bench, every media mode and NeMo Gym) are in
  `experiments/results/gpu-2026-12-10-video/`.
- **Why a run is incomplete, on the page.**
  - metrics.json counts each benchmark's failed items by `error_kind`, in `error_kinds`: media, request,
    transport, response, refused or local (a request this machine could not build or send).
  - The leaderboard writes the reason under an incomplete score, e.g. "12 with no clip or image on this machine".
  - The run page lists each reason with what to do about it.
  - A run imported from Gym calls its missing items "no Gym rollout"; a vieval run calls them "not asked".
  - Metrics scored before this change keep working: the page counts the kinds in predictions.jsonl.
- `run --max-errors N|N%`, `--max-consecutive-failures N`, `--retries N`, `--allow-changed-settings`,
  `--break-lock`; `score --strict`, `--break-lock`; `pack` without `--bench` (the code alone).
- `serve --tls-cert/--tls-key`, `--token-file`, `--insecure-http`, `--endpoint NAME=URL` and
  `--endpoints FILE.json`.
- `"format": 1` in run.json, metrics.json, benchmark.json and review.json.
- run.json records the generation settings (system prompt, extra body, structured-output style,
  thinking, max tokens per task, media modes, temperature, seed) and each benchmark's card and split
  SHA-256.
- This changelog; CI on Python 3.10, 3.12 and 3.13, a build job and a tag-only release job.
- **CI hygiene.** ruff (lint and a format check) and mypy, configured in pyproject.toml and pinned in
  CI; JUnit and Cobertura coverage reports as artifacts (91% of the package); GitLab's SAST and Secret
  Detection templates (not blocking yet); a manual NeMo Gym job (Python 3.13.14, nemo-gym 0.7.0, gym/'s
  own tests). The code base is ruff-formatted (`.git-blame-ignore-revs` skips that commit).
- **The server's logs.** `serve --log-level debug|info|warning|error` and `--log-format text|json` (one
  JSON object per line on stderr, the banner included). An access log, one record per request (client,
  user, method, path, status, bytes, ms), never holds a token, a cookie, a header or a body: a query
  parameter named like a credential keeps its name and loses its value. Errors are logged with their
  trace.
- **An audit log**, `<runs>/vieval-audit.jsonl`: who started, stopped and ended each job (with the form
  that asked for it, never a key) and who saved each review verdict (never the note's text).
- `serve --user-header NAME` names the user from a header a trusted reverse proxy sets; without the flag
  no header names a user, and the client's address is recorded.
- **Jobs outlive the server.** Each job the page starts is written to `<run>/job.json` (its state and
  the form that asked for it, never a key). On SIGTERM or Ctrl-C, `serve` stops taking jobs, stops its
  runs at once and waits up to 20 s for a scoring; each job ends `interrupted`, its files whole, and
  `serve` exits 0. At start, `serve` lists the jobs a previous server left interrupted (a restart, a
  crash) and `serve --resume-jobs` starts them again where they stopped, through every check a page
  request passes. A run folder holding only its job.json can be started again from the page.
- **Bounded memory.** `run`, `doctor` and `serve --max-base64-mb MB` (default 32): an image or clip
  above the cap is refused in base64 mode, before the run sends anything (exit 2), with the advice to
  send it as a file or over http; a 100 MB clip would otherwise sit in memory about eight times, per
  worker; and whatever the workers and jobs, at most 128 MB of base64 media are in requests at once
  (a request waits for room). `serve --cache-mb MB` (default 256) bounds the web app's cache in bytes, least recently used
  first; it was bounded by entry count (512 entries held 177 MB after two 10k-item runs).
- `GET /healthz`: no token, any Host; `{"status": "ok"}`, or 503 with `stopping` (serve is shutting
  down) or `unavailable` (the runs folder cannot be written), and nothing else.
- `serve --max-jobs N` (default 3, the old fixed limit).
- **Air-gapped deployment.** `pack --wheel FILE` carries vieval's built wheel under `wheels/` (for
  `pip install --no-index` on the other side; it must be this version's), and `pack` prints the
  SHA-256 of the wheel and of the bundle in `sha256sum -c` form, to check out of band. `vieval health`
  probes `/healthz` (https, then http, on 127.0.0.1) for a container's HEALTHCHECK. `deploy/` holds a
  slim, non-root Dockerfile that installs the wheel offline, a hardened systemd unit (the token in a
  0600 EnvironmentFile, ProtectSystem=strict, the runs folder the only writable path, SIGTERM with
  time to drain) and a read-only, capability-free compose example with a fixed hostname (so a recreated
  container takes over a lock its killed predecessor left), and an nginx configuration that keeps the
  first-visit token out of nginx's access log. The release job packs the wheel.
- **Documentation:** `docs/configuration.md` (every command, flag and environment variable),
  `docs/api.md` (every route with its access rule and statuses), `docs/operations.md` (install, offline
  install, upgrade, backup, restart and resume, rollback, troubleshooting), `docs/reverse-proxy.md` with
  `deploy/nginx.conf`, `SECURITY.md` and `CONTRIBUTING.md`. A test keeps the flags, variables and routes in
  the documents.
- **NeMo Gym.** `vieval.gymio` and `gym/`: vieval's scoring as a NeMo Gym 0.7.0 environment (the
  `vieval_vqa` resources server and four benchmarks: MTVQA-vi, ViInfographicVQA, VMMU, OpenViVQA dev),
  a Gym reward equal to vieval's score, and a parity check (0 mismatches in 12,000 answers).
  `vieval export-gym` writes Gym rows from benchmark folders; `vieval import-gym` turns Gym's rollouts
  into a run folder (`python -m vieval.gymio export|import`, the same commands). A benchmark spec may pin
  a Hugging Face dataset revision.
- **Video in the Gym export.** A video item becomes one `input_video` part (`video_url`: a `file://` URL
  or, with `--media data`, the clip inline), which NeMo Gym 0.7.0's `vllm_model` sends to vLLM as the
  `video_url` part `vieval run` sends; images still come first. In data mode an image or clip over 32 MB
  is refused, as `vieval run` refuses it in base64 mode. An item whose image or clip is missing gets no
  row (NeMo Gym 0.7.0 stops a whole run at the first row the model server fails); the export says how many it
  left out, and the import counts them as unanswered.
- **vieval_vqa verifies a response that echoes a JSON-schema text format** (a time span asked under the
  constraint). It answered HTTP 500 before, and Gym stopped the run there.

### Changed

These change what a run reports or what a script sees; read them before upgrading.

- **A failed call is no answer, not a wrong one.** Its item is left out of every score and of paired
  comparisons (it scored 0 before), and each benchmark reports `answered`, `errors`, `missing` and
  `left_out`. A run with a failed or missing item has status `incomplete`, everywhere it is read.
- **Exit codes.** `run` exits 3 when failed items exceed `--max-errors` (default 0) or the endpoint
  stops answering, 2 when it refuses to start or stops on a configuration problem, 130 on Ctrl-C and
  143 on SIGTERM. `finished` is set only when every item has an answer.
- `run_benchmarks` returns a `RunResult` (path-like) instead of a `Path`.
- **The web page reaches only registered endpoints or this machine.** It no longer sends
  `VIEVAL_API_KEY`, `NVIDIA_API_KEY` or `OPENAI_API_KEY` anywhere: register an endpoint with
  `key_env` instead. It never shows a model server's error body.
- **The token is exchanged once for a cookie.** `/?token=` works on the page address only; the API,
  assets and media take the session cookie or `Authorization: Bearer`. A non-loopback `--host` needs
  TLS or `--insecure-http`.
- No call to a model server follows a redirect.
- `demo --out` refuses a non-empty folder it did not write.
- Resuming a run under other settings, or after its benchmark files changed, is refused unless
  `--allow-changed-settings`.
- `--server` takes http:// and https:// addresses only: urllib would also have opened `file:`, `ftp:`
  and `data:` URLs.
- Warnings about run folders (a lock taken over, benchmark files changed since a run) join the server's
  log under `vieval serve`; the command line still prints them on stderr.
- **The web token must be at least 16 characters** (it was 8): nothing limits how often one can be tried.
  `serve` refuses a shorter one (exit 2) and says how to make a long one.
- **A model server's address is a base URL.** `--server`, `--endpoint`, `--endpoints` and the page refuse
  `user:password@`, a query and a fragment (urllib could not send the credentials, a query broke the paths
  vieval appends, and a key in it would have reached job.json and the audit log).
- **The Gym export constrains closed answers by default**, as `vieval run` does (it sent no constraint unless
  `--structured`). Export with `--no-structured` (prepare: `structured=false`) for the rows it wrote before.
- **A bundle's manifest is `MANIFEST-<created>-<id>.json`** (it was `MANIFEST.json`), so bundles unpacked into one
  folder keep each theirs. A script that read MANIFEST.json from a bundle reads the one `MANIFEST-*.json` at its
  root. `verify <folder>` also reports files no manifest lists inside the folders a bundle carried.
- **More exit codes follow the README.** A bad argument is one line and exit 2 everywhere (a missing path, a
  folder that is not a benchmark or a scored run, an unanswered model list without `--model`, a missing
  `prepare` extra): `new` into a non-empty folder and `prepare` of an unknown name exited 1. `doctor` exits 1
  when the structured-output style a run would use is not applied (it exited 0).
- **`compare` and `card` say "no evidence of a change"** where they printed `same`. A script that read the word
  reads the web API's `verdict`, which keeps `same`.
- **An imported Gym run with a failed call is incomplete**, as a `vieval run` with one is: its run.json has the
  schema `vieval run` writes (`status`, `counts`, `generation`), and `finished` only when every item has an answer.

From an edge-case sweep (2026-12-11, see Fixed):

- **Refused before anything is asked** (one line, exit 2, no folder left behind), where a run used to start:
  - `--limit`, `--n`, `--max-consecutive-failures` and `prepare --limit` below 1 (`--limit 0` asked every item,
    `-3` all but three); a `--timeout` that is not a finite number above 0; a port outside 0–65535; an
    `--extra-body` that is not a JSON object, or holds NaN or Infinity.
  - `run --lang` other than vi or en, unless every benchmark's card has prompts in that language. A
    `question_<lang>` field alone no longer counts: its question went out inside English instructions.
  - A benchmark given twice is asked once; two folders whose cards share a name are refused, since their answers
    would mix.
  - Items without an id or sharing one, an image or video that is not a path, and an id, task or card name that
    UTF-8 cannot carry.
  - `--image-mode` or `--video-mode http` without `--media-base-url`, when the items asked carry that kind of
    media (`doctor`: `--video-mode http` with `--video` only, since its own image goes as base64).
  - `report`, `card`, `compare`, `review` and `score` refuse a run.json or metrics.json that is not a JSON object.
  - `export-gym` refuses a row its verifier would refuse (naming the item and the field), and two `--bench`
    folders that hold one benchmark.
- **`error_kind` "local".** A request this machine could not build or send (a media path that leaves its folder,
  a task this vieval does not know, text UTF-8 cannot carry) is never sent. It was recorded as the server's reply
  (`response`); it now says "local", the page names it, and it never counts toward `--max-consecutive-failures`.
- An answer whose `message` is null is a failed call (`response`), where it was an empty answer.
- An API key of 8 characters or more that a server quotes back is redacted from the records, run.json and the
  terminal. A shorter one is taken for a placeholder (`none`, `EMPTY`), and the server's words are kept whole.
- **Small paired comparisons are more careful.** The paired p is never below 2/2^m, m the items that moved: the
  least an exact sign-flip test on those items allows. Five changed items or fewer never read as better or worse.
- **The scoring reads more answers as written,** so scores of runs holding such answers can move: a label in
  markdown bold (`**Đáp án:** B`, `**Trả lời**: Không`) is a label for letters and yes/no; "0,250" and "0.500"
  are decimals on the number rung, not thousands; in a code, the digits after a hyphen that follows a letter stay
  as written ("29A-123.40" no longer matches "29A-123.4").
- `from-tar` refuses an mcq reference whose letter it cannot read, naming the item, where it took a word's first
  letter; a blank translation leaves its item English.
- `import-gym` names the items that changed since the export, says when Gym sent other sampling settings than the
  rows ask, and takes the structured-output style from the closed items' rows.
- `demo --out` replaces an earlier demo's folder only while it holds nothing else: a reader's review.json or a web
  job's job.json there is kept, and named. What a file browser leaves (`.DS_Store`, `Thumbs.db`) never counts.
- `check` reports much more (docs/configuration.md): what it cannot read, what a run would stop on, and what a
  run would score wrong without a word.

Settled after the sweep (2026-12-11): what its reviews left as design calls, each now refused or bounded:

- **A benchmark is its folder.** A split file the card places outside the benchmark's folder (by "..", an
  absolute path or a link) is refused by every reader, as a media path outside the media folder already was:
  `check` reports it, `run` and `score` refuse it in one line (exit 2), the web page leaves the benchmark out, and
  `pack` will not carry it. Media keep their `media_root`.
- **A split with no item** is a problem for `check`, and `run` refuses it before anything is asked.
- **`run --out` in a benchmark folder** (or the folder itself) is refused before anything is asked: the run's
  files would mix with the benchmark's, and `pack --bench` would carry them.
- **An answer is read within bounds.** A call reads at most 64 MB of an answer (more is a failed call, not asked
  again), and an answer must arrive in full within `--timeout` of its start (past that, a read timeout: asked once
  more). Before, a server sending a byte now and then held a worker for good, and an endless body took its memory.
- **Bundles:** two names that differ only in letter case or Unicode form, one file on macOS or Windows, are
  refused by `pack`, `verify` and `unpack` (which writes nothing).

### Fixed

From an edge-case sweep (2026-12-11): seven areas, one agent each hunting and fixing with a test that failed
before its fix, a second agent reviewing each area, then one repair round. Each was a traceback, a 500, a hang,
a wrong count or a lost answer:

- **Scoring.** A long run of spaces after a label took seconds to minutes to read (cubic), and a ```` ```json ````
  fence left open grew the same way: both read in linear time now. A temporal answer holding a 4,300-digit number, an item meta that
  is not an object, and a decomposed (NFD) "Có" stopped the scoring or failed the format check.
- **`experiments/tar_official.py`.** A translated TAR bench (`Có`/`Không` references), items without a reference,
  a predictions line cut short, a `--limit` run and an answer whose JSON Python cannot decode each stopped it or
  miscounted.
- **The runner.** An answer holding U+2028, U+2029 or U+0085 was split in two, and asked again on every resume.
  An answer given as a list of parts, odd fields beside it, half a surrogate pair, or JSON nested too deep to read
  crashed the run or lost the answer. A symlink loop among base64 media stopped the whole run; an item of a task
  this vieval does not know broke a run under `--lang en`. A failed call read the server's whole error body (64
  MB in the test) to quote 4 KB of it. A run stopped because structured outputs were ignored was recorded
  complete. A server that hangs up without answering was called a reset connection. A `--media-base-url` with a
  query (a signed address) put each item's path after the query, and an absolute media path went out as
  `base//abs/path`.
- **Data and reports.** `demo` deleted a reader's review.json from an older demo's folder, and `--out .` failed the
  second time. `check` raised on a card or split that is a folder or unreadable, on a name past the file system's
  limit and on damaged lines. `report --by` merged two runs whose folders share a name; a `|` or a line break in
  a name broke a Markdown table; split ids mixing numbers and text stopped `compare`; a comparison left empty by
  failed calls read "unscored"; `prepare` gave two images one file. A card that is not a JSON object stopped
  every command with a traceback.
- **The command line.** A damaged lock file (not UTF-8, nested, a number too large) gave a traceback, and a lock
  path that is a folder or a pipe could not be cleared (a pipe hung `score` for good). A damaged run.json or
  metrics.json, an `--out` that `pack` or `export-gym` cannot write, and `from-tar` on a file it cannot convert
  gave tracebacks. `verify`, `unpack` and `check` printed crafted names raw (escape sequences). `unpack` that
  failed part-way said "nothing extracted", and one blocked by a file in its way wrote half the bundle. A bundle
  member spelling a path another way (`./a`, `a//b`) passed `verify`. A token file saved with a byte-order mark
  was refused; `score` called a run whose benchmark moved "not a run folder"; `report --out x.HTML` wrote
  Markdown; the release check took a version with two changelog entries.
- **NeMo Gym.** Choice options that are numbers left the rows' option texts as numbers; `vi_fidelity` misread
  time spans; `import-gym` stopped on a line cut inside a character, took rows whose provenance disagrees, and
  blamed Gym for max tokens changed since the export; `parity.py` stopped on a run not scored yet; `export-gym`
  advised `--allowed-local-media-path /` and left a `.tmp` on an `--out` it could not write.
- **The web app.** An item numbered 0 could not be opened or reviewed. One damaged run.json, metrics.json,
  review.json or scores.jsonl (a list id, a 4,300-digit number, nesting too deep, bytes that are not UTF-8), a
  card or split line it cannot read, a JSON body Python cannot read, or a byte range with a number too long for
  int() answered 500, often on every page. Counts that are not whole numbers reached the page, an older run's
  failure reasons re-read all its answers on every request, and an unscored Gym import's page said to run again
  for items that have no Gym rollout.
- **Across areas.** A predictions.jsonl line that json.loads refuses (4,300 digits, nesting too deep) or whose id
  is a list stopped `vieval score` and the run's pages; `report`'s line for an incomplete run raised on counts
  that are not whole numbers (the page's card answered 500); an endpoint's repr showed its API key.
- **A hand-made predictions record.** An answer that is not text (a number, a list, an object, true) was taken as
  its item's latest answer and stopped `vieval score` with a traceback, so the run could not be scored again; a
  `lang` that is a list, or a latency or token count given as text, stopped it too, and a latency of Infinity
  reached metrics.json, which no strict JSON reader takes. vieval writes an answer as text: a record whose answer
  is of another kind is skipped like a line cut short (the item keeps its own answer), and a language, latency or
  token count of the wrong kind counts as unknown.
- **`experiments/tar_official.py` reads the answers `vieval score` scored.** Its own reader of predictions.jsonl
  stopped on a 4,300-digit number, a line nested past the parser or an id that is a list, cut a record at a
  U+2028, and took an item's last record, a hand-made number or list included, where `vieval score` takes the
  latest good answer. It reads them with vieval's own reader now; a scores.jsonl row whose id is a list is left out.
- **The review page's verdict buttons** overflowed a narrow column: at about 960 px the English hint pushed "Khó
  hiểu" out of its button. A narrow row of buttons drops the hint, and a button is never narrower than its label.
- **Docs.** Numbers that did not match their JSON: OpenViVQA's census loss, the laptop ranking on VMMU, a
  same-answer share no file holds, Cosmos3-Edge against random on VMMU, and three in gym/README.md. Also the
  air-gapped SHA-256 check, the connection cap under TLS (closed, never 503), exit 1 for `health`, an audit
  record's fields, and which CI job builds the wheel.
- A test of the leaderboard took the incomplete run by its place in the list; two runs made in one second sort
  either way, and under load the other came first. It takes the run by its name.
- A test of the access log expected its records in the order of the requests; each request's thread writes its
  own after the answer has gone, so the order varies (seen once in CI).

From an independent production-readiness audit:

- The web app sent the operator's API key to any address a page typed, followed redirects with it and
  echoed upstream error bodies.
- A run whose every call failed exited 0, set `finished` and scored 0.0.
- `demo --out` deleted the target folder, a run's review.json included.
- Two `run` commands on one `--out` asked every item twice; nothing locked a run folder.
- run.json, scores.jsonl, metrics.json and a card could be left half-written by a crash.
- The web server's connections had no timeout and no cap: idle sockets held a thread each.
- The token rode in every URL and was printed at start.
- Ctrl-C waited out every request's retries (17 s at `--timeout 3`) and printed a traceback; retries
  used a fixed backoff without jitter, ignored Retry-After and retried read timeouts three times.
- Resume checked only the model and the language.

From the second production-readiness pass:

- `/api/power?n=` with a blank value answered 500 (found by mypy, now run in CI with ruff).
- `serve` stopped by SIGTERM (systemd, Docker) killed its jobs mid-write: run.json kept saying
  `running` and nothing said a job was lost.
- A lock left by an earlier process with the same pid (a container restarts its server as pid 1) was
  taken for a live one, so the run folder stayed locked after a restart.
- `pack`, `verify` and `unpack` read every file whole into memory. They hash and copy in 1 MB chunks
  now; `verify` reads a bundle twice at most (a gzip stream is rewound once), checks each member's
  size against the manifest before hashing it and reports a name that appears twice; `unpack` refuses
  a destination with less free space than the manifest declares, and a manifest over 64 MB.
- `/media` served any picture or clip under a benchmark's media folder, and a card's `media_root` may
  point at a whole shared collection. It serves only the files the benchmark's items name now.
- A review sheet cell could start a spreadsheet formula (a model's answer `=HYPERLINK(...)`): cells
  starting with `=`, `+`, `-`, `@`, a tab or a carriage return get a leading apostrophe.
- run.json stored `--server` as given, `user:password@` and `?api_key=` included.
- From the independent reviews of this pass: a job that had just finished could let a new job of the same
  run start and then overwrite its job.json (a job now writes its end before it lets go of its run);
  SIGTERM closed the listener before the jobs stopped, so `/healthz` never said "stopping" (serve now keeps
  answering while it drains, then closes); a second signal at the wrong moment could skip the drain; a
  damaged job.json could keep `serve --resume-jobs` from starting, and a resumed job took its run name from
  the file rather than its folder; a header naming the user counted before the request passed the access
  check, and could forge a text log line; a damaged review.json entry answered 500; a picture named
  `./media/x.png` or in another Unicode form was refused by the new media check; `vieval health` followed
  redirects; the banner printed `[[::1]]`.
- `experiments/reference_runs.sh` (under `set -e`) stopped at the first `vieval run` that exited 3, and
  `gpu_runs.sh` logged it as a failure. Both record an incomplete run (`experiments/lib.sh`:
  `vieval_run`, the command shell-quoted) and go on; any other failure still stops or is logged as
  before. Each batch starts its list empty, so its summary speaks of that batch only.

From an independent release check (2026-12-10):

- The release job checked that CHANGELOG.md had a heading for the version, never its date: a tag could release
  an entry that still said "unreleased". `ci/release_check.py` now refuses it, and CONTRIBUTING.md has the
  release checklist (date the entry, commit, tag `v<version>`). The docs name files `vieval-<version>-...`
  instead of one version's.
- `compare` and `card` printed the verdict "same" where the README and the report say "no evidence of a change".
  They say it now; the web API keeps `same` as its value, which the page has always shown in words.
- `pack --bench` with a missing path or a file exited 0 and wrote a bundle without the benchmark; with a folder
  of benchmark folders it nested them as `bench/bench/...`. A path that holds no benchmark is refused now
  (exit 2, nothing written), and a folder of benchmark folders packs each one, as `serve --bench` reads it.
- Commands answered a bad argument with a traceback and exit 1 where the README promises one line and exit 2:
  `run` against a server that does not answer without `--model` (it also left an empty run folder), a missing
  path in `run`, `report`, `compare`, `card`, `review`, `census`, `power`, `check`, `import-gym`, `verify`,
  `unpack` and `new`, `prepare` without its extra, and an `import-gym` row whose `vieval.run` is not an
  object. Each is one line and exit 2 now, and says what to do. `new` into a non-empty folder and `prepare`
  of an unknown name exit 2 (they exited 1). A run refused before it wrote anything (the base64 cap, a server
  without a model list) leaves no run folder behind. Usage lines name the command as it was started
  (`vieval` once installed; they always said `python -m vieval`).
- `doctor` exited 0 when the structured-output style a run would use was ignored, and the run then exited 2. It
  exits 1 now, and says which style works. It printed "ok" beside an image answer that named another colour
  than the red square's; that answer is marked `??` now (on the page too: `doubt` in `/api/doctor`).
- `report --by <field>` printed nothing when no item had that meta field. The report and stderr say so, with the
  fields the items have.
- `python -m vieval.sim --help` printed nothing and exited 0. The simulated model has a command line now
  (`--bench`, `--port`, `--seed`): docs/operations.md shows it as the offline way to try `doctor` and `run`
  after an install.
- The web page marked every run copied from another machine "scores out of date": it compared the files'
  modification times, which a copy renews. `score` records the SHA-256 of `predictions.jsonl` in metrics.json
  (`predictions_sha256`), and the page compares content; metrics from before it compare counts, never times.
- Following the README's air-gap steps, unpacking a data bundle wrote its MANIFEST.json over the code bundle's,
  so `verify .` checked the data bundle's 6 files instead of 57 and passed a changed `vieval/report.py`. Each
  bundle's manifest has a name of its own now, `MANIFEST-<created>-<id>.json`; `verify <folder>` checks every
  manifest in it, each folder a bundle carried against the newest manifest that carried it, and reports files
  no manifest lists inside those folders (a planted module, an extra split). Bundles and folders with one
  `MANIFEST.json` still verify.
- A downloaded dataset row whose image had no bytes made `prepare` copy whatever local file its path named
  (`Path(value["path"]).read_bytes()`). A path is read only when it lies, symlinks resolved, inside the Hugging
  Face caches the download used (datasets' or the hub's); another is refused with a one-line error (exit 2).
- docs/operations.md said public benchmarks could be prepared again at pinned revisions, and none was pinned.
  Every catalogue entry now pins its Hugging Face commit (the four Gym benchmarks already did; ViTextVQA and
  ViOCRVQA are new), `vieval list` shows it and the card records it. The pins are the commits the 2026-12-09
  folders were prepared from (each repository's head then and since). The Gym prepare scripts' warning about
  a folder without a revision says it is unpinned.
- The docs said `pip install "vieval[prepare]"`, a package on no registry. They install the extra from vieval's
  own wheel: `pip install "./vieval-<version>-py3-none-any.whl[prepare]"`.
- `import-gym` turned a failed model call into a wrong answer: NeMo Gym 0.7.0's vllm_model makes vLLM's 400
  (context length, max tokens) an empty completion cut for length, and a response can say it failed; both
  became the answer "" scored 0, and the run read complete. They are failed calls now, as `vieval run` records
  them: error records, left out of the scores, the run incomplete. The verifier masks them (`mask_sample`,
  `failure_kind: agent_request_failed`), so Gym's means leave them out too. A real truncation stays an answer.
- `import-gym --force` kept the replaced run's `review.json` (a reader's verdicts, now beside another model's
  answers) and `job.json`. Both are moved aside under a timestamped name, and the import says so.
- `import-gym` wrote a run.json without `format`, `status`, `counts` or `generation`, not atomically and without
  the run folder's lock. It writes the run.json `vieval run` writes, as far as the rollouts say, atomically,
  under the lock (another process in the folder: refused, exit 2).
- `gymio.verify(task, "<a string>")` raised AttributeError; a response that is not a Responses object is a
  TypeError saying so.
- A Gym row did not ask what a default `vieval run` asks on closed items: `vieval run` constrains them unless
  told otherwise (`--so-style structured`), the Gym export and the Gym benchmarks' prepare scripts sent no
  constraint, the VMMU card advised `--so-style none` in prose, and the 12,000-answer parity built constrained
  rows, never the ones that shipped. One rule now resolves the style for `vieval run`, `doctor`, the web
  page's New run and the Gym export (`vieval.run.resolve_so_style`): the export constrains closed answers by
  default (`export-gym --no-structured`, `+prepare_script_args.structured=false` drop it), parity verifies the
  rows as they ship and reports a run asked otherwise, and gym/README.md's contract says what still differs
  (thinking is off in the rows). `vieval compare`, the report, the card and the web compare warn when two
  runs were not generated alike (structured outputs, thinking, prompt language, system prompt, temperature,
  extra body, a benchmark's max tokens or prompts).
- `gym/tools/parity.py` crashed on a run holding a video item; such items are skipped and counted (`video`).
- The committed Gym example rows embedded the vieval version that wrote them (`run.vieval: "0.1.0"`), so
  `make_examples.py --check`, and the Gym server's test of it, failed after any version bump. The examples
  carry no version now; they are made as prepare.py ships rows (closed answers constrained) and regenerated.
- The manual CI `gym` job could not pass on a checkout: `gym env test <benchmark>` needs the benchmark's prepared
  rows, which are never committed. It runs what a checkout holds: the server's tests (every committed example
  row among them), the server's wiring (`gym env validate --resources-server`), and `gym/tools/validate_examples.py`,
  Gym's own dataset validation of every committed example file, strict (collate drops an unreadable row and
  exits 0).
- From the independent Python and security reviews of these fixes:
  - `verify <folder>` skipped Python's bytecode cache, which Python runs in place of a source: a planted
    `.pyc` passed. Cached bytecode must now compile from the verified source (bytecode another Python wrote is
    reported), a sourceless `.pyc` is an unlisted file, and a link where a bundle has a folder or a file fails.
    A bundle holding a link, bytecode or a manifest listing nothing is refused; one cut short or not a gzip
    is one line. `unpack` refuses a destination with a link where it writes, before writing anything. `pack`
    writes its bundle aside and renames it in whole, and no longer skips a benchmark kept under a folder named
    like a cache.
  - `import-gym` read a row's `run.split` as a path (`../other` made any .jsonl file the run's items): a split
    is a name of the benchmark's splits now. It says when a benchmark folder came from the rows (not
    `--bench`), removes the old run.json before `--force` writes the new answers (a crash in between never
    leaves the old counts over them), moves a stale `review.json` or `job.json` aside even without `--force`,
    keeps a rollout's error text printable and short, and takes an empty `error` field for no failure.
  - A file error on a path the command line named (an existing file as `--out`, a folder that cannot be made)
    is one line and exit 2; one on a path no argument names keeps its traceback (exit 1), so a fault is found.
  - `prepare` reads only an absolute path to a file inside a real cache: a relative path, the cache folder, a
    NUL, and a cache set empty, to the root or to the home folder are refused; the row's text is escaped.
  - `compare`, the report, the card and the web compare no longer crash on odd values in a run.json.
  - Metrics without a digest compare the counts of the scored items only, so leftover answers outside a run's
    subset do not read "out of date".
  - `python -m vieval.sim` answers requests addressed to this machine only, reads at most 256 MB a request and
    keeps no request bodies.
  - `ci/release_check.py` refuses in one line when it cannot read the changelog; parity reports a run.json
    style it does not know and stops on an export fault other than a clip; `validate_examples.py` removes an
    old count before Gym writes a new one.

From the GPU runs of 2026-12-10 (vLLM 0.35, NeMo Gym 0.7.0):

- `doctor --video` never sent the clip to a server started for clips only, as the README's video recipe starts
  vLLM (`--limit-mm-per-prompt '{"image": 0, "video": 1}'`): the server refused the red image, and doctor
  stopped there with `NO image input` and exit 1. With `--video`, a refused image no longer ends the checks:
  structured outputs and the thinking switch are asked without an image, and once the clip is read image input
  is `??` (the server reads no images, which is fine for a set of clips only), so the recipe exits 0. An
  ignored constraint or an unread clip still exits 1; without `--video`, and on the web page, nothing changes.
- `vieval health` called every failed probe "unreachable" and dropped the cause: against `https://<LAN
  address>:9443/healthz` with a self-signed certificate, the cause was CERTIFICATE_VERIFY_FAILED. The line on
  stderr now says why each address failed (`https://...: certificate verify failed (self-signed certificate);
  http://...: connection refused`), and a certificate nothing here vouches for names the remedy. The new
  `health --cafile FILE` trusts the server's own certificate or its CA (Python's `SSL_CERT_FILE` still works);
  a missing or unreadable file is one line and exit 2. A loopback probe still skips the check, so a container's
  HEALTHCHECK is unchanged, and a failed probe still exits 1.
- A missing image or clip looked like a server outage. In file mode the server reads each `file://` path
  itself, and vLLM 0.35 answers HTTP 500 for one that is not there; `run` retried each such item as a busy
  server and counted it toward `--max-consecutive-failures`, so 20 in a row would have stopped a healthy run
  (12 in a row on the GPU stayed under it). Before it sends anything, `run` now warns how many items name an
  image or clip that is not on this machine, with the first paths; it still asks them, since a server may read a
  path this machine cannot. One the server then fails is recorded at once as `media not found on this machine:
  <path>` (`error_kind` `media`): never retried, never counted toward that stop, still a failed item toward
  `--max-errors`, the run incomplete. In base64 mode such an item fails the same way without being sent (it
  said `FileNotFoundError` before); over http nothing is looked for here. The page's runs behave the same.
- `vieval serve` on a port already taken ended in a traceback and exit 1. The failed bind calls the server's
  cleanup, which touched state set only after the bind, and its AttributeError hid the OSError. It now prints
  `cannot listen on <host>:<port>: ...` in one line and exits 2, as the README promises.

## Development build 0.1.0 - 2026-12-09 (not released)

The first version: benchmarks in one folder format (public sets prepared on a connected machine,
your own with `new`); runs against any OpenAI-compatible endpoint with structured outputs; official
and fair scores with the Vietnamese normalisation ladder, language fidelity and intervals; paired
comparisons, the report, the progress card and the native reviewer's sheet; the air-gap bundle;
the web app (`serve`); reference runs of small models on Vietnamese benchmarks.
