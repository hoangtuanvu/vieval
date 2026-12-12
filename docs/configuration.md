# Configuration

vieval has no configuration file. Everything is a command-line flag, plus the few environment variables
below. `python -m vieval --version` prints the version; `python -m vieval <command> --help` prints a
command's flags. Every command shares the exit codes in the README ("Exit codes"): 0 done, 1 a check
found a problem, 2 refused (a bad argument, a path that does not exist: one line, never a traceback), 3
incomplete, 130 or 143 interrupted. Usage lines name the command as it was started: `vieval` when installed,
`python -m vieval` from a checkout.

## Environment variables

| Variable | Read by | What it does |
|---|---|---|
| `VIEVAL_API_KEY` | `run`, `doctor` | The model server's API key, sent as `Authorization: Bearer` to the `--server` address's scheme, host and port only, never after a redirect (none is followed). The first of `VIEVAL_API_KEY`, `NVIDIA_API_KEY` and `OPENAI_API_KEY` that is set wins. |
| `NVIDIA_API_KEY` | `run`, `doctor` | The second choice for that key. |
| `OPENAI_API_KEY` | `run`, `doctor` | The third choice for that key. |
| `VIEVAL_TOKEN` | `serve` | The web app's token when neither `--token-file` nor `--token` is given. At least 16 printable characters, no spaces (`python3 -c "import secrets; print(secrets.token_urlsafe(32))"` makes one). |
| `key_env` (any name) | `serve` | Each endpoint registered with `--endpoints FILE.json` may name a variable (`"key_env": "HOSTED_API_KEY"`); its value is that endpoint's key, sent to that endpoint's scheme, host and port only. The page never sees it. |
| `http_proxy`, `https_proxy`, `no_proxy` | `run`, `doctor` | Python's own proxy settings: the command line's calls to a model server go through them. The web page's calls never do: a proxy would resolve the address itself, past the page's address checks. |
| `SSL_CERT_FILE`, `SSL_CERT_DIR` | `run`, `doctor`, `health`, `serve` | OpenSSL's own, through Python's default TLS settings: the CA certificates an `https://` model server or health route is checked against, in place of the system's. `health --cafile` does the same for one probe. |
| Hugging Face's (`HF_TOKEN`, `HF_HOME`, `HF_ENDPOINT`, ...) | `prepare` | Read by `datasets` and `huggingface_hub` on the connected side, not by vieval. |

`serve` reads no API key of its own: `VIEVAL_API_KEY` and its kin are for `vieval run`.

## Commands

### `demo`

The whole loop against a simulated model, in seconds, with no GPU and no network.

- `--out DIR` (default `demo-out`): the folder it writes (benchmarks, two runs, the report, the card).
  A non-empty folder the demo did not write is refused (exit 2). An earlier demo's folder is replaced only
  while it holds nothing else: a file the demo never writes there (a reader's `review.json`, a web job's
  `job.json`, a run of your own) makes it refuse, naming the file, and nothing is deleted. What a file
  browser leaves (`.DS_Store`, `Thumbs.db`, `desktop.ini`) never counts. `--out .` runs again in place.

### `doctor`

What an endpoint supports, before a long run: its models, image input, each structured-output style,
the thinking switch and, with `--video`, a clip sent the way the run will send it. Each check prints `ok`,
`NO` (failed) or `??` (worth a look: the endpoint answered, but not what the check expects, a red square named
another colour; or, with `--video`, the server reads the clip and no image). Exit 1 when a check failed, the
structured-output style a run would use (`--so-style`) among them: such a run would stop at once with exit 2.
Another style failing is information only.

- The model server flags of `run`: `--server`, `--model`, `--timeout`, `--retries`, `--so-style`,
  `--thinking`, `--image-mode`, `--video-mode`, `--media-base-url`, `--system`, `--extra-body`,
  `--max-base64-mb` (see `run`).
- `--video PATH`: also send this clip the way a run will (`--video-mode`); in http mode, its path under
  `--media-base-url`. A server that refuses images (vLLM started for clips only, `--limit-mm-per-prompt
  '{"image": 0, "video": 1}'`) no longer ends the checks: the structured-output and thinking checks are asked
  without an image, and once the clip is read image input is `??` (the server reads no images, which is fine
  for a set of clips only), not a failed check. Without `--video`, a refused image ends the checks (exit 1).

### `run`

Answer benchmarks with a model, then score them (exit 0, 2 or 3, see the README).

- `--bench DIR` (repeat, required): a benchmark folder.
- `--out DIR` (required): the run folder. Running the same command again resumes it. A benchmark's folder, or a
  folder inside one, is refused (exit 2): the run's files would mix with the benchmark's, and `pack` would carry them.
- `--lang vi|en` (default `vi`): the prompt language.
- `--split NAME`: the split (default: the benchmark's own, test before dev before val).
- `--limit N`: a fixed, seeded subset of N items per benchmark: the same items every time.
- `--seed N` (default 2026): the subset's seed (recorded in run.json).
- `--workers N` (default 8): requests in flight at once.
- `--no-score`: answer only; `vieval score` scores later.
- `--max-errors N|N%` (default `0`): how many items may end without an answer and the run still exit 0.
  Above it, exit 3. Either way a run with a failed item is `incomplete`.
- `--max-consecutive-failures N` (default 20): stop early, incomplete, after N calls in a row could not
  reach the endpoint. An item whose image or clip is not on this machine is not such a call: in file mode
  it is still asked (the server reads the path itself), and an HTTP error for it is recorded at once as
  `media not found on this machine: <path>`, without retries; in base64 mode it fails without being sent.
  Either way it counts toward `--max-errors`, and the run warns how many such items it holds before it sends
  anything (media over http are not looked for here).
- `--allow-changed-settings`: resume a folder although its generation settings or benchmark files changed;
  run.json records the change.
- `--break-lock`: clear the run folder's lock first, once you know its holder is gone.

The model server flags (also `doctor`'s):

- `--server URL` (required): the OpenAI-compatible base URL, `http://` or `https://`, without
  `user:password@`, a query or a fragment (e.g. `http://localhost:8000/v1`); anything else is refused (exit 2).
  The key goes in `VIEVAL_API_KEY`.
- `--model ID`: the model (default: the server's first in `/models`).
- `--timeout SECONDS` (default 180): how long to wait for one answer; a call that times out is retried once. Once
  an answer begins it must arrive in full within the same time, and a call reads at most 64 MB of it: a larger
  answer is a failed call, not asked again.
- `--retries N` (default 3): retries of a busy (429, 5xx) or unreachable server, after its `Retry-After` or a
  jittered wait.
- `--so-style structured|guided|trtedge|none` (default `structured`): how closed answers are constrained:
  vLLM's `structured_outputs`, `guided_choice` (vLLM before 0.12), TensorRT Edge-LLM's `guided_decoding`, or none.
  No benchmark card changes the default; the web page's New run and the Gym export (`export-gym`, the Gym
  benchmarks' prepare scripts) resolve it the same way.
- `--thinking on|off`: send `chat_template_kwargs.enable_thinking` (default: send nothing).
- `--image-mode base64|file|http` (default `base64`): how images travel: in the body, as `file://` URLs the
  server reads itself, or under `--media-base-url`.
- `--video-mode base64|file|http` (default `file`): the same for clips.
- `--media-base-url URL`: the static file server for http media; an item's path is appended.
- `--system TEXT`: a system prompt for every request.
- `--extra-body JSON`: merged into every request body (e.g. `'{"mm_processor_kwargs": {"fps": 2}}'`).
- `--max-base64-mb MB` (default 32): the largest image or clip sent in base64 mode. A larger one is refused
  before anything is sent (exit 2): its bytes would sit in memory several times over, per worker. Send it as
  a file or over http, or raise the cap. Whatever the workers and jobs, a process holds at most 128 MB of
  base64 media in requests at once (about four times that in memory); a request waits for room.

### `score`

Score (or re-score) a run folder: scores.jsonl and metrics.json.

- `run` (positional): the run folder.
- `--strict`: refuse (exit 1, nothing written) when a benchmark's files changed since the run answered;
  without it, a warning.
- `--break-lock`: clear the run folder's lock first.

### `report`

The readout for one or more runs; the first is the baseline.

- `runs` (positional, one or more): run folders.
- `--out FILE`: `.md` or `.html` (by its extension); without it, Markdown on stdout.
- `--title TEXT` (default "Vietnamese VLM evaluation").
- `--by FIELD`: also break scores down by an item meta field (`event`, `camera`, ...). A field no item has is
  said so, in the report and on stderr, with the fields the items do have.

### `compare`

Run B against run A, paired, per benchmark: points, interval, p, verdict, detectable change. When the two runs
were not generated alike (structured outputs, thinking, prompt language, system prompt, temperature, extra body,
a shared benchmark's max tokens or prompt templates: their run.json), a warning on stderr lists the differences,
since a change may come from them; the report, the card and the web page's compare say so too.

- `a`, `b` (positional): the two run folders.

### `review`

A sheet of the most informative answers for a native reader (CSV, UTF-8 with a BOM). A cell that would start
a spreadsheet formula gets a leading apostrophe.

- `run` (positional): the run folder.
- `--out FILE` (default `review.csv`).
- `--n N` (default 30): answers per benchmark.

### `card`

A progress card (Markdown) for a tracking doc: the last run against the one before.

- `runs` (positional, one or more): run folders, oldest first.

### `serve`

The web app over a folder of runs. It binds 127.0.0.1 by default; any other address needs a token, and TLS
or `--insecure-http`.

- `--runs DIR` (required): the folder of run folders; runs started from the page go there too, with the
  audit log (`vieval-audit.jsonl`).
- `--bench DIR` (repeat): a folder of benchmark folders, or one benchmark folder.
- `--host ADDRESS` (default `127.0.0.1`).
- `--port N` (default 8765; 0 picks a free one).
- `--token-file FILE`: the token, from a file (keep it `chmod 600`; a file others can read is warned about).
- `--token TEXT`: the token itself; it shows in `ps`, so prefer `--token-file` or `VIEVAL_TOKEN`.
- `--tls-cert FILE`, `--tls-key FILE`: serve HTTPS with this PEM certificate chain and key (TLS 1.2 or later).
- `--insecure-http`: allow plain HTTP on a non-loopback `--host`; right only behind a proxy that terminates
  TLS on a network you trust (docs/reverse-proxy.md).
- `--endpoint NAME=URL` (repeat): a model server the page may run against, by name: a base URL without
  `user:password@`, a query or a fragment. The page may also type an address on this machine, which gets no key.
- `--endpoints FILE.json`: endpoints with keys, `{"NAME": {"url": "https://...", "key_env": "VAR"}}`.
- `--user-header NAME`: name the user from this request header (e.g. `X-Remote-User`), which a trusted
  reverse proxy sets after it authenticates. Honoured only when given, only once a request has passed the
  access check, and only for 1 to 200 letters, digits, `.`, `_`, `@`, `+` and `-`; safe only when nothing but
  that proxy reaches the server. Without it, the audit and access logs record the client's address.
- `--max-jobs N` (default 3): runs and scorings the page may have going at once; one more is refused (429).
- `--cache-mb MB` (default 256): memory for what the pages compute from runs, least recently used first.
- `--max-base64-mb MB` (default 32): the base64 media cap of the runs the page starts (see `run`).
- `--resume-jobs`: start again, where they stopped, the jobs a previous server left interrupted (a restart, a
  crash). Without it they are listed on the page as interrupted.
- `--log-level debug|info|warning|error` (default `info`, every request in the access log; health checks are
  debug).
- `--log-format text|json` (default `text`): text lines on stderr, or one JSON object per line; in JSON mode
  the banner joins the log, so every line on stderr is JSON.

On SIGTERM or Ctrl-C, `serve` stops taking jobs, stops its runs, waits up to 20 s for a scoring, marks each
job interrupted and exits 0.

### `census`

How a benchmark's references are spelled, and what that costs under exact match (no model needed).

- `bench` (positional): a benchmark folder.
- `--split NAME`.

### `power`

How big a change each benchmark can detect, for a paired comparison at 80% power.

- `--bench DIR` (repeat).
- `--split NAME`.
- `--n N` (repeat): also a set of N items.

### `check`

Validate a benchmark folder before a run (exit 1 on a problem; each is named by its split, line or item):

- missing media, unknown tasks, empty answers, bad letters, duplicate or missing ids, checksums, a split with no
  items, and a split the card places outside the benchmark folder (every command refuses that one);
- what it cannot read: a split line that is not JSON or not an object, a card or split that is a folder or
  cannot be read, a media path the file system refuses (a name past its limit, a folder it may not search);
- what a run would stop on: card fields of the wrong type (`metrics`, `splits`, `media_root`, `prompts`,
  `max_tokens`), a template that does not format, choices or meta that are not an object, an image or video
  that is not a path;
- what a run would score wrong without a word: a question or answer of null, a yes/no reference that reads as
  neither, a temporal reference that is no span, a card whose metrics hold no text metric for its short or open
  items, a primary metric not among its metrics, a template without `{question}`, an item count the split
  disagrees with.

A split or card saved with a byte-order mark (Notepad, Excel) is read. A card that is not a JSON object is one
line and exit 2 in every command.

- `bench` (positional): a benchmark folder.

### `new`

Start your own benchmark folder: a card and four example items to replace.

- `bench` (positional): the folder to make (it must be empty or absent; anything else is refused, exit 2).

### `list`

The public benchmarks `prepare` knows, each with the dataset commit it pins. No flags.

### `prepare`

Download and convert a public benchmark (connected side: `pip install "./vieval-<version>-py3-none-any.whl[prepare]"`,
vieval's wheel with its `prepare` extra), at the commit of its
Hugging Face repository that vieval pins (`vieval list`); the card records it (`prepared_from.revision`).

- `name` (positional): one of `vieval list` (another name is refused, exit 2). Without the `prepare` extra,
  `prepare` says what to install and exits 2.
- `--out DIR` (default `bench`): where the benchmark folder goes (`<out>/<name>`).
- `--split NAME`, `--limit N`: a split, its first N items.
- `--text-only`: skip the images (enough for `census` and `power`, not for a run).

### `from-tar`

Turn a TAR file (a dev set, TAR-Bench's test file, or a translation of it) into a benchmark folder.

- `--gt FILE` (required): a file in TAR-Bench's test format; empty answers make the benchmark unscored.
- `--questions FILE`: JSON `{item_index: translated question}`.
- `--references FILE`: JSON `{item_index: translated reference}` (open-ended items).
- `--videos DIR`: the folder TAR's `video_id` paths resolve under (the card's `media_root`).
- `--lang vi|en` (default `vi`): translated questions, or the English ones.
- `--split NAME` (default `test` for TAR-Bench's test file, else `dev`).
- `--name NAME` (default: the `--out` folder's name), `--title TEXT`.
- `--prompts auto|as-given|vieval` (default `auto`): send questions that carry their own answer instruction
  as they are, or wrap them in vieval's templates.
- `--out DIR` (required).

TAR's own metrics for a run built on such a folder come from `experiments/tar_official.py`. It is not a
vieval command; see the README, "Benchmarks". It takes `--bench`, `--run` (repeatable) and `--bertscore`
(which needs `bert_score` and `transformers==4.57.0`), plus `--device`, `--out` and `--keep-ids`.

### `export-gym`

Benchmark items as NeMo Gym rows (JSONL), asking what `vieval run` asks (also `python -m vieval.gymio export`).

- `--bench DIR` (repeat, required), `--out FILE` (required).
- `--split NAME`, `--limit N`, `--seed N` (default 2026): vieval's seeded subset.
- `--lang vi|en` (default `vi`).
- `--media file|data` (default `file`): images and videos as `file://` URLs (vLLM `--allowed-local-media-path`)
  or inline; inline, a file over 32 MB is refused.
- `--thinking off|on|unset` (default `off`).
- `--structured`, `--no-structured`: constrain closed answers or not. The default is what a default `vieval run`
  does (`--so-style structured`), so a row asks what it asks; `--no-structured` is `--so-style none`.
- `--temperature T` (default 0.0), `--system TEXT`.
- `--no-bench-path`: leave the benchmark folder's path out of the rows (`import-gym` then needs `--bench`).

### `import-gym`

NeMo Gym rollouts back into a vieval run folder (also `python -m vieval.gymio import`).

- `rollouts` (positional): the `rollouts.jsonl` that `gym eval run` wrote.
- `--out DIR` (required): the run folder to write.
- `--bench DIR` (repeat): a benchmark folder, when it is not where the export found it.
- `--inputs FILE`: the materialized inputs (default `<stem>_materialized_inputs.jsonl`).
- `--repeat N` (default 0): which repeat becomes the run.
- `--force`: replace a run already in `--out`; its `review.json` and `job.json` are moved aside as
  `review.replaced-<UTC time>.json` and `job.replaced-<UTC time>.json` (the import says so).
- `--score`: score the run right away.

### `pack`

One `.tar.gz` for an air gap: the code, benchmark folders and, optionally, the built wheel, with a SHA-256 per
file in its manifest, `MANIFEST-<created>-<id>.json`: a name of its own, so bundles unpacked into one folder keep
each theirs. It prints the SHA-256 of the wheel and of the bundle (`sha256sum -c` form) to check out of band.

- `--bench DIR` (repeat): a benchmark folder, or a folder of them (each benchmark folder inside is packed,
  as `serve --bench` reads it); none: the code alone. A path that is missing, a file, or holds no
  benchmark.json, two benchmark folders of one name, a benchmark whose card places a split outside its folder,
  and two files whose names differ only in letter case or Unicode form (one file on macOS or Windows) are refused
  (exit 2): nothing is written.
- `--out FILE` (required).
- `--no-code`: data only.
- `--wheel FILE`: vieval's wheel (`uv build`), carried under `wheels/`; it must be this version's.

### `verify`

Check a bundle against its manifest, or an unpacked folder against every manifest in it: the files each
lists, and any file none lists inside the folders a bundle carried (`vieval/`, `wheels/`, `bench/<name>/`),
each folder against the newest manifest that carried it (exit 1 on a problem). Python's bytecode cache in those
folders must compile from the verified sources; bytecode another Python wrote is reported (remove the
`__pycache__` folders, or verify with that Python). A link where a bundle has a file or a folder is a problem, and
so, in a bundle, are two names that differ only in letter case or Unicode form (macOS and Windows would keep one;
`unpack` writes nothing). A folder from a bundle made by a development build before 0.1.0 (one `MANIFEST.json`) is checked the same way.

- `path` (positional): a `.tar.gz` or a folder.

### `unpack`

Check a bundle, then extract it; nothing is written if a check fails or the destination lacks the space.

- `bundle` (positional): the `.tar.gz`.
- `--to DIR` (required).

### `health`

Probe a vieval server's `/healthz`: exit 0 when it says ok, 1 otherwise (a container's HEALTHCHECK). When no
address answers, one line on stderr says why each one failed (`connection refused`, `no answer within 2 s`,
`certificate verify failed (self-signed certificate)`...); a certificate nothing here vouches for also gets the
remedy, `--cafile` or `SSL_CERT_FILE`.

- `--url URL`: the health route, http(s) only (default: `https://127.0.0.1:<port>/healthz`, then `http://`).
  A loopback probe does not check the certificate (it sends nothing); a probe of another host does. A redirect
  is an answer (exit 1), never followed.
- `--port N` (default 8765).
- `--timeout SECONDS` (default 2), per attempt.
- `--cafile FILE`: the certificate (PEM) a probe of another host trusts, in place of the system's CAs: the
  server's own (the one `serve --tls-cert` uses, self-signed or not) or the CA that signed it. A file that is
  missing or holds no certificate is refused (exit 2).

## Files vieval reads and writes

- A benchmark folder: `benchmark.json`, `<split>.jsonl`, `media/` (README: "Your own test set").
- A run folder: `run.json`, `predictions.jsonl`, `scores.jsonl`, `metrics.json`, `review.json`, `job.json`
  (the last job the web app ran there) and, while a process works in it, `.vieval.lock`.
- The runs folder of `serve`: the run folders and `vieval-audit.jsonl`.
- A bundle: its manifest (`MANIFEST-<created>-<id>.json`; `MANIFEST.json` before 0.1.0) and `vieval/`,
  `bench/<name>/`, `wheels/`.
