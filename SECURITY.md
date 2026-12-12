# Security

vieval evaluates vision-language models: it reads benchmark folders, calls model servers and writes run
folders, and `vieval serve` puts the runs behind a web page for a team. This page says what it protects, from
whom, what it leaves to the operator, and how to report a problem.

## Threat model

What is worth protecting:
- **Keys:** the model servers' API keys (`VIEVAL_API_KEY` and its kin on the command line; each registered
  endpoint's `key_env` under `serve`).
- **The web token** and the session cookie derived from it.
- **Data:** benchmark folders and runs can hold licensed or partner data; a native reader's verdicts
  (`review.json`) cannot be made again.
- **The machine:** its files outside the benchmark and run folders, and the services it can reach (a cloud
  metadata service, an internal admin page).

Who might try:
- someone on the network without the token;
- a web page the operator opens in the same browser (cross-site requests, DNS rebinding);
- a model server that is malicious or compromised: its answers, its error bodies, its redirects;
- a hostile bundle, benchmark file or downloaded dataset carried in from elsewhere;
- another user of the same machine.

Who is trusted: the operator who starts vieval (the command line reaches any address it is given), and
anyone who holds the web token.

## What is defended

**Reaching the web app.**
- `serve` binds 127.0.0.1 unless told otherwise; any other address needs a token, and TLS (1.2 or later) or
  an explicit `--insecure-http`.
- The token is shown once (`/?token=`) and exchanged for an HttpOnly, SameSite=Strict cookie (Secure under
  TLS) derived from it; no other URL takes it, it is never written into a URL, never printed and never
  logged. Comparisons are constant-time. Changing the token signs every browser out.
- Without a token, only requests addressed to a loopback name get in (no DNS rebinding); a POST must be JSON
  from the page's own origin (no cross-site requests).
- The page loads nothing from elsewhere (no CDN, no web font); a Content-Security-Policy and the usual headers
  (nosniff, no framing, no referrer) apply to every answer.

**What the page can reach.** It runs models only against endpoints the operator registered, or an address on
this machine. Each address is checked before the call and again when it connects (a name that turns into
another address is refused); link-local and cloud-metadata addresses are never reached; no call follows a
redirect or goes through an environment proxy; a registered key goes to its own endpoint's scheme, host and
port only and never to the page; a failed call shows its status, never the server's answer.

**Keys and credentials at rest.** No key or token is written to run.json, job.json, the audit log or
vieval's own logs. A model server's address is a base URL: `user:password@`, a query and a fragment are
refused on the command line, on the page and in the endpoint registry (and run.json would drop them for a
library caller). In the access log, a query parameter named like a credential keeps its name and loses its
value. A reverse proxy keeps its own logs: `deploy/nginx.conf` writes the page's first-visit token as
`[redacted]` in its access log (docs/reverse-proxy.md).

**Running out of resources.** At most 32 connections are handled at once (more get 503, or under TLS are closed
before their handshake); a client has 30 s to send a whole request; a body is at most 1 MB; `--max-jobs` caps
jobs; the page's cache is bounded in bytes; base64 media above `--max-base64-mb` are refused before a run sends
anything, and at most 128 MB of them are in requests at once across every run of the process; bundles are
hashed and copied in chunks.

**Files.** JSON files are written whole (a crash leaves the old file or the new one); one process works in a
run folder at a time (a lock naming its holder); every format is versioned and a newer one is refused, never
misread. `/media` serves only the pictures and clips a benchmark's items name, inside its media folder, and
never SVG or HTML. `unpack` checks every file's SHA-256 and size, unsafe and duplicated names and the free
space before it writes anything, and extracts with Python's `data` filter where it has one, after checking that
no link stands where it writes. A bundle holding a link, bytecode or a manifest that lists nothing is refused,
and one that cannot be read (cut short, not a gzip) is one line, never a traceback. `verify` on an unpacked
folder checks every bundle's manifest, reports a link where a bundle has a file or a folder, files none lists
inside the folders a bundle carried, and Python's bytecode cache there unless it compiles from the verified
sources: Python runs a cached `.pyc` in place of its source. `prepare` reads a dataset row's image from a local path only inside the Hugging Face caches the
download used (symlinks resolved): a row naming any other file is refused, never copied into the benchmark. A
review sheet cell never starts a spreadsheet formula.

**Accountability.** An access log of every request vieval answers (health checks at debug level) and an
audit log of jobs and review verdicts, with the client's address and, under `--user-header`, the user a
trusted proxy names once the request has passed the access check.

**The supply chain.** The evaluation side and the web app are the Python standard library alone (a test holds
the package to it); the container image installs vieval's own wheel with `pip --no-index`; `pack` prints the
SHA-256 of the bundle and the wheel for a check through another channel.

## What is not defended

- **Everyone with the token is fully trusted.** There are no accounts or roles: a token holder can read every
  run and benchmark, save verdicts, and start runs against the registered endpoints (which may cost money).
  `--user-header` names users; it does not restrict them.
- **`--user-header` trusts its header.** Safe only when nothing but the proxy that sets it can reach vieval.
- **`--insecure-http` sends the token and every page in clear** on the network between the proxy and vieval.
- **There is no rate limit or lockout on the token.** vieval refuses one shorter than 16 characters; use a
  long random one (32 bytes from `secrets.token_urlsafe`). Failed attempts show as 401s in the access log.
- **A reverse proxy's logs.** The page's first visit puts the token in its query (`/?token=`). vieval never
  logs it, and `deploy/nginx.conf` writes `[redacted]` in nginx's access log, but nginx's error log records
  the request line of a request that fails, and another proxy logs as it is told: keep proxy logs as private
  as the token, and change the token if one leaks (that signs every browser out).
- **This machine's other services.** The page may run against an address on this machine; a token holder can
  therefore make vieval call any local port (it reports a status, never a body). Keep local services behind
  their own authentication.
- **One server per runs folder.** The run-folder lock tells processes apart by host name and pid; two
  containers with the same host name on one runs volume (each its own pid 1) could each take the other's
  lock for its own (docs/operations.md).
- **Other users of the machine** can read what file permissions let them read: keep the token file `chmod 600`,
  the runs folder private to the service's user; `--token` is visible in `ps`.
- **Benchmark folders are trusted input.** A malicious benchmark cannot make `/media` serve a file outside its
  media folder, but a huge or pathological one can exhaust memory or time.
- **The command line trusts its operator**: `--server` may be any address, `--extra-body` any JSON, and the
  operator's proxy variables apply.
- **Model answers are untrusted text.** The page escapes them and its CSP blocks scripts; anything that copies
  them elsewhere should treat them as untrusted too.
- **HSTS** is not sent by vieval; a proxy in front should send it.
- **The NeMo Gym server** in `gym/` runs inside NeMo Gym and is as safe as that environment.
- **A manifest proves files against a bundle, not the bundle's origin.** Whoever can write a bundle, or an
  unpacked folder, can write a manifest that matches it (with a later date, it is the one a folder is checked
  against). The bundle's SHA-256, received through another channel and checked with `sha256sum -c` before
  anything else (docs/operations.md), is what proves where it came from.
- **Bytecode another Python wrote** in an unpacked folder cannot be checked by this one: `verify` reports it, and
  removing the `__pycache__` folders (or verifying with that Python) clears it.
- **`python -m vieval.sim`** is a test double that answers from a benchmark's references: it listens on
  127.0.0.1 and refuses requests addressed to another host name, but any user of the machine can query it.

## Reporting

Report a vulnerability privately to the maintainers: on GitHub, through private vulnerability reporting (the
repository's Security tab, "Report a vulnerability"); on a GitLab copy, in a confidential issue. Do not open a
public issue or post in a shared channel.

Include the version (`python -m vieval --version`), the command or request, and what happened. Never include a
real token, key or partner data: reproduce with synthetic data (`python -m vieval demo` builds some). The
maintainers acknowledge the report and agree on the fix and on when to tell users with the reporter.

A vulnerability in an NVIDIA product, rather than in this tool, goes to NVIDIA PSIRT:
https://www.nvidia.com/en-us/security/.
