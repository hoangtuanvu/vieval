# Operations

How to install, upgrade, back up, restart, roll back and troubleshoot vieval, on a connected machine or
an air-gapped one. Flags and variables: docs/configuration.md. The HTTP API: docs/api.md. Security:
SECURITY.md.

vieval is standard-library Python 3.10+: the evaluation machine needs Python and nothing else. Only
`prepare` (on a connected machine) needs the `prepare` extra (`datasets`, `pillow`, `huggingface_hub`).

## Install

**From the source, without installing.** `python3 -m vieval <command>` from the repository (or an
unpacked bundle) works as it is: `python3 -m vieval demo`.

**As a package.** Build the wheel once (`uv build --out-dir dist`), then in a virtual environment. File
names below carry the version as `<version>` (`python3 -m vieval --version` prints it):

```bash
python3 -m venv /opt/vieval/venv
/opt/vieval/venv/bin/pip install --no-index --no-deps dist/vieval-<version>-py3-none-any.whl
/opt/vieval/venv/bin/vieval --version
```

On the connected side, `pip install "./vieval-<version>-py3-none-any.whl[prepare]"` installs the wheel with
what `prepare` needs (`datasets`, `pillow`, `huggingface_hub`); vieval is on no package registry, so a bare
`vieval[prepare]` finds nothing, or another package. From the repository, `pip install ".[prepare]"`.

**Try a run without a model.** After an install, offline, the simulated model `vieval.sim` stands in for a
model server: it answers the items of the benchmarks it is given from their references, with the mistakes
real models make in Vietnamese, on 127.0.0.1. `vieval demo` writes three small benchmarks to try it on:

```bash
python3 -m vieval demo --out /tmp/vieval-try                       # three small benchmarks under bench/
python3 -m vieval.sim --bench /tmp/vieval-try/bench --port 8100 &   # prints its address; Ctrl-C or kill %1 stops it
python3 -m vieval doctor --server http://127.0.0.1:8100/v1
python3 -m vieval run --server http://127.0.0.1:8100/v1 --bench /tmp/vieval-try/bench/demo-exam \
    --out /tmp/vieval-try/runs/sim
```

`python3 -m vieval.sim --help` lists its flags (`--bench`, a benchmark folder or a folder of them; `--port`,
0 for a free one; `--seed`).

**As a service (systemd).** `deploy/vieval.service` is a hardened unit; its header lists the install steps:
a `vieval` system user, the venv in `/opt/vieval/venv`, `/srv/vieval/runs` (the only folder it writes) and
`/srv/vieval/bench`, the token in `/etc/vieval/vieval.env` (root, mode 0600; `deploy/vieval.env.example`),
the certificate in `/etc/vieval/tls/`. Then `systemctl enable --now vieval`; `journalctl -u vieval -o cat`
shows its JSON log.

**In a container.** `deploy/Dockerfile` installs the wheel from the build context with
`pip install --no-index`, runs as uid 10001 and checks its health with `vieval health`;
`deploy/compose.yaml` runs it read-only, without capabilities, with the token and certificate as secrets.
Its header lists the steps (the runs folder and the secrets must belong to uid 10001).

**Behind a reverse proxy.** docs/reverse-proxy.md (nginx: pass `Host $http_host`).

## Offline install

On the connected machine, build the wheel, prepare the benchmarks and pack everything into one file:

```bash
uv build --out-dir dist
python3 -m vieval prepare mtvqa-vi --out bench          # each public set under its own licence
python3 -m vieval pack --bench bench/mtvqa-vi --bench bench/camera-kpi \
    --wheel dist/vieval-<version>-py3-none-any.whl --out vieval-<version>-bundle.tar.gz
# SHA-256, to check out of band (sha256sum -c):
# 223e...  vieval-<version>-py3-none-any.whl
# dfa9...  vieval-<version>-bundle.tar.gz
```

Send the two SHA-256 lines through another channel than the bundle (a ticket, a signed message, read out
on a call): the manifest inside the bundle proves each file against the bundle, and only the out-of-band
hash proves the bundle itself. A container image travels the same way:
`docker save vieval:<version> | gzip > vieval-image-<version>.tar.gz`, hashed with `sha256sum` and sent alongside.

On the air-gapped machine:

```bash
sha256sum -c --ignore-missing bundle.sha256    # the lines received out of band: the bundle OK, no FAILED
mkdir -p /opt/vieval/bundle && tar -xzf vieval-<version>-bundle.tar.gz -C /opt/vieval/bundle
cd /opt/vieval/bundle && python3 -m vieval verify .          # every file against the bundle's manifest
python3 -m venv /opt/vieval/venv
/opt/vieval/venv/bin/pip install --no-index --no-deps wheels/vieval-<version>-py3-none-any.whl
/opt/vieval/venv/bin/vieval --version
mv bench/* /srv/vieval/bench/                  # the benchmark folders the bundle carried
```

`--ignore-missing` skips the wheel's line: the wheel crossed inside the bundle, and `verify` checks it against
the manifest the bundle's line has just proved. A wheel carried on its own is checked with that line.

Later bundles can carry data only (`pack --no-code`); `vieval unpack data-bundle.tar.gz --to /srv/vieval`
checks every file, the sizes and the free space before it writes anything. Each bundle's manifest has a name
of its own (`MANIFEST-<created>-<id>.json`), so `vieval verify /srv/vieval` afterwards checks every bundle
unpacked there, and reports a file none of them lists inside a folder one carried. An image: `sha256sum -c`, then
`gunzip -c vieval-image-<version>.tar.gz | docker load` and `docker compose -f deploy/compose.yaml up -d --no-build`.

## Upgrade

1. Read CHANGELOG.md, its "Changed" section first: it lists what a script or a report sees differently.
2. Back up the runs folder (below).
3. Install the new wheel over the old one (`pip install --no-index --no-deps --force-reinstall
   vieval-<new>-py3-none-any.whl`), or into a new venv you switch to (so a rollback is a switch back).
4. Restart: `systemctl restart vieval`, or `docker compose up -d` with the new image. The unit and the
   compose example pass `--resume-jobs`, so jobs the restart interrupted start again where they stopped.

The file formats follow an N-1 policy (README, "Files and formats"): a new vieval reads the run folders and
benchmark folders of the release before it. Upgrade the air-gapped side first: a benchmark folder prepared by
a newer vieval may carry a newer format, which an older one refuses ("written by a newer vieval (format N);
upgrade") rather than misreads.

## Backup

What to keep:
- **The runs folder** (`--runs`): every run folder and `vieval-audit.jsonl`. `predictions.jsonl` (the model's
  answers) and `review.json` (a native reader's verdicts) cannot be made again without the model or the
  reader; scores and metrics can (`vieval score`).
- **Your own benchmark folders.** Public ones can be prepared again: every public benchmark is pinned to a
  commit of its Hugging Face repository (`vieval list`), which `prepare` downloads and the card records
  (`prepared_from.revision`), so a split prepared again by the same vieval is byte-identical (the card holds
  its SHA-256). What is pinned is the dataset's files; the conversion is vieval's own code. A folder
  prepared by a development build before 0.1.0 records no revision: keep it, or prepare it again.

How: every JSON file is written whole (atomically), so a copy taken while `serve` runs holds whole files;
`predictions.jsonl` is appended a line at a time, and a copy that ends in a line cut short is read without it
(its item is asked again). Leave the lock files out:

```bash
tar -czf "runs-$(date +%F).tar.gz" --exclude=.vieval.lock -C /srv/vieval runs
```

For one consistent instant across folders, stop the service first or take a file-system snapshot. To
restore, extract into the runs folder and start the service.

`vieval-audit.jsonl` grows by a line per job event or verdict. vieval opens it for each line, so logrotate
can move it aside without `copytruncate`; keep the old ones as long as you keep the runs they describe.

## Restart and resume

- **A restart** (`systemctl restart vieval`, `docker compose restart`, `docker stop`): `serve` gets SIGTERM,
  stops taking jobs (503), stops its runs at once (run.json says `interrupted`), waits up to 20 s for a
  scoring, marks each job `interrupted` in its `job.json` and exits 0. The unit's `TimeoutStopSec=45` and
  compose's `stop_grace_period: 30s` leave room for that.
- **At start**, `serve` lists the jobs a previous server left interrupted (in its log, and on the New run
  page). With `--resume-jobs` it starts each again with the form that asked for it, through every check a
  page request passes (the benchmarks are there, the endpoint is registered, the settings are unchanged);
  the new job records `resumed_from`. A job that cannot resume says why in the log and on the page.
- **Without `--resume-jobs`**, start the run again from the page with the same name, or run the same
  `vieval run` command: answered items are not asked again.
- **A crash** (SIGKILL, an OOM kill, a power cut) leaves `job.json` saying `running` and a lock whose process
  is gone. The next start reports the job interrupted, and the lock is taken over with a warning, when the
  new server runs on the same host name: on the same machine, or in a container restarted or recreated with
  the same `hostname` (compose.yaml sets `hostname: vieval`; `docker run --hostname vieval`). A container
  starts its server as the same pid every time, and a lock naming this host and this pid that this process
  did not take was left by the one before.
- **One server per runs folder.** A run folder's lock tells its holders apart by host name and pid. Two
  servers on one runs folder need different host names (and then neither takes over the other's lock);
  two with the same name, each pid 1 in its own container, would each take the other's lock for its own.
  In Kubernetes, give the pod a stable host name (a StatefulSet), or clear a lock a deleted pod left.
- **Clearing a lock by hand**, once you know its holder is gone: delete `<run>/.vieval.lock` (the lock
  names the host, pid, start time and command), or let `vieval run ... --break-lock` or
  `vieval score --break-lock <run>` do it.
- **`vieval run`** on the command line: Ctrl-C exits 130 (SIGTERM 143), run.json says `interrupted`; the same
  command resumes it. Exit 3 means some items have no answer: the same command asks them again.

## Rollback

- Keep the previous wheel (or the previous venv, or image tag) until the new one has run for a while; a
  rollback is reinstalling it (`pip install --no-index --no-deps --force-reinstall vieval-<old>...whl`) and
  restarting.
- A vieval reads every older format, and refuses a newer one instead of misreading it. Run folders written
  by 0.1.0 say `"format": 1`. The development build of 2026-12-09 (also labelled 0.1.0) predates the format
  check: do not point it at folders a later vieval wrote (it would misread failed items as wrong ones); roll
  back to the backup taken before the upgrade instead.
- `job.json` and `vieval-audit.jsonl` are new in 0.1.0; a development build before it ignores them.

## Troubleshooting

| What you see | Why | What to do |
|---|---|---|
| Every POST from the page fails with 403 "cross-origin request refused" | A proxy in front rewrites `Host`: the page's `Origin` no longer matches it | nginx: `proxy_set_header Host $http_host;` (docs/reverse-proxy.md) |
| 403 "this server answers only on a loopback address" | No token, and a request addressed to another name (a proxy, a hostname) | Give the server a token (`--token-file`) |
| 401 on every page | The browser has no session cookie, or the token changed (that signs everyone out) | Open `/?token=<token>` once; a script sends `Authorization: Bearer` |
| `serve` exits 2: "--host ... makes the app reachable from other machines: give it a token" or "... in clear" | Off loopback, `serve` needs a token, and TLS or `--insecure-http` | `--token-file`, then `--tls-cert/--tls-key`, or a proxy and `--insecure-http` |
| "refused: <folder> is in use by pid N on HOST" | Another process works in the run folder | Wait for it; if it is gone (another host, a copied lock), `--break-lock` |
| `run` exits 3 "incomplete" | Calls failed beyond `--max-errors`, or the endpoint stopped answering | Run the same command again; look at the endpoint's own log |
| `run` exits 2 "structured outputs were not applied" | The server ignores the constraint style | `vieval doctor`, then the right `--so-style` |
| `run` exits 2 "media over the base64 cap" | A clip or image above `--max-base64-mb` in base64 mode | `--video-mode file` or `http`, or raise the cap |
| `run` warns "N items name media not found on this machine"; their records say "media not found on this machine" | The images or clips are not under the benchmark's folder (or its `media_root`) on the machine that runs vieval | `vieval check <bench>` lists them; put them there or fix `media_root`, then run the same command again to ask those items |
| "written by a newer vieval (format N); upgrade" | A file from a newer release | Upgrade this side |
| "warning: ... is readable by other users" | The token file is not `chmod 600` | `chmod 600` it (owned by the service's user, or root for EnvironmentFile) |
| A container stays "unhealthy"; `/healthz` says `unavailable` | The runs volume cannot be written by uid 10001 | `chown -R 10001:10001` the runs folder |
| `vieval health --url https://<host>/healthz` says "certificate verify failed (self-signed certificate)" | A probe of another host checks the certificate, and nothing on this machine vouches for it | `--cafile` the certificate `serve --tls-cert` uses, or its CA (or set `SSL_CERT_FILE`) |
| After a crash a run stays "running", "in use by pid N on <old host>" | The lock names a host that is gone: a container recreated under a new host name | If no vieval works in it, delete `<run>/.vieval.lock`; give the container a fixed `hostname` |
| 429 on New run | `--max-jobs` jobs are going | Wait, or raise `--max-jobs` |
| 503 with `Retry-After: 1` | More than 32 requests at once | Retry; look for a client polling too fast |
| Under load, a client's TLS handshake fails (an unexpected EOF, a reset) | More than 32 connections at once under TLS: the extra ones are closed before the handshake, with no 503 | Retry; look for a client polling too fast |
| Pages of big runs are slow after browsing many runs | The cache evicts what it computed (`--cache-mb`) | Raise `--cache-mb` if the machine has the memory |
| An interrupted job does not resume | Its log line says why: a benchmark moved, an endpoint no longer registered, other settings | Fix that, or start it from the page |

The logs: `journalctl -u vieval -o cat` (systemd), `docker logs <container>`; with `--log-format json`, one
object per line (`jq 'select(.level == "error")'`). The audit log is `<runs>/vieval-audit.jsonl`.
