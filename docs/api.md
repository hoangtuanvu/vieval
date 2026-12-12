# The web app's HTTP API

`python -m vieval serve` answers a JSON API under `/api/`, the benchmarks' pictures and clips under
`/media/`, its own page and assets, and a health route. The page uses nothing else, and a script can use
the same routes.

## Access

Every route but `/healthz` passes the same check first:

- **Without a token** (`serve` on a loopback address, the default): only requests addressed to a loopback
  name (`Host: 127.0.0.1`, `localhost`, `[::1]`) get in, so a DNS-rebinding page cannot. Others get 403.
- **With a token** (`--token-file`, `VIEVAL_TOKEN`; required off loopback): open the page once as
  `/?token=<token>`. The server answers 303 with a cookie, `vieval_session` (HttpOnly, SameSite=Strict,
  Secure under TLS, derived from the token, never the token itself), and sends the browser to the same
  address without the token. Every other request carries that cookie, or `Authorization: Bearer <token>`
  (scripts). No other URL takes a token. Without either: 401.
- **POST** takes JSON only (`Content-Type: application/json`, else 415), at most 1 MB (else 413), and an
  `Origin`, when sent, must be this server's own (`Origin` host = `Host`), else 403. Behind a proxy, pass the
  client's `Host` through (docs/reverse-proxy.md).
- Other methods: 405. More than 32 requests at once: 503 with `Retry-After: 1`; under TLS the extra connection
  is closed instead, before its handshake, with no answer. A client has 30 s to send a whole request. An
  unexpected error: 500 with one line, never a trace (the server's log has it).

Every error is `{"error": "<one line>"}`. Every answer carries `X-Content-Type-Options: nosniff`,
`X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cross-Origin-Resource-Policy: same-origin` and a
`Content-Security-Policy` that allows the page's own script, styles, images and media only.

`{run}` is a run folder's name under `--runs`; `{key}` a benchmark's key (from `/api/benchmarks`); `{job}`
a job's id.

## Routes

| Method | Path | Access | Statuses | What |
|---|---|---|---|---|
| `GET` | `/healthz` | none | 200, 503 | `{"status": "ok"}`; 503 `stopping` while serve shuts down, `unavailable` when the runs folder cannot be written. Nothing else, on any `Host`; `HEAD` too. |
| `GET` | `/` | token or loopback | 200, 303, 401, 403 | The page. `/?token=<token>` exchanges the token for the session cookie (303). `/index.html` is the same. |
| `GET` | `/app.js` | token or loopback | 200, 401, 403 | The page's script; `/app.css` and `/favicon.svg` likewise. |
| `GET` | `/media/{key}/{path}` | token or loopback | 200, 206, 403, 404, 416 | A picture or clip that one of the benchmark's items names, inside its media folder (the card's `media_root`); anything else is 404. Byte ranges (206, 416). |
| `GET` | `/api/info` | token or loopback | 200 | The version, the runs and benchmark folders, whether a token is set, jobs going, the endpoints. |
| `GET` | `/api/endpoints` | token or loopback | 200 | The registered endpoints: name, URL, whether a key is set (never the key). |
| `GET` | `/api/leaderboard` | token or loopback | 200 | Every run on every benchmark: fair and official scores, intervals, counts, status. An incomplete one says why: its failed items by kind (`error_kinds`, e.g. `{"media": 12}`: a clip or image not on this machine; the others are `request`, `transport`, `response`, `refused` and `local`, a request this machine could not build or send), and the run's `source` (`nemo-gym` for a run imported from Gym, whose missing items have no rollout). |
| `POST` | `/api/runs` | token or loopback | 202, 400, 409, 429, 503 | Start a run: `{"endpoint": NAME}` or `{"server": local URL}` (a base URL: no credentials, query or fragment), `model`, `benchmarks` (keys), `name`, `limit`, `seed`, `workers`, `timeout`, `so_style`, `thinking`, `lang`. 409: the folder holds another model's run, other settings, or is in use; 429: `--max-jobs` jobs are going; 503: the server is stopping. Returns `{"job": ...}`. |
| `GET` | `/api/runs/{run}` | token or loopback | 200, 404, 409 | A run: its settings (`source` among them), status, per-benchmark metrics (`error_kinds` among them) and slices, the review tally, its job. 409: written by a newer vieval. |
| `GET` | `/api/runs/{run}/items` | token or loopback | 200, 400, 404 | Its answers, filtered: `?bench=`, `?status=` (all, wrong, right, differ, diacritics, language, unparsed, invalid, unscored, noanswer), `?q=` (accents optional), `?page=`, `?size=` (at most 200). |
| `GET` | `/api/runs/{run}/item` | token or loopback | 200, 400, 404 | One answer in full: `?bench=&id=`; the prompt, the ladder, the review. |
| `GET` | `/api/runs/{run}/review` | token or loopback | 200, 404 | The native reader's queue, the most informative first, with verdicts so far and the tally. |
| `POST` | `/api/runs/{run}/review` | token or loopback | 200, 400, 404, 409 | Save a verdict: `benchmark`, `id`, `verdict` (`dung`, `sai`, `kho_hieu`, or null) and `note`; null and no note clear it. 409: review.json is from a newer vieval or unreadable. Audited. |
| `POST` | `/api/runs/{run}/score` | token or loopback | 202, 404, 409, 429, 503 | Score the run again in the background. 409: no answers yet, or the folder is in use. |
| `GET` | `/api/compare` | token or loopback | 200, 400, 404, 409 | `?a=&b=`: the paired table and the items that flipped. Each row's `verdict` is `better`, `worse` or `same` (the page shows `same` as "no evidence of a change"). 409: a run has no scores yet. |
| `GET` | `/api/card` | token or loopback | 200, 404, 409 | The progress card: `?a=&b=`, else the latest two scored runs. 404: no scored run. |
| `GET` | `/api/benchmarks` | token or loopback | 200 | Every benchmark folder: card, splits, power. |
| `GET` | `/api/benchmarks/{key}/census` | token or loopback | 200, 400, 404 | The spelling census of a split (`?split=`). |
| `GET` | `/api/power` | token or loopback | 200, 400 | Detectable changes per benchmark, and for `?n=` sizes (repeat, up to 12). |
| `GET` | `/api/jobs` | token or loopback | 200 | The jobs this server knows: the last 20 ended and every one going, newest first, interrupted ones included. |
| `GET` | `/api/jobs/{job}` | token or loopback | 200, 404 | One job: status, message, counts, its last log lines. |
| `POST` | `/api/jobs/{job}/stop` | token or loopback | 200, 404, 409 | Stop a run at once (requests in flight are abandoned; it resumes with the same name). 409: it has ended, or it is a scoring. Audited. |
| `POST` | `/api/models` | token or loopback | 200, 400, 502 | `/models` of an endpoint: `{"endpoint": NAME}` or `{"server": local URL}`. 502: it did not answer (its status only, never its body). |
| `POST` | `/api/doctor` | token or loopback | 200, 400 | `doctor`'s checks against an endpoint, as the page shows them: each `name`, `ok`, `doubt` (answered, not as the check expects) and `detail`. |

## Jobs

A job is a run or a scoring started from the page. Its view: `id`, `kind` (`run`, `score`), `run`,
`status` (`queued`, `running`, `scoring`, then `done`, `failed`, `stopped` or `interrupted`), `message`,
`created`, `finished`, `total`, `answered`, `errors`, `log`, `resumed_from`. Each is also written to
`<run>/job.json` (its state and the form that asked for it, never a key), so a restart lists what it
interrupted and `serve --resume-jobs` starts it again.

## The audit log

`<runs>/vieval-audit.jsonl`, one JSON object per line: `ts`, `event` (`job.start`, `job.stop`,
`job.end`, `review.save`), `client` (the request's address), `user` (the name `--user-header` gave, else
null), and the event's fields: `job`, `kind` and `run` for a job, with `args` (and, for a resumed job,
`resumed_from`) on `job.start`, and `status` and `message` (why it ended) on `job.end`; `run`, `benchmark`,
`id`, `verdict` and `note` (true or false, never the note's text) on `review.save`.
