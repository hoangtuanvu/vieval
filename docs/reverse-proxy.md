# vieval behind a reverse proxy

A proxy in front of `vieval serve` can terminate TLS with the site's certificate, authenticate users and
name them to vieval (`--user-header`). `deploy/nginx.conf` is a complete nginx configuration; this page
explains each part.

## Three things the proxy must do

1. **Pass the client's `Host`, port included.** vieval refuses a POST whose `Origin` is not its own
   (`Origin` host = `Host`), which stops cross-site requests. nginx sends the upstream's address as `Host`
   by default, and `$host` drops the port, so every POST from the page gets **403 "cross-origin request
   refused"** (a new run, a review, Stop). Use:

   ```nginx
   proxy_set_header Host $http_host;
   ```

2. **Keep the token.** Behind a proxy the `Host` is the public name, and vieval without a token answers
   only requests addressed to a loopback name (403 otherwise). Start vieval with `--token-file` (or
   `VIEVAL_TOKEN`); users open `https://<public name>/?token=<token>` once and keep a cookie.

3. **Make the cookie `Secure`.** vieval sets `Secure` on its `vieval_session` cookie only when it serves TLS
   itself. Behind TLS termination, add it at the proxy:

   ```nginx
   proxy_cookie_flags vieval_session secure;       # nginx 1.19.3 and later
   proxy_cookie_path / "/; Secure";                # older nginx
   ```

## TLS termination, and when `--insecure-http` is right

- **The proxy on the same machine.** Run vieval on `--host 127.0.0.1`. A loopback address needs neither TLS
  nor `--insecure-http`: the hop never leaves the machine. This is `deploy/nginx.conf`.
- **The proxy on another machine, container or pod.** vieval must listen on an interface the proxy reaches,
  and off loopback it refuses plain HTTP unless told `--insecure-http`. Say it only when that network is
  private and nothing but the proxy can reach vieval's port (a compose network without a published port, a
  pod with a network policy, a host firewall). The token and every page then cross that network in clear.
  Otherwise keep TLS on the hop as well: vieval with `--tls-cert/--tls-key`, and nginx with
  `proxy_pass https://...;` and `proxy_ssl_verify on;` against your CA.
- **No proxy.** vieval serves TLS itself (`--tls-cert`, `--tls-key`; TLS 1.2 or later), as in
  `deploy/vieval.service` and `deploy/compose.yaml`.

## Naming users: `--user-header`

The audit log (`<runs>/vieval-audit.jsonl`) and the access log name who started a job or saved a verdict.
Without `--user-header` they record the client's address only, and no header names a user: any client could
send one. With `--user-header X-Remote-User`, vieval takes the user from that header, so:

- the proxy must authenticate (`auth_basic`, `auth_request` to your SSO, a client certificate) and set the
  header itself, always, so a client's own value never passes:

  ```nginx
  proxy_set_header X-Remote-User $remote_user;    # empty when unauthenticated: nginx then drops the header
  ```

- nothing but the proxy may reach vieval (bind 127.0.0.1, or a private network): a client that reaches vieval
  directly can name any user. vieval takes the header only once the request has passed its access check, and
  only a value of 1 to 200 letters, digits, `.`, `_`, `@`, `+` and `-`; anything else is no user.

## The proxy's own logs

vieval never logs the token, but the page's first visit carries it in its query (`/?token=<token>`), and
nginx's default access log records the whole request line. `deploy/nginx.conf` defines a `log_format` that
writes the token's value as `[redacted]` (a `map` on `$request_uri`) and uses it for its access log. nginx's
error log still records the request line of a request that fails (an upstream that is down): keep it as
private as the token. `server_tokens off;` keeps nginx's version out of its answers.

## Other settings

- `client_max_body_size 1m;`: vieval refuses a larger body anyway (413).
- `proxy_read_timeout 120s;`: the page's `/api/models` and `/api/doctor` wait on a model server.
- `proxy_buffering off;`: clips stream with byte ranges (206).
- `/healthz` needs no token and says only ok, stopping or unavailable: a load balancer can probe it through
  the proxy.
- HSTS (`Strict-Transport-Security`) is the proxy's to send; vieval does not.
