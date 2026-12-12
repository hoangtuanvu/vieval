# vieval's web app in a container: a slim Python, vieval's own wheel installed offline, a user without
# privileges, and a health check on the health route. Nothing else is installed: vieval runs on the
# standard library.
#
#   uv build --out-dir dist                                   # or take wheels/ from a bundle (pack --wheel)
#   docker build -f deploy/Dockerfile -t vieval:<version> .   # <version>: vieval --version
#
# Air gap: point PYTHON_IMAGE at your registry's mirror (--build-arg PYTHON_IMAGE=registry.local/python:3.12-slim),
# or build on the connected side, `docker save vieval:<version> | gzip > vieval-image.tar.gz`, carry it across
# with the bundle, check its SHA-256, and `docker load < vieval-image.tar.gz` (docs/operations.md).
# Pin the base by digest for a reproducible image: --build-arg PYTHON_IMAGE=python:3.12-slim@sha256:<digest>.
#
# Run it with a fixed hostname (docker run --hostname vieval ..., compose's hostname:): a run folder's lock
# names its host, so a container recreated under a new name could not take over a lock its killed
# predecessor left. One vieval server per runs folder.
ARG PYTHON_IMAGE=python:3.12-slim
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# The wheel from the build context: --no-index never reaches a package index, --no-deps because there are none.
COPY dist/vieval-*-py3-none-any.whl /tmp/wheels/
RUN pip install --no-index --no-deps /tmp/wheels/vieval-*-py3-none-any.whl \
 && rm -rf /tmp/wheels \
 && groupadd --system --gid 10001 vieval \
 && useradd --system --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin vieval \
 && mkdir -p /data/runs /data/bench \
 && chown 10001:10001 /data/runs

# Runs are written here (mount a volume); benchmarks are read from /data/bench (mount it read-only).
VOLUME ["/data/runs"]
WORKDIR /data
USER 10001:10001
EXPOSE 8765

# serve stops its jobs on SIGTERM (each marked interrupted, nothing half-written) and exits 0 within
# about 20 s: give the container more than that to stop (docker stop -t 30, compose stop_grace_period).
STOPSIGNAL SIGTERM

# `vieval health` probes https, then http, on 127.0.0.1: the route needs no token and says only ok,
# stopping or unavailable (the runs folder cannot be written).
HEALTHCHECK --interval=30s --timeout=6s --start-period=10s --retries=3 \
    CMD ["vieval", "health", "--port", "8765"]

ENTRYPOINT ["vieval", "serve"]
# TLS with the token and the certificate from secrets (compose.yaml mounts them). Behind a reverse proxy
# that terminates TLS, replace --tls-cert/--tls-key with --insecure-http (docs/reverse-proxy.md).
CMD ["--runs", "/data/runs", "--bench", "/data/bench", "--host", "0.0.0.0", "--port", "8765", \
     "--token-file", "/run/secrets/vieval_token", "--tls-cert", "/run/secrets/vieval_tls_cert", \
     "--tls-key", "/run/secrets/vieval_tls_key", "--log-format", "json"]
