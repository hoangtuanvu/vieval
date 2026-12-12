"""python -m vieval <command>: every step from preparing benchmarks to the progress card."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import signal
import sys
import threading
from pathlib import Path

from . import __version__, logs


def _endpoint(a):
    from .run import Endpoint, api_key_from_env, resolve_so_style

    thinking = {"on": True, "off": False, None: None}[a.thinking]
    return Endpoint(
        url=a.server,
        model=a.model,
        api_key=api_key_from_env(),
        timeout=a.timeout,
        retries=a.retries,
        so_style=resolve_so_style(a.so_style),
        thinking=thinking,
        image_mode=a.image_mode,
        video_mode=a.video_mode,
        media_base_url=a.media_base_url,
        system=a.system,
        extra=a.extra_body or {},
        max_base64=int(a.max_base64_mb * MB),
    )


MB = 1 << 20


def _base_url_for(a, kinds) -> None:
    """UsageError when a kind of media the command sends (``kinds``: "image", "video") goes over http without
    --media-base-url: each request carrying one would fail as it is built, every such item a failed call."""
    for kind in kinds:
        if getattr(a, f"{kind}_mode") == "http" and not a.media_base_url:
            raise UsageError(
                f"--{kind}-mode http needs --media-base-url URL, the static file server the media are under"
            )


def _media_sent(benches, split, limit, seed) -> set[str]:
    """The kinds of media ("image", "video") the items a run asks carry: the items run_benchmarks plans."""
    return {
        kind
        for b in benches
        for it in b.items(split or b.default_split(), limit=limit, seed=seed)
        for kind in ("image", "video")
        if it.get(kind)
    }


def _positive(value: str) -> float:
    """An argparse type: a number above zero."""
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from None
    if not (x > 0 and math.isfinite(x)):
        raise argparse.ArgumentTypeError(f"{value!r} must be a finite number above zero")
    return x


def _count(value: str) -> int:
    """An argparse type: a whole number, 1 or more."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"{value!r} must be 1 or more")
    return n


def _port(value: str) -> int:
    """An argparse type: a TCP port, 0 to 65535 (serve --port 0 picks a free one). bind() raises OverflowError,
    not OSError, for one outside that range, and a probe of one would say the name does not resolve."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from None
    if not 0 <= n <= 65535:
        raise argparse.ArgumentTypeError(f"{value!r} is not a port: 0 to 65535")
    return n


def _json_number(text: str) -> float:
    """A JSON number as json.loads reads it, refused when it is no finite float: NaN and Infinity, which Python's
    parser takes though JSON has neither, and a number too large for a float, read as infinity."""
    x = float(text)
    if not math.isfinite(x):
        raise ValueError(f"{text}: not a JSON number a request can carry")
    return x


def _json_object(value: str) -> dict:
    """An argparse type: a JSON object (--extra-body). Anything else would fail every request as it is built,
    each item a failed call, where a bad argument is refused before anything is sent. A NaN or an infinity in it
    would go out in every request body as NaN or Infinity, which is no JSON."""
    try:
        obj = json.loads(value, parse_float=_json_number, parse_constant=_json_number)
    except (ValueError, RecursionError):
        obj = None
    if not isinstance(obj, dict):
        raise argparse.ArgumentTypeError(f"{value[:80]!r} is not a JSON object: give one, e.g. '{{\"top_k\": 20}}'")
    return obj


class UsageError(Exception):
    """A bad argument found before anything was done: one line on stderr, exit 2 (README: "Exit codes")."""


def _bench_arg(path):
    """The benchmark folder an argument names, or UsageError: one that does not exist, or holds no split."""
    from .data import load_benchmark

    p = Path(path)
    if not p.is_dir():
        raise UsageError(f"{p}: no such benchmark folder" + (" (a file)" if p.exists() else ""))
    bench = load_benchmark(p)
    try:
        bench.default_split()
    except FileNotFoundError:
        raise UsageError(f"{p}: not a benchmark folder (no <split>.jsonl in it)") from None
    return bench


def _each_once(benches) -> list:
    """The benchmarks a run names, each once. A run keeps its answers by benchmark name: one given twice was
    asked twice and scored twice, and two folders of one name would mix their answers (UsageError)."""
    out: list = []
    roots: dict[str, Path] = {}
    for b in benches:
        root = roots.setdefault(b.name, b.root.resolve())
        if root != b.root.resolve():
            raise UsageError(
                f"--bench {root} and {b.root}: two benchmarks named {b.name!r}; a run keeps answers by name"
            )
        if all(b.name != o.name for o in out):
            out.append(b)
    return out


def _check_lang(lang: str, benches) -> None:
    """UsageError unless every benchmark has prompts in ``lang``: vieval's own (vi, en) or its card's
    "prompts". For any other language Benchmark.template falls back to English, so `--lang VI` or `--lang vn`
    would ask a Vietnamese benchmark in English while run.json records the language as given."""
    from .data import PROMPTS

    if lang in PROMPTS:
        return
    lacking = [b.name for b in benches if not (isinstance(b.card.get("prompts"), dict) and lang in b.card["prompts"])]
    if lacking:
        raise UsageError(
            f"--lang {lang}: {', '.join(lacking)} has no prompts in {lang!r} (vieval's are in "
            f'{" and ".join(PROMPTS)}; a card\'s "prompts" can add one): every item would be asked in English'
        )


def _run_arg(path):
    """The scored run folder an argument names (report.load_run), or UsageError saying what is missing."""
    from .report import load_run

    p = Path(path)
    if not p.is_dir():
        raise UsageError(f"{p}: no such run folder" + (" (a file)" if p.exists() else ""))
    if not (p / "run.json").is_file():
        raise UsageError(f"{p}: not a run folder (no run.json)")
    if not (p / "metrics.json").is_file() or not (p / "scores.jsonl").is_file():
        raise UsageError(f"{p} is not scored yet: run vieval score {p}")
    return load_run(p)


def _http_url(value: str) -> str:
    """An argparse type: an http:// or https:// base address, with a host and without credentials, a
    query or a fragment (urllib would also open file: and ftp:, and cannot send a user:password@)."""
    from urllib.parse import urlsplit

    url = value.strip()
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises on a port that is not a number
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a valid address") from None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise argparse.ArgumentTypeError(f"{value!r} is not an http:// or https:// address")
    if parts.username or parts.password or parts.query or parts.fragment or "?" in url or "#" in url:
        raise argparse.ArgumentTypeError(
            f"{parts.scheme}://{parts.hostname}...: give the base address alone, without user:password@, a query "
            f"or a fragment (a key goes in VIEVAL_API_KEY)"
        )
    return url


def _server_args(p):
    p.add_argument(
        "--server", required=True, type=_http_url, help="OpenAI-compatible base URL, e.g. http://localhost:8000/v1"
    )
    p.add_argument("--model", default=None, help="model id (default: the server's first model)")
    p.add_argument(
        "--timeout",
        type=_positive,  # 0, a negative, nan or inf would fail every call: refused before anything is sent
        default=180,
        help="seconds to wait for one answer (default 180); a call that times out is retried once",
    )
    p.add_argument(
        "--retries",
        type=int,
        default=3,
        help="retries of a call to a busy or unreachable server, after a jittered wait or the server's "
        "Retry-After (default 3)",
    )
    p.add_argument(
        "--so-style",
        choices=["structured", "guided", "trtedge", "none"],
        default=None,
        help="structured outputs on closed items: structured (vLLM; the default), guided (vLLM before 0.12, "
        "which removed guided_*), trtedge (TensorRT Edge-LLM), none",
    )
    p.add_argument(
        "--thinking",
        choices=["on", "off"],
        default=None,
        help="send chat_template_kwargs.enable_thinking (default: send nothing)",
    )
    p.add_argument("--image-mode", choices=["base64", "file", "http"], default="base64")
    p.add_argument("--video-mode", choices=["base64", "file", "http"], default="file")
    p.add_argument("--media-base-url", default=None)
    p.add_argument("--system", default=None, help="a system prompt for every request")
    p.add_argument("--extra-body", type=_json_object, default=None, help="a JSON object merged into every request body")
    p.add_argument(
        "--max-base64-mb",
        type=_positive,
        default=32,
        metavar="MB",
        help="the largest image or clip sent in base64 mode (default 32): each sits in memory several times "
        "over, per worker; a larger one is refused before the run starts: send it as a file or over http",
    )


def cmd_demo(a):
    from .demo import main

    return main(a.out)


def cmd_doctor(a):
    """Each check: ok, NO (failed) or ?? (worth a look: answered, not as expected; or, with --video, a server
    that reads the clip and no image, which a set of clips does not need). Exit 1 when a check failed, the
    structured-output style a run would use (--so-style) among them; another style's result is information."""
    from .run import doctor, resolve_so_style

    if a.video:  # its own red square goes in base64 whatever --image-mode says, and a clip only with --video
        _base_url_for(a, ["video"])
    style, failed, styles = resolve_so_style(a.so_style), False, {}
    for name, passed, detail in doctor(_endpoint(a), video=a.video):
        print(f"{'ok ' if passed else '?? ' if passed is None else 'NO '} {name:28} {detail}")
        if name.startswith("structured outputs ("):
            styles[name[len("structured outputs (") : -1]] = passed
        elif passed is False:
            failed = True
    if styles.get(style) is False:
        failed = True
        applied = [s for s, passed in styles.items() if passed]
        print(
            f"--so-style {style} is not applied by this server: a run with it stops at once (exit 2). "
            f"Use {' or '.join(f'--so-style {s}' for s in applied) or 'another --so-style'}, or none.",
            file=sys.stderr,
        )
    return PROBLEM if failed else OK


# Exit codes, the same for every command (README: "Exit codes").
OK, PROBLEM, REFUSED, INCOMPLETE, INTERRUPTED, TERMINATED = 0, 1, 2, 3, 130, 143


class Terminated(KeyboardInterrupt):
    """SIGTERM, raised like Ctrl-C so a run records where it stopped and releases its lock."""


def cmd_run(a):
    from .fsio import Locked, run_lock
    from .run import RunStopped, errors_allowed, run_benchmarks

    try:
        errors_allowed(a.max_errors, 0)
    except ValueError as e:
        print(f"vieval run: {e}", file=sys.stderr)
        return REFUSED
    benches = _each_once([_bench_arg(b) for b in a.bench])
    _check_lang(a.lang, benches)
    if "http" in (a.image_mode, a.video_mode) and not a.media_base_url:  # needed for the media the items carry
        _base_url_for(a, _media_sent(benches, a.split, a.limit, a.seed))
    try:
        # One lock across answering and scoring: no other process works in the folder in between. A run
        # refused before it wrote anything leaves no folder behind (fsio.run_lock).
        with run_lock(a.out, "vieval run", break_lock=a.break_lock, create=True):
            result = run_benchmarks(
                benches,
                _endpoint(a),
                a.out,
                lang=a.lang,
                split=a.split,
                limit=a.limit,
                seed=a.seed,
                workers=a.workers,
                max_errors=a.max_errors,
                max_consecutive_failures=a.max_consecutive_failures,
                allow_changed_settings=a.allow_changed_settings,
            )
            if not a.no_score:
                from .score import score_run

                _print_scores(score_run(result))
    except KeyboardInterrupt as e:
        print(f"interrupted: {a.out} keeps every answer so far; run the same command again to resume", file=sys.stderr)
        return TERMINATED if isinstance(e, Terminated) else INTERRUPTED
    except Locked as e:
        print(f"refused: {e}", file=sys.stderr)
        return REFUSED
    except RunStopped as e:
        print(f"stopped: {e}", file=sys.stderr)
        return REFUSED
    if result.status == "complete":
        return OK
    budget = f"--max-errors {a.max_errors} allows {result.allowed}"
    if result.ok:
        print(
            f"incomplete, within the error budget ({budget}): {result.reason}. Run the same command again "
            f"to ask the failed items.",
            file=sys.stderr,
        )
        return OK
    why = result.reason if result.broke_off else f"{result.reason} ({budget})"
    print(f"incomplete: {why}. Run the same command again to ask the rest.", file=sys.stderr)
    return INCOMPLETE


def _print_scores(m: dict) -> None:
    from .report import UNSCORED, is_unscored, measures

    for b in m["benchmarks"]:
        p = b["primary"]
        gaps = f"{b['errors']} errors" + (f", {b['missing']} not asked" if b.get("missing") else "")
        if is_unscored(b):
            print(f"{b['title']:40} {UNSCORED}: {measures(b)}, {gaps}")
            continue
        part = f", {b['scored_items']} scored" if b.get("unscored_items") else ""
        score = (
            "no score: no item was answered"
            if p["fair"] is None
            else f"fair {100 * p['fair']:.1f}  official {100 * p['official']:.1f}"
        )
        flag = "  INCOMPLETE" if b.get("status") == "incomplete" else ""
        print(f"{b['title']:40} {score}  ({b['answered']}/{b['items']} answered{part}, {gaps}){flag}")


def cmd_score(a):
    from .fsio import Locked
    from .score import ProvenanceError, score_run

    try:
        m = score_run(a.run, break_lock=a.break_lock, strict=a.strict)
    except FileNotFoundError as e:
        run_json = Path(a.run) / "run.json"
        if e.filename and run_json.is_file():  # a run folder: a file of a benchmark folder its run.json records is gone
            print(
                f"vieval score: {e.filename}: no such file; {run_json} records the benchmark folder it was in: "
                f"put that benchmark back there",
                file=sys.stderr,
            )
        else:
            print(f"vieval score: {a.run} is not a run folder ({e})", file=sys.stderr)
        return REFUSED
    except Locked as e:
        print(f"refused: {e}", file=sys.stderr)
        return REFUSED
    except ProvenanceError as e:
        print(f"refused (--strict): {e}. Nothing was written.", file=sys.stderr)
        return PROBLEM
    print(
        json.dumps(
            [
                {
                    "benchmark": b["benchmark"],
                    **{k: b["primary"][k] for k in ("official", "fair")},
                    "references": b["references"],
                    "scored_items": b["scored_items"],
                    "status": b["status"],
                    **{k: b[k] for k in ("items", "answered", "errors", "missing", "left_out")},
                }
                for b in m["benchmarks"]
            ],
            indent=2,
        )
    )
    if m["status"] == "incomplete":
        print(
            f"incomplete: {m['errors'] + m['missing']} of {m['items']} items have no answer; the scores cover "
            f"the answered items only",
            file=sys.stderr,
        )
    return OK


def cmd_report(a):
    from .report import meta_fields, no_such_field, render

    runs = [_run_arg(r) for r in a.runs]
    if a.by and a.by not in meta_fields(runs):  # the report says so too, in its "By" section
        line = no_such_field(runs, a.by)
        print(f"vieval report: --by {a.by}: {line[0].lower()}{line[1:]}", file=sys.stderr)
    fmt = "html" if a.out and a.out.lower().endswith((".html", ".htm")) else "md"  # report.HTML is HTML too
    text = render(runs, fmt, a.title, slice_by=a.by)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"wrote {a.out}")
    else:
        print(text)
    return 0


def cmd_compare(a):
    from .report import NOT_ALIKE, compare, pct, setting_differences, signed
    from .stats import verdict_words

    run_a, run_b = _run_arg(a.a), _run_arg(a.b)
    diffs = setting_differences(run_a, run_b)
    if diffs:
        print(
            f"warning: {run_a.label} and {run_b.label} were {NOT_ALIKE}, so a change may come from the settings, "
            f"not the model:",
            file=sys.stderr,
        )
        for line in diffs:
            print(f"  {line}", file=sys.stderr)
    for c in compare(run_a, run_b):
        dropped = f", {c['dropped']} without an answer left out" if c.get("dropped") else ""
        print(
            f"{c['benchmark']:30} {signed(c['diff']):>6} [{signed(c['low'])}, {signed(c['high'])}] "
            f"p={c['p']:.3f} {verdict_words(c['verdict'])} (n={c['items']}{dropped}, "
            f"detectable ≈ {pct(c['detectable'])} points)"
        )
    return 0


def cmd_review(a):
    from .report import review_sheet

    n = review_sheet(_run_arg(a.run), a.out, n=a.n)
    print(f"wrote {n} answers to {a.out}: fill 'verdict' with dung (right), sai (wrong) or kho_hieu (unreadable)")
    return 0


def cmd_card(a):
    from .report import progress_card

    print(progress_card([_run_arg(r) for r in a.runs]))
    return 0


def cmd_census(a):
    from .census import census

    print(json.dumps(census(_bench_arg(a.bench), a.split), ensure_ascii=False, indent=2))
    return 0


def cmd_power(a):
    from .stats import detectable, half_width

    rows = []
    for bench in [_bench_arg(b) for b in a.bench]:
        rows.append((bench.title, len(bench.items(a.split))))
    rows += [(f"n = {n}", n) for n in a.n]
    print(f"{'set':40} {'items':>6} {'±95% (one run)':>15} {'detectable change, paired':>26}")
    for name, n in rows:
        print(
            f"{name:40} {n:>6} {100 * half_width(n, 0.5):>14.1f}  "
            f"{100 * detectable(n, 0.10):>7.1f} (10% disagree) {100 * detectable(n, 0.25):>5.1f} (25%)"
        )
    return 0


def _serve_token(a) -> str | None:
    """--token-file, else --token (visible in `ps`: warned), else VIEVAL_TOKEN."""
    import os
    import stat

    if a.token and a.token_file:
        raise ValueError("give the token once: --token-file FILE or --token, not both")
    if a.token_file:
        path = Path(a.token_file)
        try:
            # utf-8-sig: the byte order mark some editors write (Notepad, PowerShell) is no part of the token,
            # and strip() would keep it, a character that is not printable: the token refused as too short.
            token = path.read_text(encoding="utf-8-sig").strip()
            mode = path.stat().st_mode
        except (OSError, UnicodeDecodeError) as e:
            raise ValueError(f"--token-file {path}: {e}") from None
        if os.name != "nt" and mode & (stat.S_IRWXG | stat.S_IRWXO):
            logs.emit(f"vieval serve: warning: {path} is readable by other users: chmod 600 it", logging.WARNING)
        if not token:
            raise ValueError(f"--token-file {path} is empty")
        return token
    if a.token:
        logs.emit(
            "vieval serve: warning: --token shows in `ps` to every user of this machine; prefer --token-file FILE "
            "or the VIEVAL_TOKEN variable",
            logging.WARNING,
        )
        return a.token
    return os.environ.get("VIEVAL_TOKEN") or None


def cmd_serve(a):
    from .web import parse_endpoints, serve

    logs.setup(a.log_level, a.log_format)  # from the first word: a warning about the token is a JSON line too
    try:
        try:
            endpoints = parse_endpoints(a.endpoint, a.endpoints)
            token = _serve_token(a)
        except ValueError as e:
            logs.emit(f"vieval serve: {e}", logging.ERROR)
            return REFUSED
        return _serve_with(a, serve, endpoints, token)
    finally:
        logs.reset()


def _serve_with(a, serve, endpoints, token) -> int:
    return serve(
        a.runs,
        a.bench,
        host=a.host,
        port=a.port,
        token=token,
        endpoints=endpoints,
        tls_cert=a.tls_cert,
        tls_key=a.tls_key,
        insecure_http=a.insecure_http,
        user_header=a.user_header,
        log_level=a.log_level,
        log_format=a.log_format,
        resume_jobs=a.resume_jobs,
        cache_mb=a.cache_mb,
        max_base64=int(a.max_base64_mb * MB),
        max_jobs=a.max_jobs,
    )


def _shown(line: str) -> str:
    """A problem line fit for the terminal. It quotes names from a bundle, a folder or a benchmark, which can hold
    control characters (an escape sequence or a carriage return rewrites the screen: clears it, overprints a
    line with "ok") or bytes that are not UTF-8 (whose print stops with UnicodeEncodeError): each such
    character is shown escaped, \\x1b, \\r, \\udcff."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in line)


def cmd_check(a):
    from .data import check, load_benchmark

    if not Path(a.bench).is_dir():
        raise UsageError(f"{a.bench}: no such benchmark folder" + (" (a file)" if Path(a.bench).exists() else ""))
    problems = check(a.bench)
    for p in problems[:200]:
        print(_shown(p))
    bench = load_benchmark(a.bench)
    if bench.references != "complete":
        print(f"references: {bench.references} (items without a reference are measured, not scored)")
    print(f"{len(problems)} problems" if problems else "ok")
    return 1 if problems else 0


def cmd_new(a):
    from .data import SCAFFOLD_CARD, SCAFFOLD_ITEMS, write_benchmark

    root = Path(a.bench)
    if root.exists() and not root.is_dir():
        raise UsageError(f"{root} is a file: give a folder to make")
    if root.exists() and any(root.iterdir()):
        raise UsageError(f"{root} is not empty: give a new or empty folder")
    name = root.name
    card = dict(SCAFFOLD_CARD, name=name, title=name)
    items = [dict(it, id=str(it["id"]).replace("my-camera-set", name)) for it in SCAFFOLD_ITEMS]
    write_benchmark(root, card, {"test": items})
    (root / "media").mkdir(exist_ok=True)
    print(
        f"wrote {root}/benchmark.json and test.jsonl (4 example items). Put your images and videos in "
        f"{root}/media/, replace the examples, then run: python -m vieval check {root}"
    )
    return 0


PREPARE_EXTRA = ("datasets", "huggingface_hub", "PIL")  # pyproject.toml's [prepare] extra, by import name


def cmd_prepare(a):
    from .bench import PREPARERS, UnsafeRow

    if a.name not in PREPARERS:
        raise UsageError(f"unknown benchmark {a.name!r}; known: {', '.join(sorted(PREPARERS))}")
    try:
        bench = PREPARERS[a.name](Path(a.out) / a.name, split=a.split, limit=a.limit, media=not a.text_only)
    except UnsafeRow as e:
        raise UsageError(str(e)) from None
    except ImportError as e:
        if (e.name or "").split(".")[0] not in PREPARE_EXTRA:
            raise
        raise UsageError(
            f"{a.name} needs vieval's prepare extra (datasets, pillow, huggingface_hub; {e.name} is missing): "
            f'pip install "./vieval-{__version__}-py3-none-any.whl[prepare]" (the wheel uv build writes to '
            f'dist/), or from the repository pip install ".[prepare]"; connected side only'
        ) from None
    print(f"wrote {bench.root} ({sum(s['items'] for s in bench.card['splits'].values())} items)")
    return 0


def cmd_from_tar(a):
    from collections import Counter

    from .bench.tar import from_tar

    for flag, path in (("--gt", a.gt), ("--questions", a.questions), ("--references", a.references)):
        if path:  # read here first, so a file that is not JSON is named (the converter's error names none)
            try:
                json.loads(Path(path).read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
                raise UsageError(f"{flag} {path} is not a JSON file ({type(e).__name__}: {str(e)[:100]})") from None
    try:
        bench = from_tar(
            a.gt,
            a.out,
            questions=a.questions,
            references=a.references,
            videos=a.videos,
            lang=a.lang,
            split=a.split,
            name=a.name,
            title=a.title,
            prompts=a.prompts,
        )
    except ValueError as e:  # the converter's own refusals: an unknown TAR task, an answer that is not yes or no
        raise UsageError(str(e)) from None
    split = bench.default_split()
    items = bench.items(split)
    langs = Counter(it.get("lang") for it in items)
    unscored = sum(not it.get("answers") for it in items)
    print(
        f"wrote {bench.root}: {len(items)} items in split {split!r} "
        f"({', '.join(f'{n} {k}' for k, n in sorted(langs.items()))}), "
        f"{unscored} without a reference (references: {bench.references}); "
        f"prompts {'as given' if bench.card.get('prompts') else 'vieval'}; videos resolve under {bench.media_root()}"
    )
    return 0


def cmd_list(a):
    from .bench import CATALOGUE

    for name, info in CATALOGUE.items():
        pin = f"  @ {info['revision'][:12]}" if info.get("revision") else ""
        print(f"{name:20} {info['title']}  [{info['kind']}]  {info['source']}{pin}")
    return 0


def cmd_pack(a):
    from .bundle import pack
    from .data import sha256

    if a.no_code and not a.bench and not a.wheel:
        print("vieval pack: nothing to pack: give --bench or --wheel, or leave out --no-code", file=sys.stderr)
        return REFUSED
    try:
        m = pack(a.bench, a.out, include_code=not a.no_code, wheel=a.wheel)
    except ValueError as e:
        print(f"vieval pack: {e}", file=sys.stderr)
        return REFUSED
    size = sum(f["bytes"] for f in m["files"].values())
    names = sorted({arc.split("/")[1] for arc in m["files"] if arc.startswith("bench/")})
    print(f"wrote {a.out}: {len(m['files'])} files, {size / 1e6:.1f} MB before compression")
    if names:
        print(f"benchmarks: {', '.join(names)}")
    # sha256sum's format: carry these lines by another channel and check with `sha256sum -c` before unpacking
    print("SHA-256, to check out of band (sha256sum -c):")
    if a.wheel:
        print(f"{m['files'][f'wheels/{Path(a.wheel).name}']['sha256']}  {Path(a.wheel).name}")
    print(f"{sha256(Path(a.out))}  {Path(a.out).name}")
    return 0


# OpenSSL's verify codes for a certificate issued to another name: trusting it would not help.
NAME_MISMATCH = (62, 64)  # X509_V_ERR_HOSTNAME_MISMATCH, X509_V_ERR_IP_ADDRESS_MISMATCH
TRUST = "Trust the server's certificate or the CA that signed it: --cafile FILE (PEM), or the SSL_CERT_FILE variable"


def _probe_failure(e: BaseException, timeout: float) -> tuple[str, str]:
    """Why a health probe got no answer, in a few words, and its kind: "unreachable" (nothing answered),
    "certificate" (a certificate nothing here vouches for) or "other" (TLS or HTTP went wrong another way)."""
    import http.client
    import ssl
    import urllib.error

    from .run import Endpoint, _no_answer

    reason = e.reason if isinstance(e, urllib.error.URLError) else e
    if isinstance(reason, ssl.SSLCertVerificationError):
        why = f"certificate verify failed ({reason.verify_message or reason.reason or 'not trusted'})"
        return why, "other" if reason.verify_code in NAME_MISMATCH else "certificate"
    if isinstance(reason, str):  # urllib's own words
        return reason[:200], "other"
    if isinstance(e, ValueError):  # an address http.client refuses
        return str(e)[:200] or type(e).__name__, "other"
    if isinstance(e, http.client.HTTPException) and not isinstance(e, OSError):
        return f"not an HTTP answer ({type(e).__name__})", "other"
    why = _no_answer(e, Endpoint(url="", timeout=timeout))  # refused, no answer in time, a TLS error...
    return why, "other" if isinstance(reason, ssl.SSLError) else "unreachable"


def cmd_health(a):
    """Probe a vieval server's health route: exit 0 when it says ok, 1 otherwise (a container's
    HEALTHCHECK). Without --url: https, then http, on 127.0.0.1. A loopback probe skips the TLS
    certificate check (the certificate names the public host, and the probe sends nothing secret);
    a probe of another host checks it, against --cafile when given, else the system's CAs (or the
    SSL_CERT_FILE variable's). Never through a proxy; never follows a redirect. When no address
    answers, one line on stderr says why each failed, and how to trust a certificate when that was why."""
    import http.client
    import ssl
    import urllib.error
    import urllib.request
    from urllib.parse import urlsplit

    from .run import _NoRedirect
    from .web import is_loopback

    try:
        checked = ssl.create_default_context(cafile=a.cafile)
    except ssl.SSLError as e:
        raise UsageError(f"--cafile {a.cafile}: not a PEM certificate file ({e.reason or e})") from None
    except OSError as e:
        raise UsageError(f"--cafile {a.cafile}: {e.strerror or e}") from None
    unchecked = ssl.create_default_context()
    unchecked.check_hostname, unchecked.verify_mode = False, ssl.CERT_NONE
    urls = [a.url] if a.url else [f"{scheme}://127.0.0.1:{a.port}/healthz" for scheme in ("https", "http")]
    failures: list[tuple[str, str, str]] = []  # (url, why, kind)
    for url in urls:
        context = unchecked if is_loopback(urlsplit(url).hostname or "") else checked
        opener = urllib.request.build_opener(
            _NoRedirect, urllib.request.ProxyHandler({}), urllib.request.HTTPSHandler(context=context)
        )
        try:
            with opener.open(url, timeout=a.timeout) as r:  # noqa: S310 - an http(s) URL of the operator's
                status, body = r.status, r.read(1024)
        except urllib.error.HTTPError as e:
            status, body = e.code, e.read(1024)
        except (OSError, ValueError, http.client.HTTPException) as e:
            why, kind = _probe_failure(e, a.timeout)
            failures.append((url, why, kind))
            continue  # not this scheme, or nothing there: the next one
        try:
            word = json.loads(body).get("status", "")
        except (ValueError, AttributeError):
            word = ""
        print(word or f"HTTP {status}")
        return OK if status == 200 and word == "ok" else PROBLEM
    kinds = {kind for _, _, kind in failures}
    line = "; ".join(f"{url}: {why}" for url, why, _ in failures)
    lead = "unreachable" if kinds == {"unreachable"} else "no health answer"
    print(f"{lead}: {line}" + (f". {TRUST}" if "certificate" in kinds else ""), file=sys.stderr)
    return PROBLEM


def cmd_verify(a):
    from .bundle import verify

    if not Path(a.path).exists():
        raise UsageError(f"{a.path}: no such bundle or folder")
    problems = verify(a.path)
    for p in problems:
        print(_shown(p))
    print(f"{len(problems)} problems" if problems else "ok: every file matches its manifest")
    return 1 if problems else 0


def cmd_unpack(a):
    from .bundle import PART_WAY, unpack

    if not Path(a.bundle).is_file():
        raise UsageError(
            f"{a.bundle}: no such bundle" + (" (a folder: vieval verify checks one)" if Path(a.bundle).is_dir() else "")
        )
    problems = unpack(a.bundle, a.to)
    for p in problems:
        print(_shown(p))
    if not problems:
        print(f"checked and extracted into {a.to}")
    elif not problems[0].startswith(PART_WAY):  # once extracting began, some files are written: never say none
        print("nothing extracted")
    return 1 if problems else 0


def invoked_as() -> str:
    """The name this command was started under, for its usage lines: ``python -m vieval``, or the
    installed ``vieval`` script (pip's console script; ``vieval.exe`` on Windows)."""
    name = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else ""
    if name.startswith("vieval"):
        return name
    return "python -m vieval"  # argv[0] is vieval/__main__.py, or a test runner calling main()


def build_parser(prog: str = "python -m vieval") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Evaluate vision-language models in Vietnamese on any OpenAI-compatible endpoint.",
    )
    p.add_argument("--version", action="version", version=f"vieval {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("demo", help="the whole loop in seconds with a simulated model")
    s.add_argument("--out", default="demo-out")
    s.set_defaults(fn=cmd_demo)

    s = sub.add_parser("doctor", help="what this endpoint supports, before a long run")
    _server_args(s)
    s.add_argument(
        "--video",
        default=None,
        help="also send this clip the way a run will (--video-mode); in http mode, its path under --media-base-url",
    )
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("run", help="answer benchmarks with a model, then score")
    s.add_argument("--bench", action="append", required=True, help="a benchmark folder (repeat)")
    s.add_argument("--out", required=True, help="the run folder")
    s.add_argument("--lang", default="vi", help="the prompt language: vi or en")
    s.add_argument("--split", default=None)
    s.add_argument("--limit", type=_count, default=None, help="a fixed seeded subset per benchmark")
    s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--no-score", action="store_true")
    s.add_argument(
        "--max-errors",
        default="0",
        metavar="N|N%",
        help="how many items may end without an answer (failed calls) and the run still exit 0: a "
        "count or a share of the items (default 0); above it the run exits 3. Either way a run "
        "with a failed item is marked incomplete",
    )
    s.add_argument(
        "--allow-changed-settings",
        action="store_true",
        help="resume a run folder although its generation settings or benchmark files changed "
        "(run.json records the change); without it such a resume is refused",
    )
    s.add_argument(
        "--max-consecutive-failures",
        type=_count,
        default=20,
        metavar="N",
        help="stop the run, incomplete, after N calls in a row could not reach the endpoint (default 20)",
    )
    s.add_argument(
        "--break-lock",
        action="store_true",
        help="clear the run folder's lock first: only when the process named in it is gone",
    )
    _server_args(s)
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("score", help="score (or re-score) a run folder")
    s.add_argument("run")
    s.add_argument(
        "--strict",
        action="store_true",
        help="refuse to score when a benchmark's files changed since the run (default: warn)",
    )
    s.add_argument(
        "--break-lock",
        action="store_true",
        help="clear the run folder's lock first: only when the process named in it is gone",
    )
    s.set_defaults(fn=cmd_score)

    s = sub.add_parser("report", help="the readout for one or more runs (the first is the baseline)")
    s.add_argument("runs", nargs="+")
    s.add_argument("--out", default=None, help=".md or .html")
    s.add_argument("--title", default="Vietnamese VLM evaluation")
    s.add_argument("--by", default=None, help="also break scores down by an item meta field (event, camera...)")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("compare", help="run B against run A, paired, per benchmark")
    s.add_argument("a")
    s.add_argument("b")
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("review", help="a sheet of answers for a native reviewer")
    s.add_argument("run")
    s.add_argument("--out", default="review.csv")
    s.add_argument("--n", type=_count, default=30, help="answers per benchmark")
    s.set_defaults(fn=cmd_review)

    s = sub.add_parser("card", help="a progress card (Markdown) for a tracking doc")
    s.add_argument("runs", nargs="+")
    s.set_defaults(fn=cmd_card)

    s = sub.add_parser("serve", help="a web app over a folder of runs: leaderboard, answers, compare, review, new runs")
    s.add_argument("--runs", required=True, help="the folder of run folders; runs started from the page go there too")
    s.add_argument(
        "--bench", action="append", default=[], help="a folder of benchmark folders, or one benchmark folder (repeat)"
    )
    s.add_argument(
        "--host", default="127.0.0.1", help="any address but a loopback one needs a token, and TLS or --insecure-http"
    )
    s.add_argument("--port", type=_port, default=8765)
    s.add_argument(
        "--token-file",
        default=None,
        metavar="FILE",
        help="a file holding the secret the page is opened with once (/?token=...); required off loopback",
    )
    s.add_argument(
        "--token",
        default=None,
        help="the secret itself; it shows in `ps`, so prefer --token-file or the VIEVAL_TOKEN variable",
    )
    s.add_argument("--tls-cert", default=None, metavar="FILE", help="serve HTTPS with this certificate chain (PEM)")
    s.add_argument("--tls-key", default=None, metavar="FILE", help="the certificate's private key (PEM)")
    s.add_argument(
        "--insecure-http",
        action="store_true",
        help="allow plain HTTP on a non-loopback --host (the token then crosses the network in clear)",
    )
    s.add_argument(
        "--endpoint",
        action="append",
        default=[],
        metavar="NAME=URL",
        help="a model server the page may run against, by name (repeat); the page can also type an "
        "address on this machine, which gets no key",
    )
    s.add_argument(
        "--endpoints",
        default=None,
        metavar="FILE.json",
        help='endpoints with keys: {"NAME": {"url": "https://...", "key_env": "VAR"}}; a key is read from '
        "VAR and sent to that endpoint only",
    )
    s.add_argument(
        "--user-header",
        default=None,
        metavar="NAME",
        help="name the user from this request header, which a trusted reverse proxy sets (e.g. X-Remote-User); "
        "only when given, and only safe when nothing but that proxy reaches the server",
    )
    s.add_argument(
        "--cache-mb",
        type=_positive,
        default=256,
        metavar="MB",
        help="how much memory the pages computed from runs may hold (default 256); the least recently used go first",
    )
    s.add_argument(
        "--max-base64-mb",
        type=_positive,
        default=32,
        metavar="MB",
        help="the largest image or clip a run from the page sends in base64 mode (default 32)",
    )
    s.add_argument(
        "--max-jobs",
        type=_count,
        default=3,
        metavar="N",
        help="runs and scorings the page may have going at once (default 3); one more is refused (429)",
    )
    s.add_argument(
        "--resume-jobs",
        action="store_true",
        help="start again the jobs a previous server left interrupted (a restart, a crash), where they stopped; "
        "without it they are listed as interrupted",
    )
    s.add_argument(
        "--log-level",
        choices=["debug", "info", "warning", "error"],
        default="info",
        help="the server log's threshold (default info: every request in the access log)",
    )
    s.add_argument(
        "--log-format",
        choices=["text", "json"],
        default="text",
        help="text lines, or one JSON object per line on stderr (the banner too)",
    )
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("census", help="how a benchmark's references are spelled, and the cost under exact match")
    s.add_argument("bench")
    s.add_argument("--split", default=None)
    s.set_defaults(fn=cmd_census)

    s = sub.add_parser("power", help="how big a change each benchmark can detect")
    s.add_argument("--bench", action="append", default=[])
    s.add_argument("--split", default=None)
    s.add_argument("--n", type=_count, action="append", default=[])
    s.set_defaults(fn=cmd_power)

    s = sub.add_parser("check", help="validate a benchmark folder")
    s.add_argument("bench")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("new", help="start your own benchmark folder (camera footage, say)")
    s.add_argument("bench")
    s.set_defaults(fn=cmd_new)

    s = sub.add_parser("list", help="the public benchmarks `prepare` knows")
    s.set_defaults(fn=cmd_list)

    s = sub.add_parser("prepare", help="download and convert a public benchmark (connected side)")
    s.add_argument("name")
    s.add_argument("--out", default="bench")
    s.add_argument("--split", default=None)
    s.add_argument("--limit", type=_count, default=None)
    s.add_argument("--text-only", action="store_true", help="skip the images (enough for census and power)")
    s.set_defaults(fn=cmd_prepare)

    s = sub.add_parser(
        "from-tar",
        help="turn a TAR file (a dev set, TAR-Bench's test file or a translation of it) into a benchmark folder",
    )
    s.add_argument("--gt", required=True, help="a file in TAR-Bench's test format; empty answers make it unscored")
    s.add_argument("--questions", default=None, help="JSON {item_index: translated question}")
    s.add_argument("--references", default=None, help="JSON {item_index: translated reference} (open-ended)")
    s.add_argument("--videos", default=None, help="the folder TAR's video_id paths resolve under")
    s.add_argument("--lang", default="vi", help="vi: translated questions; en: the English ones (question_en)")
    s.add_argument("--split", default=None, help="default: test for TAR-Bench's test file, else dev")
    s.add_argument("--name", default=None, help="the benchmark's name (default: the --out folder's name)")
    s.add_argument("--title", default=None)
    s.add_argument(
        "--prompts",
        choices=["auto", "as-given", "vieval"],
        default="auto",
        help="as-given sends questions that carry their own answer instruction as they are (auto: "
        "when they do); vieval wraps bare questions in its templates",
    )
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_from_tar)

    from . import gymio  # standard library only, like the rest: the offline side has it too

    gymio.add_export_args(sub.add_parser("export-gym", help=gymio.EXPORT_HELP))
    gymio.add_import_args(sub.add_parser("import-gym", help=gymio.IMPORT_HELP))

    s = sub.add_parser("pack", help="one .tar.gz of the code and benchmarks, with checksums, for an air gap")
    s.add_argument("--bench", action="append", default=[], help="a benchmark folder (repeat); none: the code alone")
    s.add_argument("--out", required=True)
    s.add_argument("--no-code", action="store_true")
    s.add_argument(
        "--wheel",
        default=None,
        metavar="FILE",
        help="also carry vieval's built wheel (uv build) under wheels/, for pip install --no-index on the other "
        "side; it must be this version's",
    )
    s.set_defaults(fn=cmd_pack)

    s = sub.add_parser("health", help="probe a vieval server's /healthz (exit 0 when ok): a container's HEALTHCHECK")
    s.add_argument(
        "--url",
        type=_http_url,
        default=None,
        help="the health route's http(s) URL (default: https, then http, on 127.0.0.1); a redirect is not followed",
    )
    s.add_argument("--port", type=_port, default=8765, help="the port on 127.0.0.1 when no --url is given")
    s.add_argument("--timeout", type=_positive, default=2.0, help="seconds per attempt (default 2)")
    s.add_argument(
        "--cafile",
        default=None,
        metavar="FILE",
        help="trust this certificate (PEM): the server's own, e.g. the one serve --tls-cert uses, or the CA that "
        "signed it, when the probe checks it (a host other than this machine); default: the system's CAs, or the "
        "SSL_CERT_FILE variable's",
    )
    s.set_defaults(fn=cmd_health)

    s = sub.add_parser("verify", help="check a bundle or an unpacked folder against its manifest")
    s.add_argument("path")
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser("unpack", help="check a bundle, then extract it")
    s.add_argument("bundle")
    s.add_argument("--to", required=True)
    s.set_defaults(fn=cmd_unpack)
    return p


def _raise_terminated(signum, frame):
    raise Terminated()


# The arguments that name files or folders. A file error on one of them (or inside, or above it: a folder
# that cannot be made) is a bad argument, said in one line; one on a path no argument names is a fault, and
# keeps its traceback.
PATH_ARGS = (
    "out",
    "bench",
    "runs",
    "run",
    "a",
    "b",
    "path",
    "bundle",
    "to",
    "gt",
    "questions",
    "references",
    "videos",
    "rollouts",
    "inputs",
    "wheel",
    "token_file",
    "tls_cert",
    "tls_key",
    "endpoints",
    "video",
    "cafile",
)


def _beside(target: Path, given: Path) -> bool:
    """Whether ``target`` is the temporary file vieval writes next to ``given`` and renames over it:
    ``.<name>.<id>.tmp`` (fsio's atomic writes, pack's bundle) or ``<name>.tmp`` (export-gym's rows)."""
    if target.parent != given.parent:
        return False
    return target.name == f"{given.name}.tmp" or bool(
        re.fullmatch(rf"\.{re.escape(given.name)}\.[0-9a-f]+\.tmp", target.name)
    )


def names_an_argument(e: OSError, a) -> str | None:
    """The file a file error is about when it is a path the command line named (that path, one inside it, a
    folder above it that could not be made, or the temporary file written next to it and renamed into place),
    else None. A rename's error names two files: the one it names is said, the destination first."""
    for filename in (e.filename2, e.filename):
        if not filename or not isinstance(filename, (str, bytes, os.PathLike)):
            continue
        target = Path(os.path.abspath(os.fsdecode(filename)))
        for name in PATH_ARGS:
            value = getattr(a, name, None)
            for v in value if isinstance(value, list) else [value]:
                if isinstance(v, str) and v:
                    given = Path(os.path.abspath(v))
                    if target == given or given in target.parents or target in given.parents or _beside(target, given):
                        return os.fsdecode(filename)
    return None


def main(argv=None) -> int:
    a = build_parser(invoked_as()).parse_args(argv)
    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _raise_terminated)
    from .fsio import FormatError

    try:
        return a.fn(a) or 0
    except UsageError as e:
        print(f"vieval {a.cmd}: {e}", file=sys.stderr)
        return REFUSED
    except OSError as e:  # a path the command line named: one line, never a traceback; any other: a fault
        named = names_an_argument(e, a)
        if not named:
            raise
        print(f"vieval {a.cmd}: {e.strerror or e}: {named}", file=sys.stderr)
        return REFUSED
    except FormatError as e:  # a file from a newer vieval: say so, never misread it
        print(f"vieval: {e}", file=sys.stderr)
        return REFUSED
    except KeyboardInterrupt as e:  # Ctrl-C or SIGTERM: a one-line goodbye, never a traceback
        print("vieval: stopped", file=sys.stderr)
        return TERMINATED if isinstance(e, Terminated) else INTERRUPTED
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
