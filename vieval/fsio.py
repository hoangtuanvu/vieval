"""The files a run leaves on disk: versioned, written whole, and worked on by one process at a time.
Standard library only.

Formats: run.json, metrics.json, review.json and a benchmark's card carry ``"format": FORMAT``. A
reader takes a file without one (vieval 0.1: format 0) and any format up to its own, and refuses a
newer one with "written by a newer vieval (format N); upgrade" rather than misread it. A format
changes only when an older reader would misread the file.

Atomic writes: run.json, scores.jsonl, metrics.json, review.json and a benchmark's card are each
written to a temporary file next to the target, flushed to disk, then renamed over it
(``os.replace``): a reader, or a crash half-way, sees the old file or the new one, never half of
one. predictions.jsonl is the exception: answers are appended and flushed one line at a time, and a
reader skips a line cut short.

The run-folder lock: ``vieval run``, ``vieval score`` and the web app's jobs hold
``<folder>/.vieval.lock`` while they work, a file created with O_CREAT|O_EXCL that names its holder
(host, pid, start time, command). A second process refuses to start and says who holds the folder.
A lock left by a process that is gone (same host, pid no longer running) is taken over with a
warning; any other lock is cleared only on the operator's word (``--break-lock``). The lock file
appears whole (written aside, then hard-linked into place), and a takeover moves the stale file
aside before it removes it, so two processes racing for one folder never both hold it.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
import stat
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .logs import warn

LOCK = ".vieval.lock"
FORMAT = 1  # the layout of the JSON files this vieval writes, and the newest it reads


# --- formats -------------------------------------------------------------------------------------


class FormatError(ValueError):
    """A file this vieval cannot read: written by a newer one, with a malformed format number, or damaged
    (not JSON, not UTF-8, not an object)."""


def check_format(obj, path):
    """``obj``, the content of the JSON file at ``path``, if this vieval can read it."""
    if not isinstance(obj, dict):
        return obj
    n = obj.get("format", 0)
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise FormatError(f'{path}: "format" must be a whole number, not {n!r}')
    if n > FORMAT:
        raise FormatError(f"{path} was written by a newer vieval (format {n}); upgrade")
    return obj


def read_json(path):
    """A JSON file's content, its format checked. Every file read so holds an object (run.json, metrics.json):
    one cut short, emptied, not UTF-8 or holding something else is a FormatError naming it, said in one line
    like a newer format, never a traceback."""
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise FormatError(f"{path} cannot be read ({type(e).__name__}: {str(e)[:100]}): it is damaged") from None
    if not isinstance(obj, dict):
        raise FormatError(f"{path} holds no JSON object: it is damaged")
    return check_format(obj, path)


def _fsync_dir(folder: Path) -> None:
    """Make the rename itself durable (POSIX); a no-op where a folder cannot be opened."""
    if os.name == "nt":
        return
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_chunks(path, chunks) -> None:
    """Write the byte strings ``chunks`` to ``path`` atomically. The temporary file gets the mode a
    plain ``open(path, "w")`` would (the umask applies), or the mode of the file it replaces."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        with os.fdopen(fd, "wb") as f:
            for chunk in chunks:
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp, stat.S_IMODE(os.stat(path).st_mode))
        except FileNotFoundError:
            pass
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    _fsync_dir(path.parent)


def atomic_write_text(path, text: str) -> None:
    atomic_write_chunks(path, [text.encode("utf-8")])


def atomic_write_json(path, obj) -> None:
    """``obj`` as indented UTF-8 JSON and a final newline: the layout of every JSON file vieval writes."""
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def atomic_write_jsonl(path, rows) -> None:
    """One JSON object per line; ``rows`` may be a generator (scores.jsonl of a large run streams)."""
    atomic_write_chunks(path, ((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8") for r in rows))


# --- the run-folder lock -------------------------------------------------------------------------


class Locked(RuntimeError):
    """Another process works in this folder (or its lock file cannot be read)."""

    def __init__(self, folder, holder: dict):
        self.folder, self.holder = Path(folder), holder
        if holder.get("folder"):
            msg = (
                f"{self.folder / LOCK} is a folder where {self.folder}'s lock file goes: no vieval makes one, and "
                f"--break-lock removes a lock file, never a folder; if nothing uses it, remove it"
            )
        elif holder.get("unreadable"):
            msg = (
                f"{self.folder} has a lock file that cannot be read ({self.folder / LOCK}): if no vieval "
                f"works in this folder, pass --break-lock"
            )
        else:
            msg = (
                f"{self.folder} is in use by {describe(holder)}: wait for it to finish, or pass --break-lock "
                f"if that process is gone"
            )
        super().__init__(msg)


def describe(holder: dict) -> str:
    return (
        f"pid {holder.get('pid', '?')} on {holder.get('host', '?')} since {holder.get('started', '?')} "
        f"({holder.get('command', 'vieval')})"
    )


def _warn(message: str) -> None:
    warn(message)  # stderr on the command line; the server's log under `vieval serve`


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _alive(pid) -> bool:
    """Whether a process with this pid runs on this machine. On Windows, os.kill(pid, 0) would not
    test but signal, so a holder is taken to be alive there (--break-lock clears it)."""
    if os.name == "nt" or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # PermissionError: alive, another user's
        return True
    except OverflowError:  # a pid too large for this system: a damaged lock, doubtful like pid 0 (--break-lock)
        return True
    return True


def _lock_text(path: Path) -> str | None:
    """The text of the regular file at ``path``; None for anything else, never read: a pipe waits for a writer,
    a device may never end. Opened without blocking, so a pipe cannot hold up the open either."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        chunks = []
        while chunk := os.read(fd, 1 << 16):
            chunks.append(chunk)
        return b"".join(chunks).decode("utf-8")
    finally:
        os.close(fd)


def _read_lock(path: Path) -> dict | None:
    """The holder a lock file names; None without a lock file. An empty file may be one its holder
    has just created and not yet written, so it is read again before it counts as unreadable. Anything
    at the lock's name that is no regular file is unreadable: a folder says so ("folder"), since
    --break-lock removes a file, never a folder."""
    for _ in range(4):
        try:
            if stat.S_ISDIR(os.lstat(path).st_mode):
                return {"unreadable": True, "folder": True}
            text = _lock_text(path)
        except FileNotFoundError:
            return None
        except OSError:
            return {"unreadable": True}
        except UnicodeDecodeError:  # not UTF-8: not a lock vieval wrote
            text = ""
        if text is None:  # a pipe, a device: not a lock vieval wrote
            return {"unreadable": True}
        try:
            obj = json.loads(text)
        except (json.JSONDecodeError, RecursionError):  # cut short, or nested deeper than the parser goes
            obj = None
        if isinstance(obj, dict):
            return obj
        time.sleep(0.05)
    return {"unreadable": True}


def _stale(holder: dict) -> bool:
    """Taken on this host by a process that no longer runs, or by an earlier process with this one's
    pid: a container starts its server as the same pid every time, so a lock naming this pid that this
    process did not take was left by the process before the restart."""
    if holder.get("unreadable") or holder.get("host") != socket.gethostname():
        return False
    if holder.get("pid") == os.getpid():
        nonce = holder.get("nonce")
        with _held_lock:
            return not isinstance(nonce, str) or nonce not in _mine  # a nonce that is no string is not one of ours
    return not _alive(holder.get("pid"))


def lock_holder(folder) -> dict | None:
    """Who holds the folder's lock, or None when it is free or its holder is gone."""
    holder = _read_lock(Path(folder) / LOCK)
    return None if holder is None or _stale(holder) else holder


def _unlink(path: Path) -> None:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass


def _write_lock(path: Path, info: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(info, f)
        f.flush()
        os.fsync(f.fileno())


def _create(path: Path, info: dict) -> bool:
    """Create the lock file whole, or not at all; False when a lock exists. The content is written
    to a file of its own first and hard-linked to the lock's name (an atomic create that fails when
    the name is taken, also on NFS), so no reader ever finds the lock empty or half-written."""
    tmp = path.with_name(f"{path.name}.{info['nonce']}.new")
    try:
        _write_lock(tmp, info)
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
        except OSError:  # a file system without hard links: create in place
            try:
                _write_lock(path, info)
            except FileExistsError:
                return False
            except BaseException:
                _unlink(path)
                raise
            return True
    finally:
        _unlink(tmp)


def _take_over(path: Path, seen: dict) -> bool:
    """Remove the stale lock ``seen``, and only it. The file is moved aside first (a rename only one
    process can make), then read: a fresh lock another process took meanwhile is put back, and
    False says the folder is held."""
    grave = path.with_name(f"{path.name}.{secrets.token_hex(6)}.stale")
    try:
        os.rename(path, grave)
    except FileNotFoundError:
        return True  # already gone: try to create again
    if _read_lock(grave) == seen:
        _unlink(grave)
        return True
    try:
        os.link(grave, path)  # back where it was, unless yet another lock is there
    except OSError:
        if not path.exists():
            os.rename(grave, path)
    _unlink(grave)
    return False


def _acquire(folder: Path, command: str, break_lock: bool) -> dict:
    path = folder / LOCK
    if break_lock:
        holder = _read_lock(path)
        if holder is not None and holder.get("folder"):
            raise Locked(folder, holder)  # never removed: it says to remove it by hand
        if holder is not None:
            _warn(
                f"breaking the lock on {folder} held by "
                f"{'an unreadable lock file' if holder.get('unreadable') else describe(holder)}"
            )
            _unlink(path)
    info = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started": _now(),
        "command": command,
        "nonce": secrets.token_hex(8),
    }
    with _held_lock:
        _mine.add(info["nonce"])  # before the file exists: a lock this process takes is never stale to it
    try:
        for _ in range(5):
            if _create(path, info):
                return info
            holder = _read_lock(path)
            if holder is None:
                continue  # released meanwhile: try again
            if not _stale(holder):
                raise Locked(folder, holder)
            if not _take_over(path, holder):
                raise Locked(folder, _read_lock(path) or {"unreadable": True})
            _warn(f"taking over the lock on {folder}: {describe(holder)} is no longer running")
        raise Locked(folder, _read_lock(path) or {"unreadable": True})
    except BaseException:
        with _held_lock:
            _mine.discard(info["nonce"])
        raise


def _release(folder: Path, info: dict) -> None:
    """Remove the lock if it is still this holder's (an operator may have broken it meanwhile)."""
    path = folder / LOCK
    holder = _read_lock(path)
    if holder is not None and holder.get("nonce") == info.get("nonce"):
        _unlink(path)
    with _held_lock:
        _mine.discard(info.get("nonce"))


_held: dict[str, list] = {}  # folder -> [thread id, depth]: nested takes in one thread
_mine: set = set()  # the nonces of the locks this process holds (or is taking)
_held_lock = threading.Lock()


def _absent(folder: Path) -> list[Path]:
    """``folder`` and its ancestors that do not exist yet, the deepest first."""
    out = []
    while not folder.exists() and folder != folder.parent:
        out.append(folder)
        folder = folder.parent
    return out


def _remove_if_empty(made: list[Path]) -> None:
    """Remove the folders this process made (the deepest first) while they are empty: a run refused
    before it wrote anything leaves no folder behind."""
    for path in made:
        try:
            path.rmdir()  # only an empty folder: whatever another process put there stays
        except OSError:
            return


@contextmanager
def run_lock(folder, command: str, break_lock: bool = False, create: bool = False):
    """Hold ``folder``'s lock for the ``with`` block; raises Locked when another process holds it.
    ``create`` makes the folder first (a new run); otherwise it must exist (scoring one). A folder
    ``create`` made, and the ones above it it made, are removed again when the block leaves them empty
    (a run refused before it wrote anything).

    A thread that already holds the folder's lock takes it again freely (``vieval run`` holds it
    across answering and scoring, and each of those takes it too); another thread of the same
    process is refused like any other process."""
    folder = Path(folder)
    made: list[Path] = []
    if create:
        made = _absent(folder)
        folder.mkdir(parents=True, exist_ok=True)
    elif not folder.is_dir():
        raise FileNotFoundError(f"{folder} is not a folder")
    key = str(folder.resolve())
    me = threading.get_ident()
    with _held_lock:
        entry = _held.get(key)
        if entry is not None and entry[0] != me:
            entry = None  # another thread's: taken like any other process's
        if entry is not None:
            entry[1] += 1
    if entry is not None:
        try:
            yield entry
        finally:
            with _held_lock:
                entry[1] -= 1
        return
    for attempt in (1, 2):
        try:
            info = _acquire(folder, command, break_lock)
            break
        except FileNotFoundError:
            # Another run made the same new folder, was refused and removed it, between this one's mkdir and
            # its lock: make it again, once.
            if not create or attempt == 2:
                _remove_if_empty(made)
                raise
            made = sorted({*made, *_absent(folder)}, key=lambda p: len(p.parts), reverse=True)  # deepest first
            folder.mkdir(parents=True, exist_ok=True)
        except BaseException:
            _remove_if_empty(made)
            raise
    with _held_lock:
        _held[key] = [me, 1]
    try:
        yield info
    finally:
        with _held_lock:
            _held.pop(key, None)
        _release(folder, info)
        _remove_if_empty(made)
