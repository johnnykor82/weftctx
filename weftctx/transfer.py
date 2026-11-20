"""Laptop mode, both ends: ``weftctx push`` here and ``weftctx receive`` there.

A laptop keeps writing its queue exactly as before; nothing here touches the
hook. ``push`` copies the lines the server has not acknowledged yet to the
server in one SSH call and remembers the acknowledged byte offset per queue
file. ``receive`` runs on the server, appends the bytes it does not have yet to
its own queue (``inbox/<agent>/<machine>--<file>``), stamps every envelope with
``"machine": NAME`` and answers one JSON line per chunk.

The protocol, one chunk:

    → {"agent": "codex", "file": "s1.jsonl", "offset": 4096, "bytes": 812}
      <812 bytes: complete queue lines>
    ← {"file": "s1.jsonl", "ok": true, "have": 4908}

``offset`` is where this chunk starts in the laptop's file, ``have`` is how
many bytes of that file the server has after this chunk. ``ok: false`` means
``offset > have`` (a hole): the server writes nothing and the laptop resends
from ``have``. A chunk whose ``offset`` is below ``have`` is partly duplicate:
the server skips ``have - offset`` bytes. Re-sending is always safe, so a lost
answer costs traffic but never duplicates events.
"""
from __future__ import annotations

import fcntl
import json
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, TextIO, Tuple

from . import inbox, remote

# One push is one conversation with the server; a big queue is still bounded by
# the SSH options (ConnectTimeout) and by this wall-clock limit.
PUSH_TIMEOUT = 120.0
# The first attempt plus two resends after a hole (ТЗ §20, шаг Н1).
PUSH_ROUNDS = 3
REMOTE_CHECK_TIMEOUT = 10.0


# ------------------------------------------------------------------ paths


def remote_key(machine: str, agent: str, name: str) -> str:
    """Key of one remote file in the server's ``inbox_progress``."""
    return f"remote:{machine}/{agent}/{name}"


def server_name(machine: str, name: str) -> str:
    """The server's queue file for a laptop file: ``<machine>--<session>.jsonl``."""
    return f"{machine}--{name}"


def sent_path(home_dir: str, agent: str) -> str:
    return os.path.join(home_dir, "inbox", inbox.safe_name(agent), ".sent.json")


def push_lock_path(home_dir: str) -> str:
    return os.path.join(home_dir, "inbox", ".push.lock")


def _agents(home_dir: str) -> List[str]:
    root = os.path.join(home_dir, "inbox")
    try:
        return sorted(entry.name for entry in os.scandir(root)
                      if entry.is_dir() and not entry.name.startswith("."))
    except OSError:
        return []


def _queue_files(home_dir: str, agent: str) -> List[str]:
    folder = os.path.join(home_dir, "inbox", inbox.safe_name(agent))
    try:
        return sorted(name for name in os.listdir(folder) if name.endswith(".jsonl"))
    except OSError:
        return []


def _load_sent(home_dir: str, agent: str) -> Dict[str, int]:
    try:
        with open(sent_path(home_dir, agent), "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not isinstance(loaded, dict):
        return {}
    out: Dict[str, int] = {}
    for name, value in loaded.items():
        try:
            out[str(name)] = max(0, int(value))
        except (TypeError, ValueError):
            continue
    return out


def _save_sent(home_dir: str, agent: str, values: Dict[str, int]) -> None:
    """Write the offsets atomically: a crash must not lose the old file."""
    path = sent_path(home_dir, agent)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(values, handle, ensure_ascii=False, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _remember(home_dir: str, agent: str, name: str, have: int) -> None:
    values = _load_sent(home_dir, agent)
    values[name] = max(0, int(have))
    _save_sent(home_dir, agent, values)


def _forget(home_dir: str, agent: str, name: str) -> None:
    values = _load_sent(home_dir, agent)
    if values.pop(name, None) is not None:
        _save_sent(home_dir, agent, values)


# ------------------------------------------------------------------- push


def _complete_bytes(path: str, start: int) -> Optional[bytes]:
    """Whole lines from ``start``; None when only an unterminated tail is left."""
    try:
        with open(path, "rb") as handle:
            handle.seek(start)
            data = handle.read()
    except OSError:
        return None
    if not data:
        return None
    cut = data.rfind(b"\n") + 1
    return data[:cut] if cut else None


def _have(sent_map: Dict[str, int], name: str, size: int) -> int:
    """Acknowledged offset of one file; a replaced (shorter) file counts as new."""
    have = sent_map.get(name, 0)
    return 0 if have > size else have


def _chunks(home_dir: str, agents: Iterable[str]) -> List[Tuple[str, str, int, bytes]]:
    """What to send now: (agent, file, offset, complete bytes) per queue file."""
    chunks: List[Tuple[str, str, int, bytes]] = []
    for agent in agents:
        sent_map = _load_sent(home_dir, agent)
        for name in _queue_files(home_dir, agent):
            path = os.path.join(home_dir, "inbox", inbox.safe_name(agent), name)
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            sent = _have(sent_map, name, size)
            if sent >= size:
                continue
            data = _complete_bytes(path, sent)
            if data:
                chunks.append((agent, name, sent, data))
    return chunks


def _payload(chunks: List[Tuple[str, str, int, bytes]]) -> bytes:
    parts: List[bytes] = []
    for agent, name, offset, data in chunks:
        header = {"agent": agent, "file": name, "offset": offset, "bytes": len(data)}
        parts.append(json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        parts.append(b"\n")
        parts.append(data)
    return b"".join(parts)


def _parse_answers(raw: bytes) -> List[Dict[str, Any]]:
    answers: List[Dict[str, Any]] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            loaded = json.loads(line)
        except ValueError:
            continue
        if isinstance(loaded, dict):
            answers.append(loaded)
    return answers


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()[:300]
    return ""


def push(home_dir: Optional[str] = None, agent: Optional[str] = None,
         config: Any = None, out: Optional[TextIO] = None) -> int:
    """Send every new line of the local queue to the server; always exit 0."""
    home_dir = home_dir or inbox.home()
    out = out or sys.stdout
    if config is None:
        from .config import PluginConfig  # lazy: `hook` must not import config

        config = PluginConfig()
    if not remote.is_laptop(config):
        print("Память хранится на этом компьютере: отправлять на сервер нечего.", file=out)
        return 0
    handle = _acquire_push_lock(home_dir)
    if handle is None:
        return 0                     # another push is already talking to the server
    try:
        return _push_locked(home_dir, agent, config)
    finally:
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()
        except Exception:
            pass


def _acquire_push_lock(home_dir: str):
    path = push_lock_path(home_dir)
    handle = None
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        handle = open(path, "a", encoding="utf-8")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except OSError:
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass
        return None


def _push_locked(home_dir: str, agent: Optional[str], config: Any) -> int:
    machine = remote.machine_name(config)
    agents = [agent] if agent else _agents(home_dir)
    for _round in range(PUSH_ROUNDS):
        chunks = _chunks(home_dir, agents)
        if not chunks:
            break
        code, raw, stderr = remote.run_remote(
            config, ("receive", "--machine", machine), _payload(chunks), PUSH_TIMEOUT)
        answers = _parse_answers(raw)
        refused = False
        for index, (chunk_agent, name, offset, data) in enumerate(chunks):
            answer = answers[index] if index < len(answers) else None
            if not isinstance(answer, dict) or answer.get("file") not in (None, name):
                continue         # no answer: nothing was confirmed, keep the offset
            try:
                have = int(answer.get("have", offset + len(data)))
            except (TypeError, ValueError):
                continue
            if answer.get("ok"):
                _remember(home_dir, chunk_agent, name, max(offset, have))
            else:
                # A hole on the server: trust its number and resend from there.
                refused = True
                _remember(home_dir, chunk_agent, name, have)
        if code != 0:
            inbox.log_error(home_dir, f"push: сервер не отвечает (ssh код {code}): "
                                      f"{_first_line(stderr) or 'без сообщения'}")
            break
        if not refused:
            break
    _cleanup_sent(home_dir, agents)
    return 0


def _cleanup_sent(home_dir: str, agents: Iterable[str]) -> None:
    """Drop fully sent queue files older than the queue keeps them (§4)."""
    import time

    from .worker import INBOX_KEEP_DAYS  # lazy: push should start quickly

    now = time.time()
    cutoff = INBOX_KEEP_DAYS * 86400
    for agent in agents:
        for name in _queue_files(home_dir, agent):
            path = os.path.join(home_dir, "inbox", inbox.safe_name(agent), name)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            if now - stat.st_mtime < cutoff:
                continue
            if _have(_load_sent(home_dir, agent), name, stat.st_size) < stat.st_size:
                continue
            if _unlink_unchanged(path, stat.st_size):
                _forget(home_dir, agent, name)


def _unlink_unchanged(path: str, size: int) -> bool:
    try:
        handle = open(path, "r+", encoding="utf-8")
    except OSError:
        return False
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            if os.fstat(handle.fileno()).st_size != size:
                return False
            os.unlink(path)
            return True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
    except OSError:
        return False
    finally:
        handle.close()


def waiting(home_dir: str, agent: str) -> Dict[str, Any]:
    """What this agent's queue still holds for the server (used by `doctor`)."""
    sent = _load_sent(home_dir, agent)
    result: Dict[str, Any] = {"files": 0, "bytes": 0, "lines": 0, "oldest": None}
    for name in _queue_files(home_dir, agent):
        path = os.path.join(home_dir, "inbox", inbox.safe_name(agent), name)
        try:
            stat = os.stat(path)
        except OSError:
            continue
        have = _have(sent, name, stat.st_size)
        left = stat.st_size - have
        if left <= 0:
            continue
        result["files"] += 1
        result["bytes"] += left
        result["lines"] += _count_lines(path, have, left)
        oldest = result["oldest"]
        result["oldest"] = stat.st_mtime if oldest is None else min(oldest, stat.st_mtime)
    return result


def _count_lines(path: str, start: int, length: int) -> int:
    try:
        with open(path, "rb") as handle:
            handle.seek(start)
            return handle.read(length).count(b"\n")
    except OSError:
        return 0


# ---------------------------------------------------------------- receive


def receive(home_dir: str, machine: str, stream, out: TextIO,
            config: Any = None) -> int:
    """Take a stream of chunks into the server's queue; one answer per chunk.

    ``stream`` is a binary reader (stdin), ``out`` a text writer (stdout).
    A bad line inside a chunk is kept as it came and logged: it must not stop
    the rest of the stream. Exit code 0 unless the stream itself is broken.
    """
    machine = inbox.safe_name((machine or "").strip())
    if not machine or machine == "_nosession":
        print("weftctx receive: нужен --machine NAME", file=sys.stderr)
        return 2
    from .store import ContextStore  # lazy: the hook never loads the database

    dim = 1024
    if config is not None:
        try:
            dim = int(remote.setting(config, "embedding_dim", 1024) or 1024)
        except (TypeError, ValueError):
            dim = 1024
    # ContextStore prints "Database initialized at …" on a fresh base; stdout
    # here is the protocol channel, so that one line must not get into it.
    import contextlib
    import io

    os.makedirs(os.path.join(home_dir, "db"), exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        store = ContextStore(os.path.join(home_dir, "db", "plugin.db"), embedding_dim=dim)

    touched = set()
    try:
        while True:
            header = stream.readline()
            if not header:
                return 0            # the laptop finished: a clean end of stream
            if not header.strip():
                continue
            try:
                head = json.loads(header.decode("utf-8"))
                agent = inbox.safe_name(str(head.get("agent") or ""))
                name = os.path.basename(str(head.get("file") or ""))
                offset = int(head.get("offset") or 0)
                length = int(head.get("bytes") or 0)
            except (UnicodeDecodeError, ValueError, TypeError, AttributeError) as error:
                inbox.log_error(home_dir, f"receive {machine}: bad chunk header "
                                          f"{header[:200]!r}: {error!r}")
                return 1            # cannot resync: the stream is broken
            if not name.endswith(".jsonl") or offset < 0 or length < 0:
                inbox.log_error(home_dir, f"receive {machine}: bad chunk "
                                          f"agent={agent!r} file={name!r} "
                                          f"offset={offset} bytes={length}")
                return 1
            data = stream.read(length)
            if len(data) < length:
                inbox.log_error(home_dir, f"receive {machine}: stream ended inside "
                                          f"{agent}/{name}, got {len(data)} of {length} bytes")
                return 1
            key = remote_key(machine, agent, name)
            progress = store.get_inbox_progress(key)
            have = max(0, int(progress["byte_offset"]))
            if offset > have:
                _answer(out, name, False, have)
                continue
            used = data
            if used and not used.endswith(b"\n"):
                # Not a whole line: leave it in the laptop's file for next time.
                used = used[:used.rfind(b"\n") + 1] if b"\n" in used else b""
            skip = min(have - offset, len(used))
            appended = used[skip:]
            new_have = max(have, offset + len(used))
            if appended:
                lines = _append(home_dir, agent, server_name(machine, name), appended, machine)
                if lines is None:
                    _answer(out, name, False, have)
                    continue
                store.set_inbox_progress(key, new_have,
                                         int(progress["lines_done"]) + lines)
                have = new_have
                touched.add(agent)
            elif new_have > have:
                store.set_inbox_progress(key, new_have, int(progress["lines_done"]))
                have = new_have
            _answer(out, name, True, have)
    finally:
        for agent in sorted(touched):
            inbox.spawn_worker(home_dir, agent)


def _answer(out: TextIO, name: str, ok: bool, have: int) -> None:
    out.write(json.dumps({"file": name, "ok": bool(ok), "have": int(have)},
                         ensure_ascii=False, separators=(",", ":")) + "\n")
    out.flush()


def _append(home_dir: str, agent: str, name: str, data: bytes,
            machine: str) -> Optional[int]:
    """Append chunk lines to the server queue; None when writing failed."""
    path = os.path.join(home_dir, "inbox", inbox.safe_name(agent), name)
    lines = 0
    payload: List[bytes] = []
    for raw in data.splitlines(keepends=True):
        if not raw.strip():
            continue
        payload.append(_with_machine(raw, machine, home_dir, agent, name))
        lines += 1
    if not payload:
        return 0
    try:
        _write_bytes(path, b"".join(payload))
    except OSError as error:
        inbox.log_error(home_dir, f"receive {machine}: cannot write {path}: {error!r}")
        return None
    return lines


def _with_machine(raw: bytes, machine: str, home_dir: str, agent: str, name: str) -> bytes:
    """One queue line with ``"machine"`` added; a bad line is kept untouched."""
    try:
        envelope = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        inbox.log_error(home_dir, f"receive {machine}: bad queue line in "
                                  f"{agent}/{name}: {error!r} {raw[:200]!r}")
        return raw if raw.endswith(b"\n") else raw + b"\n"
    if not isinstance(envelope, dict):
        inbox.log_error(home_dir, f"receive {machine}: queue line in {agent}/{name} "
                                  f"is not an object: {raw[:200]!r}")
        return raw if raw.endswith(b"\n") else raw + b"\n"
    envelope["machine"] = machine
    return (json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def _write_bytes(path: str, payload: bytes) -> None:
    """Append whole lines under the same lock the hook uses (inbox.append_event)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for _attempt in range(3):
        with open(path, "ab") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                try:
                    current = os.fstat(handle.fileno()).st_ino == os.stat(path).st_ino
                except OSError:
                    current = False
                if not current:
                    continue         # the cleaner unlinked it; reopen and write
                handle.write(payload)
                handle.flush()
                return
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
    raise OSError(f"queue file {path} is being replaced; chunk not written")
