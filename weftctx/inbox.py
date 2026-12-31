"""The hook side of the queue: append one raw event, never fail the host.

A host runs `weftctx hook <agent> <event>` on every event with its payload on
stdin. This module only appends an envelope to
``$WEFTCTX_HOME/inbox/<agent>/<session>.jsonl`` (and, at the end of a turn or
before compaction, starts the worker). It imports nothing heavy: the hook has
to stay fast and must work even when the database or the config is broken.
"""
from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import subprocess
import sys
import threading
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from . import hosts, strings

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
_ENVELOPE_LIMIT = 200_000
# A brief is built in a thread so a slow database never blocks the agent's
# SessionStart; the host gets its text only when it arrives in time.
BRIEF_TIMEOUT = 5.0
# The brief of a laptop comes over SSH, and the host waits for this hook: one
# round trip with a hard limit, then the short offline line instead (§20). The
# line is rendered in the configured prompt language (SPEC-WEFTCTX-11 §5.5) by
# _offline_brief() below.
REMOTE_BRIEF_TIMEOUT = 4.0
# Laptop mode is one setting read straight from config.yaml: the hook must not
# import yaml or the config module just to learn whether this machine keeps the
# memory itself. Cached per process (a hook process handles one event anyway).
_REMOTE_SETTINGS: Dict[str, Dict[str, Any]] = {}
_log = logging.getLogger(__name__)


def home() -> str:
    return os.environ.get("WEFTCTX_HOME") or os.path.expanduser("~/.weftctx")


def safe_name(session_id: Optional[str]) -> str:
    name = _UNSAFE.sub("_", session_id or "")[:200]
    return name or "_nosession"


def inbox_path(home_dir: str, agent: str, session_id: Optional[str]) -> str:
    return os.path.join(home_dir, "inbox", safe_name(agent), safe_name(session_id) + ".jsonl")


def worker_lock_path(home_dir: str, agent: str) -> str:
    return os.path.join(home_dir, "inbox", safe_name(agent), ".worker.lock")


def _envelope(agent: str, event: str, payload: Any) -> Dict[str, Any]:
    return {"v": 1, "ts": datetime.now(timezone.utc).isoformat(), "agent": agent,
            "event": event, "payload": payload}


def _dump(envelope: Dict[str, Any]) -> str:
    return json.dumps(envelope, ensure_ascii=False, separators=(",", ":"))


def _still_current(handle, path: str) -> bool:
    """True when the open handle still points at the file at ``path``."""
    try:
        return (os.fstat(handle.fileno()).st_ino == os.stat(path).st_ino)
    except OSError:
        return False


def append_event(home_dir: str, agent: str, event: str, payload: Any,
                 session_id: Optional[str]) -> str:
    path = inbox_path(home_dir, agent, session_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = _dump(_envelope(agent, event, payload)) + "\n"
    # The queue cleaner may unlink a fully processed file while this process
    # holds it open; writing into the unlinked inode would lose the event.
    # Re-check the identity under the lock and reopen when the file moved on.
    for _attempt in range(3):
        with open(path, "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                if not _still_current(f, path):
                    continue  # the `with` closes and unlocks on the way out
                f.write(line)
                f.flush()
                return path
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    raise OSError(f"queue file {path} is being replaced; event not written")


def log_error(home_dir: str, message: str) -> bool:
    """Append ``message`` to ``<home>/logs/hooks.log``; False when that failed too."""
    try:
        path = os.path.join(home_dir, "logs", "hooks.log")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")
        return True
    except Exception:
        return False


def worker_running(home_dir: str, agent: str) -> bool:
    path = worker_lock_path(home_dir, agent)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        handle = open(path, "a", encoding="utf-8")
    except Exception:
        return False
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        except Exception:
            return False
        fcntl.flock(handle, fcntl.LOCK_UN)
        return False
    finally:
        handle.close()


def _remote_values(path: str) -> Dict[str, Any]:
    """The ``remote`` group of this config.yaml, read by a tiny line scan.

    A tiny line scan, not a YAML parser: a hook must stay fast, and the only
    thing it needs is which server to talk to. Both shapes ``setup`` writes and
    a hand-written block map are understood; ``ssh_options`` may be a scalar or
    a block list (the items are joined, which is exactly what ``ssh_argv``
    wants).
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return {}
    values: Dict[str, Any] = {}
    in_remote = False
    last_key = ""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        stripped = line.strip()
        if stripped.startswith("remote:"):
            tail = stripped[len("remote:"):].strip()
            if tail.startswith("{"):
                for match in re.finditer(r"([A-Za-z_]+)\s*:\s*([^,}]+)", tail):
                    values[match.group(1)] = match.group(2).strip().strip("\"'").strip()
                return values
            in_remote = True
            continue
        if not raw[:1].isspace():
            in_remote = False
            continue
        if not in_remote:
            continue
        if last_key and stripped.startswith("- "):
            item = stripped[2:].strip().strip("\"'").strip()
            values[last_key] = f"{values.get(last_key) or ''} {item}".strip()
            continue
        name, _, value = stripped.partition(":")
        last_key = name.strip()
        values[last_key] = value.strip().strip("\"'").strip()
    return values


def remote_settings(home_dir: str) -> Dict[str, Any]:
    """``remote.*`` of this data folder; cached per process (one hook, one event)."""
    key = os.path.abspath(home_dir)
    if key not in _REMOTE_SETTINGS:
        _REMOTE_SETTINGS[key] = _remote_values(os.path.join(key, "config.yaml"))
    return _REMOTE_SETTINGS[key]


def laptop_mode(home_dir: str) -> bool:
    """True when this machine sends its queue to a server (``remote.ssh`` set)."""
    return bool(remote_settings(home_dir).get("ssh"))


def _remote_config(home_dir: str) -> Optional[Dict[str, Any]]:
    """A config-shaped dict for ``remote.run_remote``; None when there is no server."""
    values = remote_settings(home_dir)
    target = str(values.get("ssh") or "").strip()
    if not target:
        return None
    config: Dict[str, Any] = {"remote_ssh": target}
    for field, key in (("remote_machine", "machine"), ("remote_command", "command"),
                       ("remote_ssh_options", "ssh_options")):
        value = values.get(key)
        if value:
            config[field] = value
    return config


def spawn_worker(home_dir: str, agent: str) -> None:
    env = dict(os.environ, WEFTCTX_HOME=home_dir)
    if laptop_mode(home_dir):
        # The laptop has no memory of its own: the flush events send the queue
        # to the server instead of recording it here (§20).
        argv = [sys.executable, "-m", "weftctx.cli", "push"]
    else:
        argv = [sys.executable, "-m", "weftctx.cli", "worker", "--once", "--agent", agent]
    subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True, close_fds=True, env=env)


def _log_failure(home_dir: str, agent: str, event: str, payload: Any,
                 error: BaseException) -> None:
    try:
        dump = _dump(_envelope(agent, event, payload))
    except Exception:
        dump = repr(payload)
    message = f"agent={agent} event={event} failed: {error!r}\n{dump[:_ENVELOPE_LIMIT]}"
    if not log_error(home_dir, message):
        try:
            sys.stderr.write(f"weftctx hook: {agent}/{event} lost and {home_dir}/logs is unwritable\n")
        except Exception:
            pass


def _brief_config(home_dir: str) -> Any:
    """The config the brief reads; defaults when the real one cannot be built."""
    from . import config  # lazy: a write hook must not import yaml

    try:
        return config.PluginConfig()
    except Exception as error:
        log_error(home_dir, f"config unreadable, brief uses defaults: {error!r}")
        return config.DEFAULT_CONFIG


def _prompt_lang(home_dir: str) -> str:
    """The prompt language of this config.yaml, read by a tiny line scan.

    The hook path stays stdlib-only (no yaml, no config module — the same
    rule as ``remote_settings``), so the value is scanned, not parsed: the
    ``prompts.language`` group (block or flow style) and the flat legacy name
    are understood. Missing or unreadable → the default ``en``; an unknown
    value → ``en`` plus a warning, same as the main path (``strings``/
    ``PluginConfig``). Environment overrides are not seen here — the hook
    reads config.yaml directly, exactly like ``laptop_mode`` does.
    """
    try:
        with open(os.path.join(home_dir, "config.yaml"), "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError:
        return strings.DEFAULT_LANG
    value = ""
    in_prompts = False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if not raw[:1].isspace():
            in_prompts = False
            if stripped.startswith("prompts:"):
                tail = stripped[len("prompts:"):].strip()
                if tail.startswith("{"):
                    match = re.search(r"language\s*:\s*([^,}]+)", tail)
                    if match:
                        value = match.group(1).strip().strip("\"'")
                else:
                    in_prompts = True
            elif stripped.startswith("prompt_language:"):
                value = stripped[len("prompt_language:"):].strip().strip("\"'")
            continue
        if in_prompts and stripped.startswith("language:"):
            value = stripped[len("language:"):].strip().strip("\"'")
    if value and value not in strings.LANGUAGES:
        _log.warning("prompt_language: unknown value, using 'en'")
    return value if value in strings.LANGUAGES else strings.DEFAULT_LANG


def _offline_brief(home_dir: str) -> str:
    """The offline line in the configured prompt language (default ``en``)."""
    return strings.t("inbox.offline_brief", _prompt_lang(home_dir))


def _brief_text(host: Any, agent: str, event: str, payload: Dict[str, Any],
                home_dir: str) -> Optional[str]:
    """The brief this event asks for, or None; may raise (the caller logs it)."""
    request: Any = getattr(host, "brief_request", None)
    if not callable(request):
        return None
    source = request(event, payload)
    if not source:
        return None
    from . import brief  # lazy: the write hooks never read the database

    config = _brief_config(home_dir)
    session_id = host.session_id(payload)
    cwd = payload.get("cwd") if isinstance(payload.get("cwd"), str) else None
    return brief.build(home_dir, agent, session_id, str(source), cwd, config)


def _print_brief(host: Any, agent: str, event: str, payload: Dict[str, Any],
                 home_dir: str) -> None:
    """Print this host's session brief; never raises, never blocks for long."""
    try:
        request: Any = getattr(host, "brief_request", None)
        output: Any = getattr(host, "brief_output", None)
        if not callable(request) or not callable(output):
            return
        if not request(event, payload):
            return
        result: Dict[str, Any] = {}

        def work() -> None:
            try:
                result["text"] = _brief_text(host, agent, event, payload, home_dir)
            except Exception as error:
                result["error"] = error

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        thread.join(BRIEF_TIMEOUT)
        if thread.is_alive():
            log_error(home_dir, f"agent={agent} event={event} brief skipped: "
                                f"over {BRIEF_TIMEOUT}s")
            return
        if "error" in result:
            log_error(home_dir, f"agent={agent} event={event} brief failed: {result['error']!r}")
            return
        text = result.get("text")
        if not text:
            return
        sys.stdout.write(output(event, text) + "\n")
        sys.stdout.flush()
    except Exception as error:
        log_error(home_dir, f"agent={agent} event={event} brief failed: {error!r}")


def _print_remote_brief(host: Any, agent: str, event: str, payload: Dict[str, Any],
                        home_dir: str) -> None:
    """Ask the server for the brief and print exactly what it prints (§20).

    One SSH round with a hard limit, because the host waits for this hook. When
    the server does not answer, the agent still gets one short line in the
    host's own output format: the memory is elsewhere and the events are kept.
    """
    output: Any = getattr(host, "brief_output", None)
    if not callable(output):
        return
    answer = ""
    answered = False
    config = _remote_config(home_dir)
    if config is not None:
        from . import remote  # stdlib-only: the hook path must stay small

        try:
            request = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            request = "{}"
        code, raw, stderr = remote.run_remote(
            config, ("hook-output", agent, event), request.encode("utf-8"),
            REMOTE_BRIEF_TIMEOUT)
        if code == 0:
            answered = True
            answer = raw.decode("utf-8", errors="replace").strip()
        else:
            first = next((line.strip() for line in stderr.splitlines() if line.strip()), "")
            log_error(home_dir, f"agent={agent} event={event} server brief failed: "
                                f"ssh code {code}{': ' + first[:200] if first else ''}")
    if not answered:
        # The server never answered: one short line instead of the brief. A
        # server that answered with nothing is a real "no previous sessions".
        answer = str(output(event, _offline_brief(home_dir)))
    try:
        if answer:
            sys.stdout.write(answer + "\n")
            sys.stdout.flush()
    except Exception as error:
        log_error(home_dir, f"agent={agent} event={event} brief failed: {error!r}")


def hook_output(agent: str, event: str, raw_input: str,
                home_dir: Optional[str] = None) -> int:
    """Print the host output this event would print here; queue nothing (§20).

    This is the server side of the laptop's brief: it reads the same payload,
    builds the brief from the one database and prints it in the host's format.
    Always exits 0 — a failed brief must not break the laptop's hook.
    """
    home_dir = home_dir or home()
    try:
        payload = json.loads(raw_input)
        if not isinstance(payload, dict):
            return 0
        host = hosts.get(agent)
        if host is None:
            log_error(home_dir, f"hook-output {agent}/{event}: unknown agent")
            return 0
        output = getattr(host, "brief_output", None)
        if not callable(output):
            return 0
        text = _brief_text(host, agent, event, payload, home_dir)
        if text:
            sys.stdout.write(output(event, text) + "\n")
            sys.stdout.flush()
    except Exception as error:
        log_error(home_dir, f"hook-output {agent}/{event} failed: {error!r}")
    return 0


def hook_main(agent: str, event: str, raw_input: str, home_dir: Optional[str] = None) -> int:
    """Queue one host event. Always returns 0; only a SessionStart may print."""
    home_dir = home_dir or home()
    try:
        payload = json.loads(raw_input)
    except Exception as error:
        log_error(home_dir, f"agent={agent} event={event} bad JSON: {error!r}\n"
                            f"{raw_input[:2000]}")
        return 0
    if not isinstance(payload, dict):
        log_error(home_dir, f"agent={agent} event={event} payload is "
                            f"{type(payload).__name__}, not an object\n{raw_input[:2000]}")
        return 0
    try:
        host = hosts.get(agent)
    except Exception:
        host = None
    if host is None:
        log_error(home_dir, f"agent={agent} event={event} unknown agent, event dropped")
        return 0
    pre_tool = getattr(host, "pre_tool_output", None)
    if callable(pre_tool):
        try:
            answer = pre_tool(event, payload)
        except Exception as error:
            log_error(home_dir, f"agent={agent} event={event} pre_tool_output failed: {error!r}")
            answer = None
        if isinstance(answer, str) and answer:
            sys.stdout.write(answer + "\n")
            sys.stdout.flush()
            return 0
    enrich = getattr(host, "enrich", None)
    if callable(enrich):
        try:
            enriched = enrich(event, payload)
            if isinstance(enriched, dict):
                payload = enriched
        except Exception as error:
            # The payload as the host sent it is still worth queueing.
            log_error(home_dir, f"agent={agent} event={event} enrich failed: {error!r}")
    try:
        session = host.session_id(payload)
        append_event(home_dir, agent, event, payload, session)
        if event in host.FLUSH_EVENTS and not worker_running(home_dir, agent):
            spawn_worker(home_dir, agent)
    except Exception as error:
        _log_failure(home_dir, agent, event, payload, error)
    # Also when queueing failed: the brief is what the agent reads instead of
    # an empty context, and the queue is repaired by the next worker pass.
    # A laptop queues here and asks the server for the brief itself (§20).
    request = getattr(host, "brief_request", None)
    wants_brief = callable(request) and bool(request(event, payload))
    if wants_brief and laptop_mode(home_dir):
        _print_remote_brief(host, agent, event, payload, home_dir)
    else:
        _print_brief(host, agent, event, payload, home_dir)
    return 0
