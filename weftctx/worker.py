"""The worker side of the queue: rebuild each session's transcript and ingest it.

A host process writes raw envelopes to ``$WEFTCTX_HOME/inbox/<agent>/<session>.jsonl``
(``weftctx.inbox``) and starts this worker. The worker is a virtual host: it
turns each envelope into canonical events (``weftctx.hosts``), replays them as
an OpenAI-style transcript and feeds that transcript to a ``WeftCore``, so a
host that never links the plugin still gets durable memory.

Progress lives in SQLite (``inbox_progress``), markers in ``host_markers``, and
one ``flock`` per agent directory keeps a second worker from tailing the same
queue.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import time
import traceback
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from . import hosts, inbox, remote
from . import plan as plan_module
from .backfill import Backfill
from .config import PluginConfig
from .core import WeftCore
from .index import EmbeddingIndex
from .store import ContextStore

OWN_TOOLS_PREFIX = "mcp__weftctx__"
# A fully processed queue file older than this is removed with its progress row.
INBOX_KEEP_DAYS = 30
# How often the worker looks for such files.
CLEANUP_INTERVAL_SECONDS = 3600.0
# How often a long-lived worker checks whether weftctx was updated under it.
CODE_CHECK_INTERVAL = 60.0


def code_stamp(package_dir: Optional[str] = None) -> str:
    """A cheap fingerprint of the code on disk: sizes and mtimes, no reads.

    A worker compares the stamp it started with against a fresh one; they
    differ as soon as weftctx is reinstalled or updated under a live process.
    """
    root = package_dir or os.path.dirname(os.path.abspath(__file__))
    lines: List[str] = []
    for directory, _dirs, files in os.walk(root):
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(directory, name)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            lines.append(f"{os.path.relpath(path, root)}\t{stat.st_size}\t{stat.st_mtime_ns}")
    digest = hashlib.sha1("\n".join(sorted(lines)).encode("utf-8")).hexdigest()
    return digest[:12]


def truncate(text: Optional[str], limit: Optional[int]) -> str:
    """Cut long tool text in the middle, keeping both ends.

    ``limit`` is the total kept size; 0/None disables the cut.
    """
    text = "" if text is None else str(text)
    limit = int(limit or 0)
    if limit <= 0 or len(text) <= limit:
        return text
    half = limit // 2
    removed = len(text) - 2 * half
    return f"{text[:half]}\n…[{removed} chars cut]…\n{text[-half:]}"


def _shutdown(core: Any) -> None:
    """Stop a core's background pools, waiting for pending embeddings to land."""
    for attr in ("_embed_executor", "_enrichment_executor"):
        executor = getattr(core, attr, None)
        if executor is None:
            continue
        try:
            executor.shutdown(wait=True)
        except Exception:
            pass
    # The pools above have finished: a result that landed just now is still
    # unmerged, and a --once worker would forget it.
    collect = getattr(core, "collect_enrichment", None)
    if callable(collect):
        try:
            collect()
        except Exception:
            pass


def _enrich_if_due(core: Any, force: bool = False) -> None:
    """Ask a core to run the enrichment model when its own triggers say so."""
    method = getattr(core, "enrich_if_due", None)
    if not callable(method):
        return
    try:
        method(force=force)
    except Exception:
        pass


def _set_plan(core: Any, plan: Optional[Dict[str, Any]]) -> None:
    """Hand the session's reduced plan to a core that keeps the goal."""
    method = getattr(core, "set_plan", None)
    if not callable(method):
        return
    try:
        method(plan)
    except Exception:
        pass


def _memory_only(config: Any) -> None:
    capabilities = ["memory"]
    if hasattr(config, "_config"):
        config._config["adapter_capabilities"] = capabilities
    elif isinstance(config, dict):
        config["adapter_capabilities"] = capabilities
    else:
        setattr(config, "adapter_capabilities", capabilities)


class Worker:
    """Tails every agent's inbox and records the events into memory."""

    def __init__(self, home: Optional[str] = None, agents: Optional[List[str]] = None,
                 db_path: Optional[str] = None, config: Any = None,
                 engine_factory: Optional[Callable[[str], Any]] = None,
                 max_sessions: int = 4):
        self.home = home or inbox.home()
        self.agents = list(agents) if agents else None
        if config is None:
            config = PluginConfig({"adapter_capabilities": ["memory"]})
        else:
            _memory_only(config)
        self.config = config
        self.laptop = remote.is_laptop(self.config)
        # Who holds a queue, and with which code: a worker started before an
        # update must hand the queue over to the new code (see `outdated`).
        self.code = code_stamp()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._last_code_check = time.monotonic()
        self._outdated = False
        if self.laptop:
            # The laptop has no memory of its own (§20): its queue is sent to
            # the server by `weftctx push`, so a worker here must not create a
            # database, lock a queue or ingest anything.
            self.db_path: Any = None
            self.store: Any = None
            self.engine_factory: Any = None
            self.max_sessions = 1
            self._states = OrderedDict()
            self._held_locks = {}
            self._backfill = None
            self._last_cleanup = 0.0
            return
        self.db_path = db_path or os.path.join(self.home, "db", "plugin.db")
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.store = ContextStore(self.db_path, embedding_dim=self.config.get("embedding_dim") or 1024)
        self.engine_factory = engine_factory or (
            lambda agent: WeftCore(self.db_path, self.config, agent=agent))
        self.max_sessions = max(1, int(max_sessions))
        self._states: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._held_locks: Dict[str, Any] = {}
        # Embeddings the cores could not compute (service down) are filled by an
        # idle loop; the object is created on first use.
        self._backfill: Optional[Backfill] = None
        self._last_cleanup = 0.0

    # --- locking -----------------------------------------------------------

    def _try_lock(self, agent: str):
        path = inbox.worker_lock_path(self.home, agent)
        handle = None
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            handle = open(path, "a", encoding="utf-8")
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if handle is not None:
                handle.close()
            return None
        # A failed note must not cost the lock: it stays held either way.
        self._write_lock_note(handle)
        return handle

    def _write_lock_note(self, handle) -> None:
        """Say who holds this queue and with which code (read by `doctor`)."""
        try:
            note = json.dumps({"pid": os.getpid(), "started_at": self.started_at,
                               "code": self.code})
            handle.seek(0)
            handle.truncate()
            handle.write(note + "\n")
            handle.flush()
        except Exception:
            pass

    @staticmethod
    def _unlock(handle) -> None:
        # Erase the note first: a worker that writes none (an older version)
        # may take the lock next, and doctor must not credit it with this one.
        try:
            handle.seek(0)
            handle.truncate()
            handle.flush()
        except Exception:
            pass
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            handle.close()
        except Exception:
            pass

    def _release_locks(self) -> None:
        for handle in list(self._held_locks.values()):
            self._unlock(handle)
        self._held_locks.clear()

    # --- code change -------------------------------------------------------

    def outdated(self) -> bool:
        """True once the code on disk differs from the code this worker runs.

        Sticky and checked at most every ``CODE_CHECK_INTERVAL`` seconds; never
        raises (an unreadable code stamp means we cannot tell, not outdated).
        """
        if self._outdated:
            return True
        now = time.monotonic()
        if now - self._last_code_check < CODE_CHECK_INTERVAL:
            return False
        self._last_code_check = now
        try:
            current = code_stamp()
        except Exception:
            return False
        if current != self.code:
            self._outdated = True
            self._log(f"weftctx обновлён: обработчик pid {os.getpid()} "
                      f"(запущен {self.started_at}) отдаёт очередь "
                      f"обработчику с новым кодом")
        return self._outdated

    # --- passes ------------------------------------------------------------

    def _agents(self) -> List[str]:
        if self.agents is not None:
            return self.agents
        root = os.path.join(self.home, "inbox")
        try:
            return sorted(entry.name for entry in os.scandir(root) if entry.is_dir())
        except FileNotFoundError:
            return []

    def _queue_files(self, agent: str) -> List[str]:
        directory = os.path.join(self.home, "inbox", inbox.safe_name(agent))
        try:
            names = sorted(name for name in os.listdir(directory) if name.endswith(".jsonl"))
        except FileNotFoundError:
            return []
        return [os.path.join(directory, name) for name in names]

    def run_once(self) -> Dict[str, Any]:
        if self.laptop:
            # Nothing to record here: the queue belongs to the server (§20).
            return {"files": 0, "lines": 0, "skipped_agents": [], "errors": 0}
        stats = {"files": 0, "lines": 0, "skipped_agents": [], "errors": 0}
        for agent in self._agents():
            handle = self._try_lock(agent)
            if handle is None:
                stats["skipped_agents"].append(agent)
                continue
            try:
                self._pass(agent, stats)
            finally:
                self._unlock(handle)
        return stats

    def run_forever(self, stop_event, interval: float = 2.0) -> None:
        if self.laptop:
            while not stop_event.is_set():
                stop_event.wait(interval)
            return
        while not stop_event.is_set():
            if self.outdated():
                # An update landed under this process: the queue must be
                # recorded by the new code, and the next hook starts a fresh
                # `worker --once`. Cached states are dropped by `close`.
                self._release_locks()
                return
            # Process the agents whose lock we hold; keep trying the others.
            for agent in self._agents():
                if agent not in self._held_locks:
                    handle = self._try_lock(agent)
                    if handle is not None:
                        self._held_locks[agent] = handle
            stats = {"files": 0, "lines": 0, "skipped_agents": [], "errors": 0}
            for agent in list(self._held_locks):
                try:
                    self._pass(agent, stats)
                except Exception:
                    self._log(f"agent={agent} pass failed:\n{traceback.format_exc()}")
            # An idle loop is the only chance to compute the vectors a failed
            # or switched-off embedding service left out.
            if not stats["lines"]:
                self._backfill_step()
            self._maybe_cleanup_inbox()
            stop_event.wait(interval)

    def _backfill_step(self) -> None:
        """One backfill step; never raises out of the loop."""
        try:
            if self._backfill is None:
                self._backfill = Backfill(EmbeddingIndex(self.db_path, self.config), self.config)
            self._backfill.step()
        except Exception:
            self._log(f"embedding backfill step failed:\n{traceback.format_exc()}")

    # --- queue cleanup -----------------------------------------------------

    def _maybe_cleanup_inbox(self) -> None:
        now = time.time()
        if self._last_cleanup and now - self._last_cleanup < CLEANUP_INTERVAL_SECONDS:
            return
        self._last_cleanup = now
        try:
            self._cleanup_inbox(list(self._held_locks))
        except Exception:
            self._log(f"queue cleanup failed:\n{traceback.format_exc()}")

    def _cleanup_inbox(self, agents: Optional[List[str]] = None) -> List[str]:
        """Remove queue files nobody will read again; return their progress keys.

        A file goes only when all three hold: its progress cursor reached the
        end, its mtime is older than ``INBOX_KEEP_DAYS``, and this worker keeps
        no cached state for it. Logs, lock files and unfinished queues stay.
        """
        now = time.time()
        cutoff = INBOX_KEEP_DAYS * 86400
        removed: List[str] = []
        for agent in (self._agents() if agents is None else agents):
            for path in self._queue_files(agent):
                key = self._state_key(agent, path)
                if key in self._states:
                    continue
                try:
                    stat = os.stat(path)
                except OSError:
                    continue
                if now - stat.st_mtime < cutoff:
                    continue
                if self.store.get_inbox_progress(key)["byte_offset"] != stat.st_size:
                    continue
                if not self._unlink_queue_file(path, stat.st_size):
                    continue
                self.store.delete_inbox_progress(key)
                removed.append(key)
        return removed

    @staticmethod
    def _unlink_queue_file(path: str, size: int) -> bool:
        """Delete a processed queue file under its lock; False if it changed."""
        try:
            handle = open(path, "r+", encoding="utf-8")
        except OSError:
            return False
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                # The hook may have appended between our stat and this lock.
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

    def _pass(self, agent: str, stats: Dict[str, Any]) -> None:
        for path in self._queue_files(agent):
            stats["files"] += 1
            try:
                stats["lines"] += self._process_file(agent, path)
            except Exception:
                stats["errors"] += 1
                self._log(f"agent={agent} file={path} failed, progress not advanced:\n"
                          f"{traceback.format_exc()}")
                self._drop_state(self._state_key(agent, path))

    @staticmethod
    def _state_key(agent: str, path: str) -> str:
        return f"{agent}/{os.path.basename(path)}"

    def _process_file(self, agent: str, path: str) -> int:
        key = self._state_key(agent, path)
        host = hosts.get(agent)
        if host is None:
            # No module for this host (yet): leave its queue untouched.
            self._log(f"unknown agent {agent!r}: {path} left in the queue")
            return 0
        try:
            size = os.path.getsize(path)
        except OSError:
            return 0
        stored = self.store.get_inbox_progress(key)
        state = self._states.get(key)
        if state is not None and (state["offset"] != stored["byte_offset"] or state["offset"] > size):
            self._drop_state(key)
            state = None
        if state is None:
            if stored["byte_offset"] == size:
                return 0
            # Nothing of this file is cached: rebuild from byte 0. A resumed
            # core replays the conversation and skips events already stored.
            state = {"core": self.engine_factory(agent), "transcript": [], "flushed_len": 0,
                     "offset": 0, "lines_done": 0, "started": False, "cwd": None,
                     "session_key": None, "plan": None, "machine": None}
            self._states[key] = state
            self._trim_states()
        else:
            self._states.move_to_end(key)
        with open(path, "rb") as handle:
            handle.seek(state["offset"])
            data = handle.read()
        complete = data.split(b"\n")[:-1]  # an unterminated last line stays queued
        for raw in complete:
            state["lines_done"] += 1
            self._apply_line(state, agent, path, raw, host)
        self._flush(state)
        state["offset"] += sum(len(raw) + 1 for raw in complete)
        # SPEC-WEFTCTX-14 (REQ-14-16): an idle poll (no new complete line)
        # must not rewrite the same offset/lines_done with a fresh updated_at
        # on every 2 s cycle -- that write is real contention on the one
        # writer. Queue-maintenance semantics (offset, lines_done, delete on
        # file removal) are unchanged.
        if (state["offset"] != stored["byte_offset"]
                or state["lines_done"] != stored["lines_done"]):
            self.store.set_inbox_progress(key, state["offset"], state["lines_done"])
        return len(complete)

    # --- events ------------------------------------------------------------

    def _apply_line(self, state: Dict[str, Any], agent: str, path: str, raw: bytes, host) -> None:
        try:
            envelope = json.loads(raw.decode("utf-8"))
        except Exception as error:
            self._log(f"bad queue line in {path}: {error!r} {raw[:200]!r}")
            return
        if not isinstance(envelope, dict) or "event" not in envelope or "payload" not in envelope:
            self._log(f"bad queue envelope in {path}: {raw[:200]!r}")
            return
        machine = envelope.get("machine")
        if isinstance(machine, str) and machine.strip():
            state["machine"] = machine.strip()
        payload = envelope["payload"]
        ts = envelope.get("ts") or ""
        try:
            session_id = host.session_id(payload)
        except Exception:
            session_id = None
        stem = os.path.splitext(os.path.basename(path))[0]
        session_key = f"{agent}:{session_id}" if session_id else f"{agent}:{stem}"
        try:
            events = host.to_events(envelope["event"], payload)
        except Exception:
            # A payload the host module cannot read must not block the queue.
            self._log(f"cannot read queue line in {path}: {raw[:200]!r}\n{traceback.format_exc()}")
            return
        for event in events:
            self._apply_event(state, agent, event, ts, session_key)

    def _apply_event(self, state: Dict[str, Any], agent: str, event: Dict[str, Any],
                     ts: str, session_key: str) -> None:
        if self.config.get("capture_subagents") == "summary" and event.get("subagent"):
            return
        kind = event.get("kind")
        cwd = event.get("cwd")
        was_started = state["started"]
        if not was_started:
            host_meta = event.get("host_meta") if kind == "session_start" else None
            machine = state.get("machine")
            if machine:
                # Which computer this session ran on (§20); the search label
                # and the brief show it as `agent@machine`.
                host_meta = dict(host_meta) if isinstance(host_meta, dict) else {}
                host_meta["machine"] = machine
            state["core"].on_session_start(
                session_key, agent=agent,
                cwd=cwd if isinstance(cwd, str) and cwd else None,
                host_meta=host_meta)
            state["started"] = True
            state["session_key"] = session_key
        if isinstance(cwd, str) and cwd:
            state["cwd"] = cwd

        if kind == "user_message":
            self._flush(state)
            state["transcript"].append(self._stamped(
                {"role": "user", "content": event.get("text") or ""}, ts))
        elif kind == "tool":
            self._add_tool(state, event, ts)
        elif kind == "assistant_message":
            if event.get("from_transcript") and not self.config.get("capture_transcript_text"):
                return
            state["transcript"].append(self._stamped(
                {"role": "assistant", "content": event.get("text") or ""}, ts))
        elif kind == "session_start":
            if was_started:
                self.store.set_session_status(session_key, "active")
            self.store.add_host_marker(session_key, "session_start", ts,
                                       {"source": event.get("source")})
        elif kind == "compaction":
            self._flush(state)
            payload = {"phase": event.get("phase"), "trigger": event.get("trigger")}
            if event.get("summary"):
                payload["summary"] = event["summary"]
            self.store.add_host_marker(session_key, "compaction", ts, payload)
            if event.get("phase") == "pre":
                # A compaction is about to drop what the enricher would read.
                _enrich_if_due(state["core"], force=True)
        elif kind == "session_end":
            self._flush(state)
            self.store.add_host_marker(session_key, "session_end", ts,
                                       {"reason": event.get("reason")})
            self.store.set_session_status(session_key, "paused")
        elif kind == "plan_update":
            self._flush(state)
            state["plan"] = plan_module.apply(state["plan"], event.get("plan"))
            self.store.add_host_marker(session_key, "plan_update", ts,
                                       {"plan": event.get("plan")})
            _set_plan(state["core"], state["plan"])

    def _add_tool(self, state: Dict[str, Any], event: Dict[str, Any], ts: str) -> None:
        name = str(event.get("name") or "")
        if name.startswith(OWN_TOOLS_PREFIX):
            return
        tool_use_id = event.get("tool_use_id")
        tid = str(tool_use_id) if tool_use_id else (
            "tool_" + hashlib.sha1((str(ts) + name).encode("utf-8")).hexdigest()[:16])
        arguments = self._arguments(event.get("input"))
        output = event.get("output")
        output = "" if output is None else str(output)
        content = ("[error] " if event.get("error") else "") + self._truncate(output)
        state["transcript"].append(self._stamped({"role": "assistant", "content": "", "tool_calls": [
            {"id": tid, "type": "function",
             "function": {"name": name, "arguments": arguments}}]}, ts))
        state["transcript"].append(self._stamped({"role": "tool", "tool_call_id": tid, "name": name,
                                                  "content": content}, ts))

    def _arguments(self, value: Any) -> str:
        """Tool arguments as JSON text the parser can always read.

        A host may hand over a non-JSON string (a raw patch); a long input is
        cut in the middle. Cutting the JSON text itself left it unreadable and
        the session's whole queue file stuck on that line, so the cut text is
        wrapped in a small JSON object instead.
        """
        if isinstance(value, str):
            try:
                json.loads(value)
                text = value
            except ValueError:
                text = json.dumps({"input": value}, ensure_ascii=False)
        else:
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        limit = int(self.config.get("capture_max_tool_output_chars") or 0)
        if limit > 0 and len(text) > limit:
            text = json.dumps({"truncated": self._truncate(text)}, ensure_ascii=False)
        return text

    @staticmethod
    def _stamped(message: Dict[str, Any], ts: str) -> Dict[str, Any]:
        """Keep the host event's own time on the message it became.

        A turn is ingested at Stop, so without this every event would carry
        the end-of-turn time; imported history would carry today's date.
        """
        if isinstance(ts, str) and ts:
            message["_weftctx_ts"] = ts
        return message

    def _truncate(self, text: str) -> str:
        return truncate(text, self.config.get("capture_max_tool_output_chars"))

    def _flush(self, state: Dict[str, Any]) -> None:
        if len(state["transcript"]) <= state["flushed_len"]:
            return
        state["core"].ingest_turn(copy.deepcopy(state["transcript"]))
        state["flushed_len"] = len(state["transcript"])
        _enrich_if_due(state["core"])

    # --- lifecycle ---------------------------------------------------------

    def _drop_state(self, key: str) -> None:
        state = self._states.pop(key, None)
        if state is not None:
            _shutdown(state["core"])

    def _trim_states(self) -> None:
        while len(self._states) > self.max_sessions:
            _, state = self._states.popitem(last=False)
            _shutdown(state["core"])

    def _log(self, message: str) -> None:
        try:
            path = os.path.join(self.home, "logs", "worker.log")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(f"{datetime.now(timezone.utc).isoformat()} {message}\n")
        except Exception:
            pass

    def close(self) -> None:
        for key in list(self._states):
            self._drop_state(key)
        self._release_locks()
