"""One circuit breaker for the three HTTP services, shared between processes.

WeftCtx is designed to run with embeddings, a reranker and an internal LLM. Without them the engine still works — in
a LIMITED mode: keyword-only search, briefs without decisions — but every call
to a dead endpoint costs the agent time, because a hung connect waits for the
whole read timeout. Three failures in a row are therefore treated as "the
service is down": the breaker opens for COOLDOWN_SECONDS, then allows exactly
one trial call (half-open).

The state lives in a small JSON file next to the database, so the Hermes
plugin, the queue worker and one MCP server per agent all see the same
verdicts. Read-modify-write happens under `fcntl.flock` on a sibling lock file;
the write is a temp file plus `os.replace`, so a reader never sees a
half-written file. Health bookkeeping must never break a search, so nothing in
this module raises: a corrupt or unwritable file degrades to in-memory state.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import tempfile
import threading
import time
import requests
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows: atomic replace, no inter-process lock
    fcntl = None

try:
    from .config import cfg_value
except ImportError:  # imported as a top-level module
    from config import cfg_value

logger = logging.getLogger(__name__)

FAILURE_THRESHOLD = 3
COOLDOWN_SECONDS = 60
CONNECT_TIMEOUT = 3.0
# A healthy service rewrites its "last answered" time at most this often.
OK_REFRESH_SECONDS = 300

STATE_FILE_NAME = "service_health.json"

# A 4xx about the request itself: the service is up and said "not this input"
# (NVIDIA's content-safety filter answers 422, a too-long text 413, a malformed
# one 400). That is not an outage, so it never counts towards the breaker.
INPUT_REJECTION_STATUSES = frozenset({400, 413, 422})

# SPEC-WEFTCTX-04 REQ-083-11: the service is up but cannot serve this request
# right now — waiting for the answer timed out (408), the model is busy (409,
# "cannot start work while unload is pending") or it failed inside (500 — the
# local reranker answers its GPU out-of-memory with exactly that). Unlike an
# input rejection this says nothing about the text: the part is split and
# retried, and never remembered as rejected.
CAPACITY_STATUSES = frozenset({408, 409, 500})

# What a user loses while the service is down; the warning says it plainly.
_SERVICE_TEXT = {
    "embedding": ("Embedding service", "Search falls back to keywords."),
    "reranker": ("Reranker", "Ranking falls back to the engine's own order."),
    "enrichment": ("Enrichment service", "Briefs keep their previous signals."),
}

# Which services a config does not have at all (LIMITED mode).
_MISSING_TEXT = {
    "embedding": "embedding (keyword search only)",
    "reranker": "reranker (coarse ranking)",
    "enrichment": "enrichment (no decisions in briefs)",
}


def is_input_rejection(error: BaseException) -> bool:
    """True when the service answered with a 4xx about this particular input."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return isinstance(status, int) and status in INPUT_REJECTION_STATUSES


def is_capacity_error(error: BaseException) -> bool:
    """True when the service could not serve this request because of capacity.

    A transport timeout arrives without an answer — `requests.post` raises it
    before any response exists, so `error.response` is None. The HTTP statuses
    say "not now, not at this size"; body markers are not consulted (the real
    client never sees the body — `raise_for_status` carries status and URL
    only).
    """
    if isinstance(error, requests.exceptions.Timeout):
        return getattr(error, "response", None) is None
    status = getattr(getattr(error, "response", None), "status_code", None)
    return isinstance(status, int) and status in CAPACITY_STATUSES


def _now() -> float:
    """Indirection so tests can move the clock without touching `time` globally."""
    return time.time()


def _key(service: str, endpoint: str) -> str:
    return f"{service}|{endpoint}"


def _entry() -> Dict[str, Any]:
    return {"failures": 0, "open_until": 0.0, "last_error": "",
            "last_error_at": 0.0, "last_ok_at": 0.0}


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


class ServiceHealth:
    """Failure counter + breaker per (service, endpoint), shared through a file."""

    def __init__(self, state_path: Optional[str]):
        self.state_path = state_path or None
        self._lock = threading.RLock()
        self._state: Dict[str, Dict[str, Any]] = {}
        self._mtime: Optional[Tuple[int, int]] = None
        # Half-open trials this process opened: while one is in flight a second
        # caller is refused, so a dead service costs one probe, not a stampede.
        self._trials: Dict[str, float] = {}
        self._logged_errors: Set[str] = set()

    # --- public API --------------------------------------------------------

    def allow(self, service: str, endpoint: str) -> bool:
        """True when a call may go out. False while open; one trial after cooldown."""
        try:
            key = _key(service, endpoint)
            with self._lock:
                self._refresh_locked()
                entry = self._state.get(key)
                if not isinstance(entry, dict):
                    return True
                now = _now()
                open_until = _as_float(entry.get("open_until"))
                if open_until > now:
                    return False
                if not open_until:
                    self._trials.pop(key, None)
                    return True
                started = self._trials.get(key)
                if started is not None and now - started < COOLDOWN_SECONDS:
                    return False
                self._trials[key] = now
                return True
        except Exception as exc:  # never break a search over bookkeeping
            logger.debug("Service health allow() failed: %r", exc)
            return True

    def is_open(self, service: str, endpoint: str) -> bool:
        """True while the breaker holds this service down. Read-only.

        Unlike `allow()` this never opens a half-open trial, so a background
        job can ask "is the service down?" every few seconds without spending
        the single probe that a real caller needs.
        """
        try:
            key = _key(service, endpoint)
            with self._lock:
                self._refresh_locked()
                entry = self._state.get(key)
                if not isinstance(entry, dict):
                    return False
                return _as_float(entry.get("open_until")) > _now()
        except Exception as exc:
            logger.debug("Service health is_open() failed: %r", exc)
            return False

    def last_failure_at(self, service: str, endpoint: str) -> float:
        """When this service last failed, 0.0 when it never did. Read-only."""
        try:
            with self._lock:
                self._refresh_locked()
                entry = self._state.get(_key(service, endpoint))
                if not isinstance(entry, dict):
                    return 0.0
                return _as_float(entry.get("last_error_at"))
        except Exception as exc:
            logger.debug("Service health last_failure_at() failed: %r", exc)
            return 0.0

    def success(self, service: str, endpoint: str) -> None:
        """The service answered: close the breaker and reset the counter."""
        key = _key(service, endpoint)
        now = _now()

        def update(entry: Dict[str, Any]) -> None:
            entry["failures"] = 0
            entry["open_until"] = 0.0
            entry["last_ok_at"] = now

        with self._lock:
            self._trials.pop(key, None)
            try:
                self._refresh_locked()
            except Exception:
                pass
            entry = self._state.get(key)
            # Success is the common case (every search and embedding batch): skip
            # the locked disk write while the service is already healthy and its
            # last success on file is recent.
            if (isinstance(entry, dict) and not _as_float(entry.get("failures"))
                    and not _as_float(entry.get("open_until"))
                    and now - _as_float(entry.get("last_ok_at")) < OK_REFRESH_SECONDS):
                return
        self._mutate(key, update)

    def failure(self, service: str, endpoint: str, error: BaseException) -> None:
        """One failed call. The third opens the breaker; a failed trial re-opens it.

        A rejected input (``is_input_rejection``) is an answer, not a failure:
        the service is alive, so it counts as a success for the breaker.
        """
        if is_input_rejection(error):
            logger.info("%s %s rejected one input (%s); the service is up.",
                        service, endpoint, getattr(error.response, "status_code", "?"))
            self.success(service, endpoint)
            return
        key = _key(service, endpoint)
        now = _now()
        message = f"{type(error).__name__}: {str(error)[:200]}"
        opened: Dict[str, Any] = {}

        def update(entry: Dict[str, Any]) -> None:
            entry["failures"] = int(_as_float(entry.get("failures"))) + 1
            entry["last_error"] = message
            entry["last_error_at"] = now
            if entry["failures"] >= FAILURE_THRESHOLD and _as_float(entry.get("open_until")) <= now:
                entry["open_until"] = now + COOLDOWN_SECONDS
                opened["failures"] = entry["failures"]

        self._mutate(key, update)
        with self._lock:
            self._trials.pop(key, None)
        if opened:
            label, effect = _SERVICE_TEXT.get(service, (service.capitalize(), ""))
            logger.warning("%s %s unavailable after %d failures; retry in %d s. %s",
                           label, endpoint, opened["failures"], int(COOLDOWN_SECONDS), effect)

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        """Copy of the whole state, for `weftctx doctor` later."""
        try:
            with self._lock:
                self._refresh_locked()
                return copy.deepcopy(self._state)
        except Exception as exc:
            logger.debug("Service health snapshot() failed: %r", exc)
            return {}

    # --- persistence -------------------------------------------------------

    def _refresh_locked(self) -> None:
        """Re-read the file only when its mtime (or size) changed."""
        if not self.state_path:
            return
        try:
            stat = os.stat(self.state_path)
        except FileNotFoundError:
            return
        except OSError as exc:
            self._log_state_error("stat", exc)
            return
        stamp = (stat.st_mtime_ns, stat.st_size)
        if stamp == self._mtime:
            return
        state = self._read_disk_state()
        if state is None:
            return
        self._state = state
        self._mtime = stamp

    def _read_disk_state(self) -> Optional[Dict[str, Dict[str, Any]]]:
        path = self.state_path
        if not path:
            return {}
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            return {}
        except Exception as exc:
            self._log_state_error("read", exc)
            return None
        if not isinstance(data, dict):
            self._log_state_error("read", ValueError("state is not a JSON object"))
            return None
        return {str(key): value for key, value in data.items() if isinstance(value, dict)}

    def _mutate(self, key: str, update: Callable[[Dict[str, Any]], None]) -> None:
        """Read-modify-write of one entry; falls back to in-memory on any error."""
        with self._lock:
            if not self.state_path:
                entry = dict(self._state.get(key) or _entry())
                update(entry)
                self._state[key] = entry
                return
            try:
                folder = os.path.dirname(self.state_path) or "."
                os.makedirs(folder, exist_ok=True)
                with open(self.state_path + ".lock", "a+", encoding="utf-8") as lock:
                    if fcntl is not None:
                        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                    try:
                        state = self._read_disk_state()
                        # A corrupt/unreadable file must not drop what we already
                        # know in memory: start from the union, our copy winning.
                        base = dict(self._state) if state is None else state
                        entry = dict(base.get(key) or _entry())
                        update(entry)
                        base[key] = entry
                        self._write_disk_state(base, folder)
                        self._state = base
                    finally:
                        if fcntl is not None:
                            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            except Exception as exc:
                self._log_state_error("write", exc)
                entry = dict(self._state.get(key) or _entry())
                update(entry)
                self._state[key] = entry

    def _write_disk_state(self, state: Dict[str, Dict[str, Any]], folder: str) -> None:
        path = self.state_path
        if not path:
            return
        handle_fd, tmp_path = tempfile.mkstemp(dir=folder, prefix=".service_health.", suffix=".tmp")
        try:
            with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, ensure_ascii=False, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        try:
            stat = os.stat(path)
            self._mtime = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            self._mtime = None

    def _log_state_error(self, operation: str, error: BaseException) -> None:
        signature = f"{operation}:{type(error).__name__}:{error}"
        if signature in self._logged_errors:
            return
        self._logged_errors.add(signature)
        logger.warning("WeftCtx service health state %s failed (%s); keeping state in memory: %s",
                       operation, self.state_path, error)


def _as_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


_singletons: Dict[str, ServiceHealth] = {}
_singletons_lock = threading.Lock()


def state_path_for_db(db_path: Optional[str]) -> Optional[str]:
    """`service_health.json` next to the database; None for in-memory databases."""
    if not db_path or db_path == ":memory:":
        return None
    return os.path.join(os.path.dirname(os.path.abspath(db_path)), STATE_FILE_NAME)


def for_db(db_path: Optional[str]) -> ServiceHealth:
    """Process-wide singleton per state path — one breaker object per database."""
    path = state_path_for_db(db_path)
    key = path or "<memory>"
    with _singletons_lock:
        instance = _singletons.get(key)
        if instance is None:
            instance = ServiceHealth(path)
            _singletons[key] = instance
        return instance


def missing_services(config: Any, memory_only: bool) -> List[str]:
    """Services the config does not have, in engine order: embedding, reranker, enrichment.

    `memory_only` marks hosts that have no LLM of their own (Claude Code, Codex):
    an empty enricher endpoint there means "nothing to call". For Hermes an empty
    endpoint means "use Hermes's own model", so it is not missing.
    """
    missing: List[str] = []
    if not cfg_value(config, "embedding_enabled") or not _text(cfg_value(config, "embedding_endpoint")):
        missing.append("embedding")
    if not cfg_value(config, "reranker_enabled") or not _text(cfg_value(config, "reranker_endpoint")):
        missing.append("reranker")
    enrichment_missing = not cfg_value(config, "llm_enrichment_enabled")
    if not enrichment_missing and memory_only:
        enrichment_missing = (not _text(cfg_value(config, "enricher_endpoint"))
                              or not _text(cfg_value(config, "enricher_model")))
    if enrichment_missing:
        missing.append("enrichment")
    return missing


def describe_missing(names: List[str]) -> str:
    """Human list for the LIMITED-mode warning, e.g. 'embedding (keyword search only), …'."""
    return ", ".join(_MISSING_TEXT.get(name, name) for name in names)
