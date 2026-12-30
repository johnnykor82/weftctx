"""SPEC-WEFTCTX-03: the machine-wide rerank limit (flock slot files).

Covers: the in-process cap (8 threads, N=2), the machine-wide cap across
independent processes against a real local HTTP listener (N=2 and N=1),
0 = disabled, the preserved batch barrier, deadline exhaustion → unresolved
without an exception, recovery after kill -9, fail-open on an unavailable
slot folder, and the config pipeline (default 2, grouped/flat names).

The reranker is faked by replacing `R.requests.post` everywhere except the
multiprocess test, which needs a real listener on 127.0.0.1 (port 0) —
monkeypatches do not cross processes (REQ-082-01, CON-082-06).
"""
import fcntl
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from weftctx_plugin import router as R
from weftctx_plugin import config as C

# The very slots module the router uses (the package alias does not carry it).
S = R.slots

ENDPOINT = "http://rerank.test:4000/v1/rerank"
CHARS = 2000
BAD = "bad-text"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _clean_memory():
    R._forget_rejections()
    yield
    R._forget_rejections()


# ------------------------------------------------------------------- helpers


def _score(document):
    return float(int(document[:4]) % 997)


class _Response:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _documents(count=8, bad_at=None):
    documents = [f"{index:04d}" + "x" * (CHARS - 4) for index in range(count)]
    if bad_at is not None:
        documents[bad_at] = BAD + "x" * (CHARS - len(BAD))
    return documents


def _candidates(documents):
    return [R.RetrievalCandidate(str(index), 0.0, document, "user_message", "")
            for index, document in enumerate(documents)]


def _router(tmp_path, limit=2, **overrides):
    """A router with a database folder: the limit is on for N=limit.

    Built like tests/unit/test_reranker_parts.py::`_router` plus the
    `router.indexer` replacement of test_reranker_rejections.py::_db_router —
    the slot folder is derived from `db_path`.
    """
    router = object.__new__(R.ContextRouter)
    router.config = {
        "reranker_enabled": True,
        "reranker_endpoint": ENDPOINT,
        "reranker_model": "rerank",
        "reranker_doc_chars": CHARS,
        "reranker_replaces_score": True,
        "reranker_top_k": 0,
        "reranker_global_max_parallel": limit,
        **overrides,
    }
    router._rerank_spent = 0.0
    folder = tmp_path / "db"
    folder.mkdir(exist_ok=True)
    router.indexer = SimpleNamespace(db_path=str(folder / "plugin.db"))
    return router


class _Tracker:
    """A fake `requests.post` that counts real concurrency (peak, count).

    0.8.3 (SPEC-WEFTCTX-04): ``per_part`` maps the first four characters of a
    part's first document to that part's delay — uneven-delay dispatch-mode
    tests; every part not listed uses ``delay``.
    """

    def __init__(self, delay=0.05, per_part=None):
        self.delay = delay
        self.per_part = per_part or {}
        self.lock = threading.Lock()
        self.current = 0
        self.peak = 0
        self.count = 0

    def post(self, url, **kwargs):
        documents = kwargs["json"]["documents"]
        delay = self.per_part.get(documents[0][:4], self.delay)
        with self.lock:
            self.current += 1
            self.count += 1
            self.peak = max(self.peak, self.current)
        time.sleep(delay)
        with self.lock:
            self.current -= 1
        return _Response({"results": [{"index": index, "relevance_score": _score(document)}
                                      for index, document in enumerate(documents)]})


def _hold_all_slots(tmp_path, limit):
    """Hold every slot file of the router's database from the test process."""
    slot_dir = S.slot_dir_for_db(str(tmp_path / "db" / "plugin.db"))
    os.makedirs(slot_dir, exist_ok=True)
    holders = []
    for index in range(limit):
        handle = open(os.path.join(slot_dir, f"slot-{index}.lock"), "a", encoding="utf-8")
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        holders.append(handle)
    return holders


def _release_holders(holders):
    for handle in holders:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        handle.close()


# ------------------------------------------------- (a) in-process cap, N=2


def test_eight_threads_share_two_slots(monkeypatch, tmp_path):
    tracker = _Tracker(delay=0.05)
    monkeypatch.setattr(R.requests, "post", tracker.post)
    router = _router(tmp_path, limit=2, reranker_max_request_chars=CHARS)

    documents = _documents(8)  # one document per part → eight parallel parts
    router._rerank("query", _candidates(documents))

    assert tracker.count == 8
    assert tracker.peak <= 2


# ------------------------------------- (b) machine-wide cap, real processes


CHILD_RERANK = """
import sys
from types import SimpleNamespace

from weftctx import router as R

endpoint, db_path, limit, count = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
router = object.__new__(R.ContextRouter)
router.config = {
    "reranker_enabled": True,
    "reranker_endpoint": endpoint,
    "reranker_model": "rerank",
    "reranker_doc_chars": 2000,
    "reranker_replaces_score": True,
    "reranker_top_k": 0,
    "reranker_global_max_parallel": limit,
    "reranker_max_request_chars": 2000,
}
router._rerank_spent = 0.0
router.indexer = SimpleNamespace(db_path=db_path)
documents = [f"{index:04d}" + "x" * 1996 for index in range(count)]
candidates = [R.RetrievalCandidate(str(index), 0.0, document, "user_message", "")
              for index, document in enumerate(documents)]
got = router._rerank("query", candidates)
assert len(got) == count
print("OK", flush=True)
"""


def _start_listener(delay=0.2):
    """A real local HTTP listener; peak concurrency is tracked in the parent.

    Every request of every child process arrives here, so the tracked peak
    is the machine-wide in-flight count — the invariant of REQ-082-01.
    """
    state = {"current": 0, "peak": 0, "count": 0}
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            with lock:
                state["current"] += 1
                state["count"] += 1
                state["peak"] = max(state["peak"], state["current"])
            time.sleep(delay)  # keep requests in flight long enough to overlap
            with lock:
                state["current"] -= 1
            body = json.dumps({"results": [
                {"index": index, "relevance_score": float(index)}
                for index in range(len(payload.get("documents") or []))
            ]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, state


@pytest.mark.parametrize("limit", [2, 1])
def test_several_processes_share_the_slots(limit, tmp_path):
    server, state = _start_listener()
    endpoint = f"http://127.0.0.1:{server.server_address[1]}/v1/rerank"
    db_path = str(tmp_path / "db" / "plugin.db")
    env = {key: value for key, value in os.environ.items()
           if key.upper() not in {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "PYTHONPATH"}}
    env["NO_PROXY"] = "127.0.0.1,localhost"
    children = [subprocess.Popen(
        [sys.executable, "-c", CHILD_RERANK, endpoint, db_path, str(limit), "4"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for _ in range(3)]
    try:
        for child in children:
            stdout, stderr = child.communicate(timeout=120)
            assert child.returncode == 0, stderr
            assert "OK" in stdout
        assert state["count"] == 12          # 3 processes × 4 parts really went out
        assert state["peak"] <= limit        # the machine-wide cap holds
        if limit == 2:
            assert state["peak"] >= 2        # …and the children really did overlap
    finally:
        server.shutdown()


# ------------------------------------------------------ (c) 0 = disabled


def test_zero_disables_the_limit(monkeypatch, tmp_path):
    tracker = _Tracker(delay=0.05)
    monkeypatch.setattr(R.requests, "post", tracker.post)
    router = _router(tmp_path, limit=0, reranker_max_request_chars=CHARS)

    router._rerank("query", _candidates(_documents(8)))

    assert tracker.count == 8
    assert tracker.peak > 2   # the limit does not get in the way (0.8.1 behaviour)


# ------------------------------------------------- (d) the batch barrier


def _delayed_post(events, lock, delay=0.15, per_part=None):
    """Records start/ok/fail with timestamps; answers 422 for a BAD document.

    0.8.3 (SPEC-WEFTCTX-04): ``per_part`` maps the first four characters of a
    part's first document to that part's delay — uneven-delay dispatch-mode
    tests; every part not listed uses ``delay``.
    """
    def post(url, **kwargs):
        documents = kwargs["json"]["documents"]
        ids = tuple(documents)
        part_delay = (per_part or {}).get(documents[0][:4], delay)
        with lock:
            events.append(("start", ids, time.monotonic()))
        time.sleep(part_delay)
        if any(document.startswith(BAD) for document in documents):
            with lock:
                events.append(("fail", ids, time.monotonic()))
            error = R.requests.HTTPError("422 input rejected by content safety screening")
            error.response = SimpleNamespace(status_code=422)
            raise error
        with lock:
            events.append(("ok", ids, time.monotonic()))
        return _Response({"results": [{"index": index, "relevance_score": float(index)}
                                      for index in range(len(documents))]})
    return post


def test_the_second_batch_starts_only_after_the_first_one_finished(monkeypatch, tmp_path):
    events = []
    lock = threading.Lock()
    monkeypatch.setattr(R.requests, "post", _delayed_post(events, lock))
    # Two parts of two documents; the BAD one answers 422 and splits in round 2.
    router = _router(tmp_path, limit=2, mcp_max_parallel=2,
                     reranker_max_request_chars=2 * CHARS)

    router._rerank("query", _candidates(_documents(4, bad_at=1)))

    first_round_ends = [at for phase, ids, at in events
                        if phase in ("ok", "fail") and len(ids) == 2]
    second_round_starts = [at for phase, ids, at in events
                           if phase == "start" and len(ids) == 1]
    assert len(first_round_ends) == 2
    assert len(second_round_starts) == 2
    # The barrier: dispatch() returns only when every future of the batch did.
    assert min(second_round_starts) > max(first_round_ends)


# ------------------------------------------- (e) budget and deadline (§4)


def test_exhausted_deadline_keeps_the_order_without_raising(monkeypatch, tmp_path, caplog):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _Response({"results": []})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router(tmp_path, limit=2, reranker_turn_budget_seconds=0.3)
    holders = _hold_all_slots(tmp_path, 2)
    try:
        caplog.set_level(logging.WARNING)
        documents = _documents(4)
        got = router._rerank("query", _candidates(documents))  # must not raise
    finally:
        _release_holders(holders)

    # Every part ran out of slots: unresolved, so the pass keeps its order.
    assert [row.event_id for row in got] == [str(index) for index in range(4)]
    assert calls == []            # no slot, no HTTP request at all
    assert any("global slot not acquired" in record.getMessage() for record in caplog.records)


def test_without_a_turn_budget_the_wait_is_bounded_by_the_timeout(monkeypatch, tmp_path):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _Response({"results": []})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router(tmp_path, limit=2, reranker_turn_budget_seconds=0,
                     reranker_timeout_seconds=1)
    holders = _hold_all_slots(tmp_path, 2)
    try:
        started = time.monotonic()
        got = router._rerank("query", _candidates(_documents(4)))
        elapsed = time.monotonic() - started
    finally:
        _release_holders(holders)

    assert [row.event_id for row in got] == [str(index) for index in range(4)]
    assert calls == []
    # Bounded by the 1 s request timeout (§4: no branch waits forever).
    assert 0.9 <= elapsed < 5


# --------------------------------------------- (f) recovery after kill -9


def test_a_killed_holder_frees_its_slot(tmp_path):
    slot_dir = S.slot_dir_for_db(str(tmp_path / "db" / "plugin.db"))
    child_code = (
        "import sys, time\n"
        "from weftctx import slots\n"
        f"manager = slots.RerankSlots({slot_dir!r}, 2)\n"
        "slot = manager.acquire(time.monotonic() + 5)\n"
        "assert slot is not None\n"
        "print(slot.index, flush=True)\n"
        "time.sleep(60)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", child_code], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout is not None
        held = child.stdout.readline().strip()
        assert held in {"0", "1"}, held
        os.kill(child.pid, signal.SIGKILL)
        child.wait(timeout=10)
        assert child.returncode == -signal.SIGKILL

        # The OS dropped the dead holder's lock: the parent gets a slot at once.
        manager = S.RerankSlots(slot_dir, 2)
        started = time.monotonic()
        slot = manager.acquire(time.monotonic() + 5)
        elapsed = time.monotonic() - started
        assert slot is not None
        assert elapsed < 3
        S.release(slot)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)


# ------------------------------------------------------- (g) fail-open


def test_an_unavailable_slot_folder_fails_open(monkeypatch, tmp_path, caplog):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        documents = kwargs["json"]["documents"]
        return _Response({"results": [{"index": index, "relevance_score": _score(document)}
                                      for index, document in enumerate(documents)]})

    monkeypatch.setattr(R.requests, "post", post)
    router = _router(tmp_path, limit=2)
    # The slot folder is replaced by a file: it can never be created.
    (tmp_path / "db" / S.SLOT_DIR_NAME).write_text("not a directory", encoding="utf-8")

    caplog.set_level(logging.WARNING)
    documents = _documents(4)
    first = router._rerank("query", _candidates(documents))
    second = router._rerank("query", _candidates(documents))

    # Requests went out without the limit and the result is correct.
    assert len(calls) == 2
    assert [row.event_id for row in first] == ["3", "2", "1", "0"]
    assert [row.event_id for row in second] == ["3", "2", "1", "0"]
    # One warning per process, however often the slots fail.
    warnings = [record.getMessage() for record in caplog.records
                if "rerank global slot" in record.getMessage()]
    assert len(warnings) == 1


# ------------------------------------------------- (h) the config pipeline


def test_the_default_limit_is_production():
    # 0.9.0: the built-in default is the production machine-wide limit.
    assert C.DEFAULT_CONFIG["reranker_global_max_parallel"] == 100
    assert C.KEY_PATHS["reranker_global_max_parallel"] == "retrieval.reranker.global_max_parallel"


def test_the_grouped_key_and_the_flat_legacy_name_reach_the_registry(tmp_path, monkeypatch):
    monkeypatch.delenv("WEFTCTX_RERANKER_GLOBAL_MAX_PARALLEL", raising=False)
    monkeypatch.delenv("HERMES_CTX_RERANKER_GLOBAL_MAX_PARALLEL", raising=False)

    grouped = tmp_path / "grouped"
    grouped.mkdir()
    (grouped / "config.yaml").write_text(
        "retrieval:\n  reranker:\n    global_max_parallel: 5\n", encoding="utf-8")
    monkeypatch.setattr(C, "PLUGIN_DIR", str(grouped))
    assert C.PluginConfig().get("reranker_global_max_parallel") == 5

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "config.yaml").write_text(
        "reranker_global_max_parallel: 0\n", encoding="utf-8")
    monkeypatch.setattr(C, "PLUGIN_DIR", str(legacy))
    assert C.PluginConfig().get("reranker_global_max_parallel") == 0


# ------------------------------- (i) the dispatch_mode config pipeline (0.8.3)


def test_the_default_dispatch_mode_is_slot():
    assert C.DEFAULT_CONFIG["reranker_dispatch_mode"] == "slot"
    assert C.KEY_PATHS["reranker_dispatch_mode"] == "retrieval.reranker.dispatch_mode"


def test_the_grouped_dispatch_mode_and_the_flat_legacy_name_reach_the_registry(tmp_path, monkeypatch):
    grouped = tmp_path / "grouped"
    grouped.mkdir()
    (grouped / "config.yaml").write_text(
        "retrieval:\n  reranker:\n    dispatch_mode: batch\n", encoding="utf-8")
    monkeypatch.setattr(C, "PLUGIN_DIR", str(grouped))
    assert C.PluginConfig().get("reranker_dispatch_mode") == "batch"

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "config.yaml").write_text(
        "reranker_dispatch_mode: batch\n", encoding="utf-8")
    monkeypatch.setattr(C, "PLUGIN_DIR", str(legacy))
    assert C.PluginConfig().get("reranker_dispatch_mode") == "batch"


def test_dispatch_mode_validation_ignores_and_never_echoes(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = C.PluginConfig({"reranker_dispatch_mode": "secret-bogus"})
    assert cfg.get("reranker_dispatch_mode") == "slot"
    assert "secret-bogus" not in caplog.text
    assert C.PluginConfig({"reranker_dispatch_mode": "batch"}).get("reranker_dispatch_mode") == "batch"


def test_dispatch_mode_env_override(monkeypatch):
    monkeypatch.delenv("WEFTCTX_RERANKER_DISPATCH_MODE", raising=False)
    monkeypatch.delenv("HERMES_CTX_RERANKER_DISPATCH_MODE", raising=False)
    monkeypatch.setenv("HERMES_CTX_RERANKER_DISPATCH_MODE", "batch")
    assert C.PluginConfig().get("reranker_dispatch_mode") == "batch"
    monkeypatch.setenv("WEFTCTX_RERANKER_DISPATCH_MODE", "slot")
    assert C.PluginConfig().get("reranker_dispatch_mode") == "slot"