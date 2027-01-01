"""SPEC-WEFTCTX-14 REQ-14-23: acceptance tests with REAL separate processes.

Every scenario here spawns genuine subprocesses (``sys.executable``) against a
synthetic database in a private temp directory -- the live DB is never touched.
The mechanisms under test come from the lock reconnaissance
(artifacts/orchestrator/2027-01-01-weftctx-db-lock-recon): in ``journal_mode=delete``
a writer stuck upgrading RESERVED -> PENDING -> EXCLUSIVE at ``commit()`` holds
PENDING and starves every new connection, readers included. SPEC-WEFTCTX-14
waves 1-3 added schema preparation outside cloning (A), truthful write
confirmation (B), the operation-deadline/retry helpers (C) and the operator
``enable-wal`` command (E). These tests prove the write paths USE them under
real cross-process contention, without lying to their callers.

Timeout budgets are shortened inside the child scripts (the ``dbretry`` module
constants are read at call time), so a full run stays in the seconds range and
does not flake. Child processes communicate through marker files and a JSON
line on stdout; the parent parses the JSON and asserts on durable state.
"""
from __future__ import annotations

import json
import os
import sqlite3
import struct
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = str(Path(__file__).resolve().parents[2])
PY = sys.executable
DIM = 8
ENDPOINT = "http://embed.test:8100"


# --------------------------------------------------------------------------
# subprocess plumbing (parent side)
# --------------------------------------------------------------------------

def _env(tmp_path: Path) -> dict:
    home = tmp_path / "wf-home"
    home.mkdir(exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT
    env["WEFTCTX_HOME"] = str(home)
    env.pop("PYTHONSTARTUP", None)
    return env


def _script(tmp_path: Path, name: str, code: str) -> str:
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    return str(path)


def _popen(tmp_path: Path, script: str, *args) -> subprocess.Popen:
    return subprocess.Popen(
        [PY, script, *[str(a) for a in args]],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env=_env(tmp_path), cwd=str(tmp_path),
    )


def _run(tmp_path: Path, script: str, *args, timeout: float = 90.0):
    proc = _popen(tmp_path, script, *args)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        pytest.fail(f"child timed out: {script}\nstdout={out}\nstderr={err}")
    return proc.returncode, out, err


def _communicate(proc: subprocess.Popen, timeout: float = 90.0):
    """communicate() + the exit code, with a hard kill on timeout."""
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        pytest.fail(f"child timed out after {timeout}s\nstdout={out}\nstderr={err}")
    return proc.returncode, out, err


def _wait(path: Path, timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if Path(path).exists():
            return True
        time.sleep(0.02)
    return False


def _json_line(out: str) -> dict:
    line = ""
    for candidate in (out or "").strip().splitlines():
        candidate = candidate.strip()
        if candidate.startswith("{"):
            line = candidate
    if not line:
        pytest.fail(f"no JSON result from child:\n{out}")
    return json.loads(line)


def _scalar(db: str, sql: str):
    conn = sqlite3.connect(db, timeout=10.0)
    try:
        return conn.execute(sql).fetchone()[0]
    finally:
        conn.close()


def _journal_mode(db: str) -> str:
    return str(_scalar(db, "PRAGMA journal_mode")).lower()


def _force_journal(db: str, mode: str) -> None:
    conn = sqlite3.connect(db, timeout=10.0)
    try:
        conn.execute(f"PRAGMA journal_mode={mode}").fetchone()
    finally:
        conn.close()


def _build_db(tmp_path: Path, name: str = "plugin.db", dim: int = DIM) -> str:
    """A real-schema database (ContextStore prepares it + writes the marker)."""
    from weftctx_plugin.store import ContextStore
    db = str(tmp_path / name)
    ContextStore(db, embedding_dim=dim)
    return db


def _build_raw_db(tmp_path: Path, name: str = "raw.db") -> str:
    """A bare events/sessions database WITHOUT a WeftCtx init marker, so a
    fresh engine construction must run the real schema DDL (the T5 path)."""
    db = str(tmp_path / name)
    conn = sqlite3.connect(db, timeout=10.0)
    conn.execute(
        "CREATE TABLE events (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, "
        "segment_id TEXT NOT NULL, timestamp TEXT NOT NULL, type TEXT NOT NULL, "
        "role TEXT NOT NULL, content TEXT, tool_name TEXT NULL, tool_input TEXT NULL, "
        "token_estimate INTEGER DEFAULT 0)")
    conn.execute(
        "CREATE TABLE sessions (session_id TEXT PRIMARY KEY, parent_id TEXT NULL, "
        "interface TEXT NOT NULL, label TEXT NULL, created_at TEXT NOT NULL, "
        "last_active TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'active')")
    conn.commit()
    conn.close()
    return db


# --------------------------------------------------------------------------
# shared child-script fragments
# --------------------------------------------------------------------------

# Holds a lock and signals through marker files. MODE: shared (read tx ->
# SHARED) or reserved (BEGIN IMMEDIATE -> RESERVED). Holds for HOLD seconds,
# or until a "release" marker appears when HOLD == "signal".
_HOLDER = r'''
import os, sqlite3, sys, time
db, mode, hold, mdir = sys.argv[1:5]
mdir = os.path.abspath(mdir)
os.makedirs(mdir, exist_ok=True)
conn = sqlite3.connect(db, timeout=30.0)
if mode == "shared":
    conn.execute("BEGIN")
    conn.execute("SELECT COUNT(*) FROM events").fetchone()
else:
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("CREATE TABLE IF NOT EXISTS _hold (x)")
    conn.execute("INSERT INTO _hold VALUES (1)")
open(os.path.join(mdir, "held"), "w").write("1")
if hold == "signal":
    t0 = time.time()
    while not os.path.exists(os.path.join(mdir, "release")) and time.time() - t0 < 60:
        time.sleep(0.02)
else:
    time.sleep(float(hold))
conn.rollback()
conn.close()
open(os.path.join(mdir, "released"), "w").write("1")
'''

# Waits for the holder, then stalls in commit() behind a SHARED holder.
_STALL_WRITER = r'''
import json, os, sqlite3, sys, time
db, mdir = sys.argv[1:3]
mdir = os.path.abspath(mdir)
t0 = time.time()
while not os.path.exists(os.path.join(mdir, "held")) and time.time() - t0 < 25:
    time.sleep(0.02)
conn = sqlite3.connect(db, timeout=30.0)
conn.execute("BEGIN IMMEDIATE")
conn.execute("INSERT INTO events (id, session_id, segment_id, timestamp, type, role) "
             "VALUES ('stalled', 's', 'seg', '2027-01-01', 'user_message', 'user')")
open(os.path.join(mdir, "committing"), "w").write("1")
tc = time.time()
conn.commit()
el = time.time() - tc
conn.close()
print(json.dumps({"committed": True, "elapsed": el}))
'''

# A fresh engine construction (the production failure path) under contention.
_CLONE_ENGINE = r'''
import json, os, sys, time
db, mdir, budget = sys.argv[1:4]
mdir = os.path.abspath(mdir)
t0 = time.time()
while not os.path.exists(os.path.join(mdir, "committing")) and time.time() - t0 < 25:
    time.sleep(0.02)
from weftctx import dbretry
dbretry.INTERACTIVE_DEADLINE_SECONDS = float(budget)
from weftctx.core import WeftCore
from weftctx.config import PluginConfig
cfg = PluginConfig({"embedding_dim": 8, "llm_enrichment_enabled": False,
                    "reranker_enabled": False, "embedding_enabled": False,
                    "cross_session_bootstrap_enabled": False,
                    "reindex_on_model_change": False,
                    "pass_through_overhead_initial": 0})
tc = time.time()
eng = WeftCore(db_path=db, config=cfg, agent="claude_code")
el = time.time() - tc
print(json.dumps({"ok": True, "elapsed": el,
                  "prepared": eng.store.prepared_schema is not None}))
sys.stdout.flush()
os._exit(0)
'''

# Forces a short SQLite busy timeout so BUSY surfaces fast and dbretry retries.
_FAST_CONNECT = r'''
import sqlite3
_real_connect = sqlite3.connect
def _fast_connect(path, *a, **k):
    k["timeout"] = 0.2
    return _real_connect(path, *a, **k)
sqlite3.connect = _fast_connect
'''

# A counting fake embedding endpoint for children that exercise the embedder.
_FAKE_EMBED = r'''
import weftctx.index as _I
class _R:
    def __init__(self, items): self._items = items
    def raise_for_status(self): return None
    def json(self): return {"data": self._items}
_HTTP = {"calls": 0}
def _fake_post(url, json=None, headers=None, timeout=None):
    _HTTP["calls"] += 1
    inputs = list((json or {}).get("input") or [])
    _HTTP["calls_detail"] = _HTTP.get("calls_detail", [])
    _HTTP["calls_detail"].append(len(inputs))
    return _R([{"index": i, "embedding": [1.0] + [0.0] * 7} for i in range(len(inputs))])
_I.requests.post = _fake_post
'''


# --------------------------------------------------------------------------
# Scenario 1 (T5/T6): delete-mode writer stall + clone recovery / WAL no-stall
# --------------------------------------------------------------------------

def test_t5_delete_mode_writer_stall_clone_recovers(tmp_path):
    """T5 shape: a SHARED holder keeps a writer blocked in commit() (it holds
    PENDING and starves new connections). A fresh engine construction must NOT
    die with 'database is locked' -- it retries within its budget and succeeds
    once the hold lifts. No process is restarted."""
    db = _build_raw_db(tmp_path)
    _force_journal(db, "DELETE")
    mdir = tmp_path / "markers"
    mdir.mkdir()

    holder = _popen(tmp_path, _script(tmp_path, "holder.py", _HOLDER),
                    db, "shared", "2.5", mdir)
    assert _wait(mdir / "held"), "holder never acquired SHARED"
    writer = _popen(tmp_path, _script(tmp_path, "writer.py", _STALL_WRITER),
                    db, mdir)
    assert _wait(mdir / "committing"), "writer never reached commit()"

    clone = _popen(tmp_path, _script(tmp_path, "clone.py", _CLONE_ENGINE),
                   db, mdir, "8.0")
    rc, out, err = _communicate(clone, 60)
    assert rc == 0, f"clone died under contention:\n{out}\n{err}"
    result = _json_line(out)
    assert result["ok"] is True and result["prepared"] is True
    # It waited out the contention rather than failing fast on a stale lock.
    assert result["elapsed"] >= 1.0, f"clone did not wait: {result}"

    writer.wait(timeout=30)
    holder.wait(timeout=30)
    assert _scalar(db, "SELECT COUNT(*) FROM events WHERE id='stalled'") == 1
    assert "database is locked" not in err.lower()


def test_t6_wal_mode_no_stall_via_enable_wal(tmp_path):
    """T6 shape: after `weftctx enable-wal`, the same contention produces no
    stall -- the writer's commit needs no EXCLUSIVE lock, and a fresh engine
    construction is fast and error-free."""
    db = _build_raw_db(tmp_path)
    _force_journal(db, "DELETE")
    backup = str(tmp_path / "backup.db")
    rc, out, err = _run(tmp_path, _script(tmp_path, "enable_wal.py", r'''
import sys
from weftctx import cli
sys.exit(cli.main(["enable-wal", "--db", sys.argv[1], "--backup", sys.argv[2]]))
'''), db, backup, timeout=60)
    assert rc == 0, f"enable-wal failed:\n{out}\n{err}"
    assert _journal_mode(db) == "wal"

    mdir = tmp_path / "markers"
    mdir.mkdir()
    holder = _popen(tmp_path, _script(tmp_path, "holder.py", _HOLDER),
                    db, "shared", "2.5", mdir)
    assert _wait(mdir / "held")
    writer = _popen(tmp_path, _script(tmp_path, "writer.py", _STALL_WRITER),
                    db, mdir)
    assert _wait(mdir / "committing")
    # Under WAL the commit completes immediately even while SHARED is held.
    wrc, wout, werr = _communicate(writer, 30)
    assert wrc == 0, f"writer failed under WAL:\n{wout}\n{werr}"
    wres = _json_line(wout)
    assert wres["elapsed"] < 1.0, f"WAL commit stalled: {wres}"

    clone = _popen(tmp_path, _script(tmp_path, "clone.py", _CLONE_ENGINE),
                   db, mdir, "8.0")
    crc, cout, cerr = _communicate(clone, 60)
    assert crc == 0, f"clone failed under WAL:\n{cout}\n{cerr}"
    cres = _json_line(cout)
    assert cres["ok"] is True and cres["elapsed"] < 2.0
    holder.wait(timeout=30)
    assert "database is locked" not in (werr + cerr).lower()


# --------------------------------------------------------------------------
# Scenario 2: parallel clones -- no DDL, no SQLite, no failures under a lock
# --------------------------------------------------------------------------

_PARALLEL_CLONES = r'''
import copy, json, os, sqlite3, sys, threading, time
db, mdir = sys.argv[1:3]
mdir = os.path.abspath(mdir)
from weftctx import store as S
from weftctx.core import WeftCore
from weftctx.config import PluginConfig
cfg = PluginConfig({"embedding_dim": 8, "llm_enrichment_enabled": False,
                    "reranker_enabled": False, "embedding_enabled": False,
                    "cross_session_bootstrap_enabled": False,
                    "reindex_on_model_change": False,
                    "pass_through_overhead_initial": 0})
eng = WeftCore(db_path=db, config=cfg, agent="claude_code")
print(json.dumps({"phase": "engine-ready", "pid": os.getpid()}))
sys.stdout.flush()
# Wait for the parent to raise an external SHARED lock, then clone heavily.
t0 = time.time()
while not os.path.exists(os.path.join(mdir, "go")) and time.time() - t0 < 30:
    time.sleep(0.02)

ddl_calls = {"n": 0}
_orig_ddl = S.ContextStore._run_schema_ddl
def _counting_ddl(conn, dim):
    ddl_calls["n"] += 1
    return _orig_ddl(conn, dim)
S.ContextStore._run_schema_ddl = staticmethod(_counting_ddl)

connects = {"n": 0}
_real_connect = sqlite3.connect
def _forbidden_connect(*a, **k):
    connects["n"] += 1
    raise AssertionError("clone must not open a SQLite connection")
sqlite3.connect = _forbidden_connect

results = []
lock = threading.Lock()
def worker(i):
    cl = copy.deepcopy(eng)   # clone_for_agent == deepcopy (contract default)
    with lock:
        results.append({"i": i, "ok": cl.store.prepared_schema is not None})

threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join(30)
sqlite3.connect = _real_connect
S.ContextStore._run_schema_ddl = staticmethod(_orig_ddl)
print(json.dumps({"phase": "done", "clones": len(results),
                  "all_ok": all(r["ok"] for r in results),
                  "connects": connects["n"], "ddl": ddl_calls["n"],
                  "pid": os.getpid()}))
sys.stdout.flush()
os._exit(0)
'''


def test_parallel_clones_no_ddl_no_sqlite_under_lock(tmp_path):
    """Several clone_for_agent/deepcopy run at once while another process holds
    a SHARED lock: clones do no DDL, open no SQLite connection (so they never
    wait on the database under the lifecycle lock) and all succeed."""
    db = _build_db(tmp_path)
    mdir = tmp_path / "markers"
    mdir.mkdir()

    code = _PARALLEL_CLONES.replace(
        'print(json.dumps({"phase": "engine-ready", "pid": os.getpid()}))',
        'open(os.path.join(mdir, "engine-ready"), "w").write("1")\n'
        'print(json.dumps({"phase": "engine-ready", "pid": os.getpid()}))')
    child = _popen(tmp_path, _script(tmp_path, "clones.py", code), db, mdir)
    assert _wait(mdir / "engine-ready"), "child never built its engine"

    holder = _popen(tmp_path, _script(tmp_path, "holder.py", _HOLDER),
                    db, "shared", "signal", mdir)
    assert _wait(Path(mdir) / "held"), "holder never acquired SHARED"
    (mdir / "go").write_text("1")

    rc, out, err = _communicate(child, 60)
    assert rc == 0, f"clone child failed:\n{out}\n{err}"
    result = _json_line(out)
    assert result["phase"] == "done"
    assert result["clones"] == 8 and result["all_ok"] is True
    assert result["connects"] == 0, f"clones opened SQLite: {result}"
    assert result["ddl"] == 0, f"clones ran DDL: {result}"
    holder.kill()
    assert "database is locked" not in err.lower()


# --------------------------------------------------------------------------
# Scenario 3: two writers -- no lost writes, no false success
# --------------------------------------------------------------------------

_TWO_WRITERS = r'''
import json, os, sys, time
db, tag, n, mdir = sys.argv[1:5]
mdir = os.path.abspath(mdir)
os.makedirs(mdir, exist_ok=True)
from weftctx.store import ContextStore
store = ContextStore(db, embedding_dim=8)
# Wait for the sibling writer so the two truly interleave.
t0 = time.time()
while not os.path.exists(os.path.join(mdir, "go")) and time.time() - t0 < 30:
    time.sleep(0.02)
inserted = 0
for i in range(int(n)):
    eid, ins = store.add_event(session_id="s", segment_id="seg",
                               event_type="user_message", role="user",
                               content=f"event {tag} {i} " + "word " * 8,
                               token_estimate=1, event_id=f"{tag}-{i}")
    if ins:
        inserted += 1
print(json.dumps({"tag": tag, "inserted": inserted}))
sys.stdout.flush()
os._exit(0)
'''


def test_two_writers_no_lost_writes_no_false_success(tmp_path):
    """Two processes write in parallel: every insert lands (no lost writes) and
    each writer's reported counter matches the rows actually in the database
    (no false success)."""
    db = _build_db(tmp_path)
    _force_journal(db, "DELETE")
    mdir = tmp_path / "markers"
    mdir.mkdir()
    n = 15
    a = _popen(tmp_path, _script(tmp_path, "w1.py", _TWO_WRITERS),
               db, "w1", n, mdir)
    b = _popen(tmp_path, _script(tmp_path, "w2.py", _TWO_WRITERS),
               db, "w2", n, mdir)
    (mdir / "go").write_text("1")
    ra, oa, ea = _communicate(a, 60)
    rb, ob, eb = _communicate(b, 60)
    assert ra == 0 and rb == 0, f"writer failed:\n{oa}\n{ea}\n{ob}\n{eb}"
    resa = _json_line(oa)
    resb = _json_line(ob)
    assert resa["inserted"] == n and resb["inserted"] == n
    # Durable state matches the reported counters exactly.
    assert _scalar(db, "SELECT COUNT(*) FROM events") == 2 * n
    assert _scalar(db, "SELECT COUNT(*) FROM events WHERE id LIKE 'w1-%'") == n
    assert _scalar(db, "SELECT COUNT(*) FROM events WHERE id LIKE 'w2-%'") == n
    assert "database is locked" not in (ea + eb).lower()


# --------------------------------------------------------------------------
# Scenario 4: long reader cursor (viewer emulation) -- delete writer retries,
# WAL commit immediate + checkpoint advances after the reader lets go
# --------------------------------------------------------------------------

_RETRY_WRITER = r'''
import json, os, sqlite3, sys, time
db, mdir, budget = sys.argv[1:4]
mdir = os.path.abspath(mdir)
t0 = time.time()
while not os.path.exists(os.path.join(mdir, "held")) and time.time() - t0 < 25:
    time.sleep(0.02)
from weftctx import dbretry
dbretry.RETRY_PAUSE_MIN_SECONDS = 0.05
dbretry.RETRY_PAUSE_MAX_SECONDS = 0.1
conn = sqlite3.connect(db, timeout=0.3)
conn.execute("BEGIN IMMEDIATE")
conn.execute("INSERT INTO events (id, session_id, segment_id, timestamp, type, role) "
             "VALUES ('cursor-row', 's', 'seg', '2027-01-01', 'user_message', 'user')")
attempts = {"n": 0}
class _CountConn:
    def __init__(self, c): self._c = c
    def commit(self):
        attempts["n"] += 1
        # Signal each COMMIT attempt so the parent can release the hold only
        # after the writer has demonstrably retried under contention.
        open(os.path.join(mdir, f"attempt-{attempts['n']}"), "w").write("1")
        return self._c.commit()
    def __getattr__(self, name): return getattr(self._c, name)
deadline = dbretry.OperationDeadline(float(budget), "writer-test")
dbretry.commit_with_retry(_CountConn(conn), deadline, "commit")
conn.close()
print(json.dumps({"committed": True, "attempts": attempts["n"],
                  "pid": os.getpid()}))
sys.stdout.flush()
os._exit(0)
'''


def test_long_reader_cursor_delete_writer_retries(tmp_path):
    """A viewer-style long read transaction holds SHARED. A delete-mode writer
    using the retry helper repeats its COMMIT under contention and the commit
    lands after the hold lifts -- in the same process, no restart."""
    db = _build_db(tmp_path)
    _force_journal(db, "DELETE")
    mdir = tmp_path / "markers"
    mdir.mkdir()

    holder = _popen(tmp_path, _script(tmp_path, "holder.py", _HOLDER),
                    db, "shared", "signal", mdir)
    assert _wait(mdir / "held"), "holder never acquired SHARED"
    writer = _popen(tmp_path, _script(tmp_path, "writer.py", _RETRY_WRITER),
                    db, mdir, "8.0")
    # The writer must hit BUSY at least twice while the holder still holds,
    # then the hold lifts and the COMMIT lands.
    assert _wait(mdir / "attempt-2"), "writer never repeated the COMMIT"
    (mdir / "release").write_text("1")
    rc, out, err = _communicate(writer, 40)
    assert rc == 0, f"writer failed:\n{out}\n{err}"
    result = _json_line(out)
    assert result["committed"] is True
    assert result["attempts"] >= 2, f"COMMIT was not repeated: {result}"
    # The process that committed is the process that was launched: no restart.
    assert result["pid"] == writer.pid, f"writer restarted: {result}"
    holder.wait(timeout=30)
    assert _scalar(db, "SELECT COUNT(*) FROM events WHERE id='cursor-row'") == 1


_WAL_CHECKPOINT_WRITER = r'''
import json, os, sqlite3, sys, time
db, mdir = sys.argv[1:3]
mdir = os.path.abspath(mdir)
t0 = time.time()
while not os.path.exists(os.path.join(mdir, "held")) and time.time() - t0 < 25:
    time.sleep(0.02)
conn = sqlite3.connect(db, timeout=5.0)
conn.execute("BEGIN IMMEDIATE")
conn.execute("INSERT INTO events (id, session_id, segment_id, timestamp, type, role) "
             "VALUES ('wal-row', 's', 'seg', '2027-01-01', 'user_message', 'user')")
tc = time.time()
conn.commit()
commit_elapsed = time.time() - tc
# Checkpoint while the reader still holds an older snapshot: blocked.
row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
busy_before = row[0]
open(os.path.join(mdir, "cp-busy"), "w").write(str(busy_before))
# Wait for the reader to let go, then checkpoint again: it advances.
t1 = time.time()
while not os.path.exists(os.path.join(mdir, "release")) and time.time() - t1 < 30:
    time.sleep(0.02)
row2 = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
busy_after = row2[0]
conn.close()
print(json.dumps({"commit_elapsed": commit_elapsed, "busy_before": busy_before,
                  "busy_after": busy_after, "pid": os.getpid()}))
sys.stdout.flush()
os._exit(0)
'''


def test_long_reader_cursor_wal_checkpoint_advances(tmp_path):
    """Under WAL the writer's COMMIT passes immediately despite the reader, and
    the checkpoint is blocked while the reader holds an older snapshot but
    advances once the reader lets go -- all in one process, no restart."""
    db = _build_db(tmp_path)
    _force_journal(db, "WAL")
    mdir = tmp_path / "markers"
    mdir.mkdir()

    holder = _popen(tmp_path, _script(tmp_path, "holder.py", _HOLDER),
                    db, "shared", "signal", mdir)
    assert _wait(mdir / "held"), "holder never acquired SHARED"
    writer = _popen(tmp_path, _script(tmp_path, "walwriter.py",
                                      _WAL_CHECKPOINT_WRITER), db, mdir)
    assert _wait(mdir / "cp-busy"), "writer never reached the checkpoint"
    busy_before = int((mdir / "cp-busy").read_text().strip())
    assert busy_before == 1, f"checkpoint should be blocked by the reader: {busy_before}"
    (mdir / "release").write_text("1")
    rc, out, err = _communicate(writer, 40)
    assert rc == 0, f"writer failed:\n{out}\n{err}"
    result = _json_line(out)
    assert result["commit_elapsed"] < 1.0, f"WAL commit stalled: {result}"
    assert result["busy_after"] == 0, f"checkpoint did not advance: {result}"
    holder.wait(timeout=30)
    assert _scalar(db, "SELECT COUNT(*) FROM events WHERE id='wal-row'") == 1


# --------------------------------------------------------------------------
# Scenario 5: BUSY exactly at the batch COMMIT -- no false ACK, then the
# already-received vectors are persisted without a second HTTP call
# --------------------------------------------------------------------------

_BATCH_WRITER = (
    _FAST_CONNECT + _FAKE_EMBED + r'''
import json, os, sqlite3, sys, time
db, mdir, budget = sys.argv[1:4]
mdir = os.path.abspath(mdir)
t0 = time.time()
while not os.path.exists(os.path.join(mdir, "held")) and time.time() - t0 < 25:
    time.sleep(0.02)
from weftctx import dbretry
dbretry.BACKGROUND_DEADLINE_SECONDS = float(budget)
from weftctx.index import EmbeddingIndex
from weftctx.config import PluginConfig
cfg = PluginConfig({"embedding_dim": 8, "embedding_model": "test-model",
                    "embedding_endpoint": "http://embed.test:8100",
                    "embedding_api_key": "k", "embedding_enabled": True,
                    "reranker_enabled": False, "llm_enrichment_enabled": False,
                    "pass_through_overhead_initial": 0})
idx = EmbeddingIndex(db, cfg)
recs = [(f"ev{i}", "seg", f"text {i} " + "word " * 8, "test-model", 1,
         "user_message") for i in range(3)]
out = {"http": 0, "stored": 0, "exhausted": False, "rows": 0}
try:
    out["stored"] = idx.add_embeddings_batch(recs)
except dbretry.DbBudgetExhausted:
    out["exhausted"] = True
out["http"] = _HTTP["calls"]
conn = sqlite3.connect(db)
out["rows"] = conn.execute("SELECT COUNT(*) FROM embedding_index").fetchone()[0]
conn.close()
print(json.dumps(out))
sys.stdout.flush()
os._exit(0)
''')


def _run_batch_phase(tmp_path, db_name, hold, budget):
    db = _build_db(tmp_path, db_name)
    _force_journal(db, "DELETE")
    mdir = tmp_path / (db_name + "-markers")
    mdir.mkdir()
    holder = _popen(tmp_path, _script(tmp_path, db_name + "-holder.py", _HOLDER),
                    db, "shared", str(hold), mdir)
    assert _wait(mdir / "held")
    rc, out, err = _run(tmp_path, _script(tmp_path, db_name + "-batch.py",
                                          _BATCH_WRITER), db, mdir, str(budget),
                        timeout=60)
    holder.wait(timeout=30)
    assert rc == 0, f"batch writer failed:\n{out}\n{err}"
    return _json_line(out), db


def test_batch_busy_commit_no_false_ack_then_persists(tmp_path):
    """A SHARED holder makes the batch COMMIT hit BUSY. With a budget shorter
    than the hold the call RAISES (no false ACK, nothing stored, HTTP once).
    With a budget longer than the hold the COMMIT is repeated and the batch is
    persisted after the hold lifts -- still exactly one HTTP call."""
    # Phase (a): budget < hold -> explicit failure, no false confirmation.
    res_a, db_a = _run_batch_phase(tmp_path, "exh.db", hold=2.5, budget=0.6)
    assert res_a["exhausted"] is True, f"expected budget exhaustion: {res_a}"
    assert res_a["stored"] == 0 and res_a["rows"] == 0
    assert res_a["http"] == 1, f"HTTP was repeated: {res_a}"

    # Phase (b): budget > hold -> COMMIT repeated, batch persisted, one HTTP.
    res_b, db_b = _run_batch_phase(tmp_path, "rec.db", hold=1.5, budget=5.0)
    assert res_b["exhausted"] is False, f"unexpected exhaustion: {res_b}"
    assert res_b["stored"] == 3 and res_b["rows"] == 3
    assert res_b["http"] == 1, f"HTTP was repeated on retry: {res_b}"


# --------------------------------------------------------------------------
# Scenario 6: restart between the durable write and the confirmation -- the
# retry is idempotent, no duplicates, the committed head never advances twice
# --------------------------------------------------------------------------

_OUTCOME_WRITE = r'''
import os, sys
db = sys.argv[1]
from weftctx.store import ContextStore
store = ContextStore(db, embedding_dim=8)
ok, reason = store.admit_turn(profile_id="p1", host_scope="native",
                              session_id="s-restart", ordinal=1, uid="u1",
                              predecessor_uid=None, turn_id="t1",
                              source_mode="explicit_text", opportunity="frozen")
assert (ok, reason) == (True, "admitted"), reason
done = store.complete_turn(profile_id="p1", host_scope="native",
                           session_id="s-restart", ordinal=1, outcome="committed")
assert done is True
# Durable write landed; crash before the caller could ever see a confirmation.
sys.stdout.flush()
os._exit(9)
'''

_OUTCOME_RETRY = r'''
import json, os, sqlite3, sys
db = sys.argv[1]
from weftctx.store import ContextStore
store = ContextStore(db, embedding_dim=8)
kw = dict(profile_id="p1", host_scope="native", session_id="s-restart")
retry1 = store.complete_turn(ordinal=1, outcome="committed", **kw)
retry2 = store.complete_turn(ordinal=1, outcome="committed", **kw)
conflict = store.complete_turn(ordinal=1, outcome="failed", **kw)
admit = store.admit_turn(ordinal=1, uid="u1", predecessor_uid=None,
                         turn_id="t1", source_mode="explicit_text",
                         opportunity="frozen", **kw)
conn = sqlite3.connect(db)
rows = conn.execute("SELECT ordinal, outcome FROM admission_records "
                    "WHERE session_id='s-restart'").fetchall()
head = conn.execute("SELECT committed_ordinal FROM admission_meta "
                    "WHERE session_id='s-restart'").fetchone()[0]
conn.close()
print(json.dumps({"retry1": retry1, "retry2": retry2, "conflict": conflict,
                  "admit": list(admit), "rows": rows, "head": head}))
sys.stdout.flush()
os._exit(0)
'''


def test_restart_between_write_and_confirmation_idempotent(tmp_path):
    """Process A writes the turn outcome durably then is killed before any
    confirmation. Process B (a restart) retries: the same outcome is accepted
    once (idempotent True), a conflicting outcome is refused, there are no
    duplicate rows and the committed head is not advanced twice."""
    db = _build_db(tmp_path)
    rc_a, out_a, err_a = _run(tmp_path, _script(tmp_path, "a.py", _OUTCOME_WRITE),
                              db, timeout=40)
    # Killed by SIGKILL/os._exit(9) after the durable write, before confirmation.
    assert rc_a in (9, -9), f"writer did not crash as expected: rc={rc_a}\n{err_a}"

    rc_b, out_b, err_b = _run(tmp_path, _script(tmp_path, "b.py", _OUTCOME_RETRY),
                              db, timeout=40)
    assert rc_b == 0, f"restart retry failed:\n{out_b}\n{err_b}"
    result = _json_line(out_b)
    assert result["retry1"] is True and result["retry2"] is True
    assert result["conflict"] is False, "a conflicting outcome must be refused"
    assert result["admit"] == [False, "already_admitted"]
    assert result["rows"] == [[1, "committed"]], f"duplicate rows: {result}"
    assert result["head"] == 1, f"committed head advanced twice: {result}"


# --------------------------------------------------------------------------
# Scenario 7: backup made by enable-wal -- copy opens, integrity ok, data
# intact; the switched database is readable/writable/searchable on a new
# connection
# --------------------------------------------------------------------------

def test_backup_restore_and_wal_switch(tmp_path):
    from weftctx_plugin.store import ContextStore
    from weftctx_plugin.index import EmbeddingIndex
    from weftctx_plugin.config import PluginConfig

    db = _build_db(tmp_path)
    _force_journal(db, "DELETE")
    store = ContextStore(db, embedding_dim=DIM)
    sess = "s7"
    ids = []
    for i in range(3):
        eid, _ = store.add_event(session_id=sess, segment_id="seg",
                                 event_type="user_message", role="user",
                                 content=f"event {i} " + "word " * 10,
                                 token_estimate=1, event_id=f"e{i}")
        ids.append(eid)
    # Canonical vectors stored directly (semantic search reads embedding_index).
    conn = sqlite3.connect(db, timeout=10.0)
    vec = struct.pack(f"{DIM}f", *([1.0] + [0.0] * (DIM - 1)))
    for eid in ids:
        conn.execute(
            "INSERT INTO embedding_index (event_id, segment_id, embedding, "
            "embedding_model_id, token_count, type) VALUES (?,?,?,'test-model',1,'user_message')",
            (eid, "seg", vec))
    conn.commit()
    conn.close()

    # Switch to WAL through the operator command in a real child process.
    backup = str(tmp_path / "backup.db")
    rc, out, err = _run(tmp_path, _script(tmp_path, "enable_wal.py", r'''
import sys
from weftctx import cli
sys.exit(cli.main(["enable-wal", "--db", sys.argv[1], "--backup", sys.argv[2]]))
'''), db, backup, timeout=60)
    assert rc == 0, f"enable-wal failed:\n{out}\n{err}"
    assert _journal_mode(db) == "wal"

    # The backup copy opens, is intact, and keeps the pre-switch data.
    bconn = sqlite3.connect(backup, timeout=10.0)
    assert [r[0] for r in bconn.execute("PRAGMA integrity_check")] == ["ok"]
    assert bconn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 3
    assert bconn.execute("SELECT COUNT(*) FROM embedding_index").fetchone()[0] == 3
    bconn.close()

    # Restoring the copy to a fresh path yields a usable database.
    restore = str(tmp_path / "restore.db")
    import shutil
    shutil.copyfile(backup, restore)
    rconn = sqlite3.connect(restore, timeout=10.0)
    assert [r[0] for r in rconn.execute("PRAGMA integrity_check")] == ["ok"]
    rconn.execute("INSERT INTO events (id, session_id, segment_id, timestamp, type, role) "
                  "VALUES ('r1','s7','seg','2027-01-01','user_message','user')")
    rconn.commit()
    assert rconn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 4
    rconn.close()

    # On the switched database a NEW connection can read, write and search.
    store2 = ContextStore(db, embedding_dim=DIM)
    store2.add_event(session_id=sess, segment_id="seg", event_type="user_message",
                     role="user", content="event 3 after wal", token_estimate=1,
                     event_id="e3")
    recent = store2.get_recent_events(sess, limit=10)
    assert len(recent) == 4
    cfg = PluginConfig({"embedding_dim": DIM, "embedding_model": "test-model",
                        "embedding_endpoint": ENDPOINT, "embedding_api_key": "k",
                        "embedding_enabled": True, "reranker_enabled": False,
                        "llm_enrichment_enabled": False,
                        "pass_through_overhead_initial": 0})
    idx = EmbeddingIndex(db, cfg)
    hits = idx.search_vector([1.0] + [0.0] * (DIM - 1), sess, top_k=5)
    hit_ids = {h["event_id"] for h in hits}
    assert set(ids) <= hit_ids, f"semantic search lost data: {hit_ids}"


# --------------------------------------------------------------------------
# Scenario 8: mode return (wal -> delete) on the live database -- toggling
# back and forth loses no writes (no reverse CLI exists; PRAGMA is the manual
# path, documented in EVIDENCE)
# --------------------------------------------------------------------------

def test_mode_return_wal_to_delete_no_loss(tmp_path):
    from weftctx_plugin.store import ContextStore
    enable = _script(tmp_path, "enable_wal.py", r'''
import sys
from weftctx import cli
sys.exit(cli.main(["enable-wal", "--db", sys.argv[1], "--backup", sys.argv[2]]))
''')

    def add(tag, n):
        store = ContextStore(db, embedding_dim=DIM)
        for i in range(n):
            store.add_event(session_id="s", segment_id="seg",
                            event_type="user_message", role="user",
                            content=f"{tag} {i} " + "word " * 8, token_estimate=1,
                            event_id=f"{tag}-{i}")

    db = _build_db(tmp_path)
    _force_journal(db, "DELETE")
    add("w1", 2)

    backup1 = str(tmp_path / "backup1.db")
    rc, out, err = _run(tmp_path, enable, db, backup1, timeout=60)
    assert rc == 0, f"enable-wal failed:\n{out}\n{err}"
    assert _journal_mode(db) == "wal"
    add("w2", 2)

    # Manual return to delete (no reverse CLI command exists in the product).
    _force_journal(db, "DELETE")
    assert _journal_mode(db) == "delete"
    add("w3", 2)

    # Nothing was lost across the round trip.
    assert _scalar(db, "SELECT COUNT(*) FROM events") == 6
    for tag in ("w1", "w2", "w3"):
        assert _scalar(db, f"SELECT COUNT(*) FROM events WHERE id LIKE '{tag}-%'") == 2
    assert [r for r in sqlite3.connect(db).execute("PRAGMA integrity_check").fetchall()] == [("ok",)]

    # The first backup is a point-in-time snapshot (only w1), still intact.
    bconn = sqlite3.connect(backup1, timeout=10.0)
    assert [r[0] for r in bconn.execute("PRAGMA integrity_check")] == ["ok"]
    assert bconn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
    bconn.close()

    # Toggle back to WAL once more; the writes survive the second switch too.
    backup2 = str(tmp_path / "backup2.db")
    rc, out, err = _run(tmp_path, enable, db, backup2, timeout=60)
    assert rc == 0, f"second enable-wal failed:\n{out}\n{err}"
    assert _journal_mode(db) == "wal"
    assert _scalar(db, "SELECT COUNT(*) FROM events") == 6


# --------------------------------------------------------------------------
# Scenario 9: after the hold lifts, the write AND the checkpoint finish in the
# SAME process -- no restart
# --------------------------------------------------------------------------

_NO_RESTART = r'''
import json, os, sqlite3, sys, time
db1, db2, mdir1, mdir2 = sys.argv[1:5]
mdir1 = os.path.abspath(mdir1); mdir2 = os.path.abspath(mdir2)
pid = os.getpid()
from weftctx import dbretry
dbretry.RETRY_PAUSE_MIN_SECONDS = 0.05
dbretry.RETRY_PAUSE_MAX_SECONDS = 0.1

# Phase 1: delete-mode write blocked behind a SHARED holder, then it completes.
t0 = time.time()
while not os.path.exists(os.path.join(mdir1, "held")) and time.time() - t0 < 30:
    time.sleep(0.02)
conn = sqlite3.connect(db1, timeout=0.3)
conn.execute("BEGIN IMMEDIATE")
conn.execute("INSERT INTO events (id, session_id, segment_id, timestamp, type, role) "
             "VALUES ('p1-row', 's', 'seg', '2027-01-01', 'user_message', 'user')")
open(os.path.join(mdir1, "p1-attempting"), "w").write("1")
deadline = dbretry.OperationDeadline(8.0, "phase1")
dbretry.commit_with_retry(conn, deadline, "commit")
conn.close()
open(os.path.join(mdir1, "p1-committed"), "w").write(json.dumps({"pid": pid}))
# Continue in the SAME process: a second write lands.
conn = sqlite3.connect(db1, timeout=5.0)
conn.execute("INSERT INTO events (id, session_id, segment_id, timestamp, type, role) "
             "VALUES ('p1-post', 's', 'seg', '2027-01-01', 'user_message', 'user')")
conn.commit()
conn.close()
open(os.path.join(mdir1, "p1-post"), "w").write(json.dumps({"pid": pid}))

# Phase 2: WAL checkpoint blocked by a reader, then it advances -- same process.
t1 = time.time()
while not os.path.exists(os.path.join(mdir2, "held")) and time.time() - t1 < 30:
    time.sleep(0.02)
conn2 = sqlite3.connect(db2, timeout=5.0)
conn2.execute("BEGIN IMMEDIATE")
conn2.execute("INSERT INTO events (id, session_id, segment_id, timestamp, type, role) "
              "VALUES ('p2-row', 's', 'seg', '2027-01-01', 'user_message', 'user')")
conn2.commit()
row = conn2.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
open(os.path.join(mdir2, "p2-cp-busy"), "w").write(json.dumps({"pid": pid, "busy": row[0]}))
t2 = time.time()
while not os.path.exists(os.path.join(mdir2, "release")) and time.time() - t2 < 30:
    time.sleep(0.02)
row2 = conn2.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
conn2.close()
print(json.dumps({"pid": pid, "p1_committed": True, "p1_post": True,
                  "busy_before": row[0], "busy_after": row2[0]}))
sys.stdout.flush()
os._exit(0)
'''


def test_write_and_checkpoint_finish_without_restart(tmp_path):
    db1 = _build_db(tmp_path, "p1.db")
    _force_journal(db1, "DELETE")
    db2 = _build_db(tmp_path, "p2.db")
    _force_journal(db2, "WAL")
    mdir1 = tmp_path / "m1"
    mdir2 = tmp_path / "m2"
    mdir1.mkdir()
    mdir2.mkdir()

    holder1 = _popen(tmp_path, _script(tmp_path, "h1.py", _HOLDER),
                     db1, "shared", "signal", mdir1)
    assert _wait(mdir1 / "held")
    child = _popen(tmp_path, _script(tmp_path, "norestart.py", _NO_RESTART),
                   db1, db2, mdir1, mdir2)
    assert _wait(mdir1 / "p1-attempting")
    time.sleep(1.0)
    (mdir1 / "release").write_text("1")
    assert _wait(mdir1 / "p1-committed")
    p1_pid = json.loads((mdir1 / "p1-committed").read_text())["pid"]

    holder2 = _popen(tmp_path, _script(tmp_path, "h2.py", _HOLDER),
                     db2, "shared", "signal", mdir2)
    assert _wait(mdir2 / "held")
    assert _wait(mdir2 / "p2-cp-busy")
    cp = json.loads((mdir2 / "p2-cp-busy").read_text())
    assert cp["busy"] == 1, f"checkpoint should be blocked by the reader: {cp}"
    assert cp["pid"] == p1_pid, "the process restarted between phases"
    (mdir2 / "release").write_text("1")

    rc, out, err = _communicate(child, 60)
    assert rc == 0, f"child failed:\n{out}\n{err}"
    result = _json_line(out)
    assert result["pid"] == p1_pid, "the process restarted"
    assert result["p1_committed"] and result["p1_post"]
    assert result["busy_before"] == 1 and result["busy_after"] == 0
    holder1.wait(timeout=30)
    holder2.wait(timeout=30)
    assert _scalar(db1, "SELECT COUNT(*) FROM events WHERE id IN ('p1-row','p1-post')") == 2
    assert _scalar(db2, "SELECT COUNT(*) FROM events WHERE id='p2-row'") == 1


# --------------------------------------------------------------------------
# Scenario 10: deadline exhaustion -- no false ACK and no lost tasks (the
# background backfill stays explicitly unfinished, then catches up)
# --------------------------------------------------------------------------

_BACKFILL = (
    _FAST_CONNECT + _FAKE_EMBED + r'''
import json, os, sqlite3, sys, time
db, mdir = sys.argv[1:3]
mdir = os.path.abspath(mdir)
t0 = time.time()
while not os.path.exists(os.path.join(mdir, "held")) and time.time() - t0 < 30:
    time.sleep(0.02)
from weftctx import dbretry
dbretry.BACKGROUND_DEADLINE_SECONDS = 0.5
dbretry.RETRY_PAUSE_MIN_SECONDS = 0.05
dbretry.RETRY_PAUSE_MAX_SECONDS = 0.1
from weftctx.index import EmbeddingIndex
from weftctx.backfill import Backfill, counts
from weftctx.config import PluginConfig
cfg = PluginConfig({"embedding_dim": 8, "embedding_model": "test-model",
                    "embedding_endpoint": "http://embed.test:8100",
                    "embedding_api_key": "k", "embedding_enabled": True,
                    "embedding_batch_size": 16, "reranker_enabled": False,
                    "llm_enrichment_enabled": False,
                    "pass_through_overhead_initial": 0})
idx = EmbeddingIndex(db, cfg)
runner = Backfill(idx, cfg)
s1 = runner.step()
snap1 = {"step1": s1, "db_failed": runner._db_failed, "finished": runner.finished,
         "missing1": counts(db, "test-model")["missing"], "http1": _HTTP["calls"],
         "skipped1": len(runner._skipped)}
open(os.path.join(mdir, "step1"), "w").write(json.dumps(snap1))
t1 = time.time()
while not os.path.exists(os.path.join(mdir, "release")) and time.time() - t1 < 30:
    time.sleep(0.02)
s2 = runner.step()
snap2 = {"step2": s2, "finished": runner.finished,
         "missing2": counts(db, "test-model")["missing"], "http_total": _HTTP["calls"],
         "skipped2": len(runner._skipped)}
print(json.dumps({**snap1, **snap2}))
sys.stdout.flush()
os._exit(0)
''')


def test_budget_exhaustion_no_false_ack_no_lost_work(tmp_path):
    """A RESERVED holder outlasts the backfill budget: the step returns 0 (no
    false ACK), the pass stays explicitly unfinished and the events are still
    missing (no lost tasks). Once the hold lifts, the ordinary pass catches up
    and stores every vector."""
    from weftctx_plugin.store import ContextStore
    db = _build_db(tmp_path)
    _force_journal(db, "DELETE")
    store = ContextStore(db, embedding_dim=DIM)
    for i in range(3):
        store.add_event(session_id="s", segment_id="seg",
                        event_type="user_message", role="user",
                        content=f"event stored during the lock {i} " + "word " * 8,
                        token_estimate=1)

    mdir = tmp_path / "markers"
    mdir.mkdir()
    holder = _popen(tmp_path, _script(tmp_path, "holder.py", _HOLDER),
                    db, "reserved", "signal", mdir)
    assert _wait(mdir / "held"), "holder never acquired RESERVED"
    child = _popen(tmp_path, _script(tmp_path, "backfill.py", _BACKFILL), db, mdir)
    assert _wait(mdir / "step1"), "backfill never finished its first step"
    snap1 = json.loads((mdir / "step1").read_text())
    # No false ACK: the step stored nothing, the DB failure is flagged, the
    # pass is unfinished, the events are still missing and nothing was skipped.
    assert snap1["step1"] == 0
    assert snap1["db_failed"] is True
    assert snap1["finished"] is False
    assert snap1["missing1"] == 3
    assert snap1["http1"] == 1, f"HTTP retry storm under exhaustion: {snap1}"
    assert snap1["skipped1"] == 0

    (mdir / "release").write_text("1")
    rc, out, err = _communicate(child, 60)
    assert rc == 0, f"backfill child failed:\n{out}\n{err}"
    result = _json_line(out)
    holder.wait(timeout=30)
    # The ordinary pass really catches up: no task was lost.
    assert result["step2"] == 3
    assert result["finished"] is True
    assert result["missing2"] == 0
    assert result["skipped2"] == 0
    assert _scalar(db, "SELECT COUNT(*) FROM embedding_index") == 3
    assert "database is locked" not in err.lower()




