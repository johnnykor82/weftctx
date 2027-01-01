"""SPEC-WEFTCTX-14 wave 5 (review notes): admit_turn under ONE deadline.

REQ-14-12 names BOTH CAS methods; wave 2 proved complete_turn, this suite
proves admit_turn has the same rollback-then-retry shape: BUSY at BEGIN
repeats the BEGIN, BUSY at commit repeats the COMMIT (not the inserts),
BUSY_SNAPSHOT rolls back and re-runs the whole idempotent transaction (a
retry of an admission that DID land converges to ``already_admitted`` --
the record is never frozen twice), LOCKED fails immediately, a commit that
stays BUSY past the interactive deadline is an explicit DbBudgetExhausted
(never a half admission), and the retry paths open connections with
BUSY_TIMEOUT_SECONDS so one attempt cannot outwait the deadline.
"""
import sqlite3
import sys

import pytest

from weftctx.admission import OPPORTUNITY_FROZEN
from weftctx.store import ContextStore

# The dbretry module object the STORE actually uses. `from weftctx import
# dbretry` can resolve to a DIFFERENT module object than store.py's own
# reference: when the repo is checked out under a directory named `weftctx`
# (CI), the repo root becomes the package `weftctx` itself and the test-side
# import loads a second copy -- monkeypatching it never reaches store.py's
# constants (the deadline stayed 10 s and the fake-BUSY list ran dry).
# Resolve through the store module so the patch always lands on the live one.
dbretry = sys.modules[ContextStore.__module__].dbretry

SID = "c14-session"
PROF, SCOPE = "prof-1", "gui"


def _store(tmp_path):
    return ContextStore(str(tmp_path / "admit.db"), embedding_dim=8)


def _admit(store, ordinal=1, uid="u1", predecessor_uid=None, turn_id="t1",
           opportunity=OPPORTUNITY_FROZEN):
    return store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                            ordinal=ordinal, uid=uid,
                            predecessor_uid=predecessor_uid, turn_id=turn_id,
                            source_mode="explicit_text", opportunity=opportunity)


def _rows(db_path, table):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT * FROM {table}").fetchall()
    finally:
        conn.close()


def _busy_error(code=5):
    exc = sqlite3.OperationalError("database is locked")
    exc.sqlite_errorcode = code
    return exc


class _Proxy:
    """Delegates to a real connection; the test controls which statement
    fails with which sqlite code (wave-1/2 pattern)."""

    def __init__(self, conn, begin_fails=0, commit_codes=(), insert_snapshot=False):
        self._conn = conn
        self.begin_fails = begin_fails
        self.commit_codes = list(commit_codes)
        self.insert_snapshot = insert_snapshot
        self.attempts = {"begin": 0, "commit": 0, "insert": 0}

    def execute(self, sql, *args):
        head = sql.strip().upper()
        if head.startswith("BEGIN"):
            self.attempts["begin"] += 1
            if self.begin_fails > 0:
                self.begin_fails -= 1
                raise _busy_error()
        elif head.startswith("INSERT INTO ADMISSION_RECORDS"):
            self.attempts["insert"] += 1
            if self.insert_snapshot and self.attempts["insert"] == 1:
                raise _busy_error(code=517)   # SQLITE_BUSY_SNAPSHOT
        return self._conn.execute(sql, *args)

    def commit(self):
        self.attempts["commit"] += 1
        if self.commit_codes:
            raise _busy_error(self.commit_codes.pop(0))
        self._conn.commit()

    def __getattr__(self, name):
        return getattr(self._conn, name)


# --- BUSY at BEGIN: the BEGIN is repeated, the admission lands once ---------

def test_admit_turn_busy_begin_repeats_begin_and_lands(tmp_path, monkeypatch):
    store = _store(tmp_path)
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: None)
    real_get = store._get_connection
    state = {"first": True}

    def flaky_get(**kw):
        conn = real_get(**kw)
        if state["first"]:
            state["first"] = False
            return _Proxy(conn, begin_fails=1)
        return conn

    monkeypatch.setattr(store, "_get_connection", flaky_get)
    assert _admit(store) == (True, "admitted")
    assert len(_rows(store.db_path, "admission_records")) == 1


# --- BUSY at COMMIT: the COMMIT is repeated, not the inserts ----------------

def test_admit_turn_busy_commit_repeats_commit_not_inserts(tmp_path, monkeypatch):
    store = _store(tmp_path)
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: None)
    real_get = store._get_connection
    state = {"proxy": None}

    def flaky_get(**kw):
        conn = real_get(**kw)
        if state["proxy"] is None:
            state["proxy"] = _Proxy(conn, commit_codes=[5, 5])
        return state["proxy"]

    monkeypatch.setattr(store, "_get_connection", flaky_get)
    assert _admit(store) == (True, "admitted")
    assert state["proxy"].attempts["commit"] == 3   # COMMIT repeated twice ...
    assert state["proxy"].attempts["insert"] == 1   # ... the INSERT ran once
    assert len(_rows(store.db_path, "admission_records")) == 1


# --- BUSY_SNAPSHOT: rollback, then the WHOLE idempotent transaction again ---

def test_admit_turn_busy_snapshot_reruns_whole_transaction(tmp_path, monkeypatch):
    store = _store(tmp_path)
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: None)
    real_get = store._get_connection
    state = {"proxy": None}

    def flaky_get(**kw):
        conn = real_get(**kw)
        if state["proxy"] is None:
            # The snapshot error hits the FIRST connection only; the retry
            # must run the CAS body again on a fresh connection.
            state["proxy"] = _Proxy(conn, insert_snapshot=True)
            return state["proxy"]
        return conn

    monkeypatch.setattr(store, "_get_connection", flaky_get)
    assert _admit(store) == (True, "admitted")
    assert len(_rows(store.db_path, "admission_records")) == 1


# --- Reconciliation: the commit LANDED but the client saw an error ----------

def test_admit_turn_retry_of_a_landed_admission_converges(tmp_path, monkeypatch):
    store = _store(tmp_path)
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: None)
    real_get = store._get_connection
    state = {"first": True}

    class _LandedThenSnapshot:
        """COMMIT succeeds, then the client is told BUSY_SNAPSHOT (the
        reconciliation case: durable source and caller's view diverge)."""

        def __init__(self, conn):
            self._conn = conn

        def commit(self):
            self._conn.commit()
            raise _busy_error(code=517)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    def flaky_get(**kw):
        conn = real_get(**kw)
        if state["first"]:
            state["first"] = False
            return _LandedThenSnapshot(conn)
        return conn

    monkeypatch.setattr(store, "_get_connection", flaky_get)
    # The retry re-reads the durable record and converges to the idempotent
    # already_admitted -- the admission is never frozen twice.
    assert _admit(store) == (False, "already_admitted")
    assert len(_rows(store.db_path, "admission_records")) == 1


# --- LOCKED is a distinct outcome: immediate failure, no retry --------------

def test_admit_turn_locked_fails_immediately_without_retry(tmp_path, monkeypatch):
    store = _store(tmp_path)
    real_get = store._get_connection
    calls = {"n": 0}
    state = {"proxy": None}

    class _LockedBegin:
        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, *args):
            if sql.strip().upper().startswith("BEGIN"):
                exc = sqlite3.OperationalError("database table is locked")
                exc.sqlite_errorcode = 6   # SQLITE_LOCKED
                raise exc
            return self._conn.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._conn, name)

    def flaky_get(**kw):
        calls["n"] += 1
        conn = real_get(**kw)
        if state["proxy"] is None:
            state["proxy"] = _LockedBegin(conn)
            return state["proxy"]
        return conn

    monkeypatch.setattr(store, "_get_connection", flaky_get)
    with pytest.raises(sqlite3.OperationalError):
        _admit(store)
    assert calls["n"] == 1          # no retry: LOCKED fails with its own reason
    assert _rows(store.db_path, "admission_records") == []


# --- Budget gone: explicit failure, never a half admission ------------------

def test_admit_turn_budget_exhausted_when_commit_stays_busy(tmp_path, monkeypatch):
    store = _store(tmp_path)
    monkeypatch.setattr(dbretry, "INTERACTIVE_DEADLINE_SECONDS", 0.05)
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: None)
    real_get = store._get_connection
    state = {"proxy": None}

    def flaky_get(**kw):
        conn = real_get(**kw)
        if state["proxy"] is None:
            state["proxy"] = _Proxy(conn, commit_codes=[5] * 100000)
        return state["proxy"]

    monkeypatch.setattr(store, "_get_connection", flaky_get)
    with pytest.raises(dbretry.DbBudgetExhausted):
        _admit(store)
    assert state["proxy"].attempts["commit"] > 1
    assert _rows(store.db_path, "admission_records") == []


# --- MINOR-1: retry paths open connections with BUSY_TIMEOUT_SECONDS --------

def test_retry_paths_open_connections_with_busy_timeout(tmp_path, monkeypatch):
    store = _store(tmp_path)
    real_connect = sqlite3.connect
    timeouts = []

    def spy_connect(path, *args, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        return real_connect(path, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spy_connect)
    assert _admit(store) == (True, "admitted")
    assert timeouts and all(t == dbretry.BUSY_TIMEOUT_SECONDS for t in timeouts)

    timeouts.clear()
    assert store.complete_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                               ordinal=1, outcome="committed") is True
    assert timeouts and all(t == dbretry.BUSY_TIMEOUT_SECONDS for t in timeouts)