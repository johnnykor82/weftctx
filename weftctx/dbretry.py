"""SPEC-WEFTCTX-14 (C): one deadline per SQLite operation, retries with
backoff + jitter, and distinct outcomes for lock-class errors.

The incident mechanism (artifacts/orchestrator/2027-01-01-weftctx-db-lock-recon):
a writer stuck upgrading RESERVED -> PENDING -> EXCLUSIVE at ``commit()``
holds PENDING and starves every new connection, readers included. Retries
here are bounded by ONE operation deadline that covers the busy waits and
the repeat pauses (REQ-14-11). SQLITE_BUSY is retried; SQLITE_LOCKED,
SQLITE_FULL, SQLITE_IOERR and SQLITE_CORRUPT are distinct outcomes that
fail immediately with their own reason -- CORRUPT/IOERR are stop signals,
never a retry loop under a generic "locked" (REQ-14-13).

Log lines carry the process role, the operation stage, the SQLite error code
and the waited duration -- never event/record text (REQ-14-15).
"""

import logging
import random
import sqlite3
import time

logger = logging.getLogger(__name__)

# REQ-14-11 values (spec-fixed; module constants are the carrier).
INTERACTIVE_DEADLINE_SECONDS = 10.0
BACKGROUND_DEADLINE_SECONDS = 300.0
BUSY_TIMEOUT_SECONDS = 2.0
RETRY_PAUSE_MIN_SECONDS = 0.1
RETRY_PAUSE_MAX_SECONDS = 0.5

OUTCOME_BUSY = "busy"
OUTCOME_BUSY_SNAPSHOT = "busy_snapshot"
OUTCOME_LOCKED = "locked"
OUTCOME_FULL = "full"
OUTCOME_IOERR = "ioerr"
OUTCOME_CORRUPT = "corrupt"
OUTCOME_OTHER = "other"

RETRYABLE_OUTCOMES = frozenset({OUTCOME_BUSY, OUTCOME_BUSY_SNAPSHOT})

# SQLite primary result codes; extended codes carry the primary in the low
# byte (SQLITE_BUSY_SNAPSHOT = 517 = 5 | 0x200, SQLITE_LOCKED_SHAREDCACHE
# = 262 = 6 | 0x100).
_CODE_BUSY = 5
_CODE_BUSY_SNAPSHOT = 517
_CODE_LOCKED = 6
_CODE_FULL = 13
_CODE_IOERR = 10
_CODE_CORRUPT = frozenset({11, 26})


class DbBudgetExhausted(Exception):
    """The operation deadline is gone: an explicit failure, never a silent
    give-up (REQ-14-14: background work stays explicitly unfinished, an
    interactive turn prefers a fast fail over a hang)."""

    def __init__(self, role: str, stage: str, outcome: str, waited: float):
        super().__init__(
            f"sqlite budget exhausted: role={role} stage={stage} "
            f"outcome={outcome} waited={waited:.2f}s")
        self.role = role
        self.stage = stage
        self.outcome = outcome
        self.waited = waited


def error_code(exc: BaseException):
    """The SQLite result code of *exc* when this build exposes it."""
    return getattr(exc, "sqlite_errorcode", None)


def classify_error(exc: BaseException) -> str:
    """Map a sqlite3 error to its SPEC-WEFTCTX-14 outcome (REQ-14-13)."""
    code = error_code(exc)
    if isinstance(code, int):
        if code == _CODE_BUSY_SNAPSHOT:
            return OUTCOME_BUSY_SNAPSHOT
        primary = code & 0xFF
        if primary == _CODE_BUSY:
            return OUTCOME_BUSY
        if primary == _CODE_LOCKED:
            return OUTCOME_LOCKED
        if primary == _CODE_FULL:
            return OUTCOME_FULL
        if primary == _CODE_IOERR:
            return OUTCOME_IOERR
        if primary in _CODE_CORRUPT:
            return OUTCOME_CORRUPT
        return OUTCOME_OTHER
    # Builds without sqlite_errorcode: fall back to the message text.
    message = str(exc).lower()
    if "snapshot" in message:
        return OUTCOME_BUSY_SNAPSHOT
    if "database table is locked" in message:
        return OUTCOME_LOCKED
    if "database is locked" in message:
        return OUTCOME_BUSY
    if "full" in message:
        return OUTCOME_FULL
    if "i/o error" in message:
        return OUTCOME_IOERR
    if "corrupt" in message or "malformed" in message:
        return OUTCOME_CORRUPT
    return OUTCOME_OTHER


class OperationDeadline:
    """One deadline for one operation: busy waits and repeat pauses share it."""

    def __init__(self, budget_seconds: float, role: str):
        self.budget_seconds = float(budget_seconds)
        self.role = role
        self._started = time.monotonic()

    def waited(self) -> float:
        return time.monotonic() - self._started

    def remaining(self) -> float:
        return max(0.0, self.budget_seconds - self.waited())

    def expired(self) -> bool:
        return self.remaining() <= 0.0


def _pause_seconds() -> float:
    # REQ-14-11: 100-500 ms with jitter (the uniform spread is the jitter).
    return random.uniform(RETRY_PAUSE_MIN_SECONDS, RETRY_PAUSE_MAX_SECONDS)


def wait_before_retry(deadline: OperationDeadline, attempt: int, stage: str,
                      outcome: str, code=None) -> None:
    """Log one retry and sleep within the deadline; raise when it is gone."""
    waited = deadline.waited()
    logger.warning(
        "weftctx db retry: role=%s stage=%s outcome=%s code=%s attempt=%d waited=%.2fs",
        deadline.role, stage, outcome, code, attempt, waited)
    remaining = deadline.remaining()
    if remaining <= 0.0:
        raise DbBudgetExhausted(deadline.role, stage, outcome, waited)
    time.sleep(min(_pause_seconds(), remaining))


def commit_with_retry(conn, deadline: OperationDeadline,
                      stage: str = "commit") -> None:
    """REQ-14-12: SQLITE_BUSY at COMMIT -> repeat the COMMIT itself.

    A BUSY commit leaves the transaction active (SQLite semantics), so the
    inserts are NOT re-run -- only the commit is repeated, within one
    deadline. BUSY_SNAPSHOT is raised for the caller to roll back and retry
    the whole idempotent transaction; LOCKED/FULL/IOERR/CORRUPT/other fail
    immediately with their own reason.
    """
    attempt = 0
    while True:
        try:
            conn.commit()
            return
        except sqlite3.Error as exc:
            outcome = classify_error(exc)
            code = error_code(exc)
            if outcome != OUTCOME_BUSY:
                logger.error(
                    "weftctx db commit failed: role=%s stage=%s outcome=%s "
                    "code=%s waited=%.2fs",
                    deadline.role, stage, outcome, code, deadline.waited())
                raise
            attempt += 1
            wait_before_retry(deadline, attempt, stage, outcome, code)


def run_transaction(connect, body, deadline: OperationDeadline,
                    stage: str = "tx") -> None:
    """One idempotent transaction under one deadline (REQ-14-12).

    ``connect()`` opens the connection, ``body(conn)`` runs inside one
    BEGIN IMMEDIATE transaction and must be idempotent (CAS-checked or
    INSERT OR IGNORE writes). BUSY at BEGIN is retried; BUSY at commit is
    retried via :func:`commit_with_retry` (the COMMIT alone); BUSY_SNAPSHOT
    rolls back and re-runs ``body`` on a fresh snapshot; LOCKED/FULL/IOERR/
    CORRUPT raise immediately. CAS-shaped methods (admit_turn, complete_turn)
    keep their own rollback-then-retry shape and must not be wrapped here.
    """
    attempt = 0
    while True:
        conn = connect()
        try:
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                outcome = classify_error(exc)
                code = error_code(exc)
                if outcome == OUTCOME_BUSY:
                    attempt += 1
                    wait_before_retry(deadline, attempt, f"{stage}:begin",
                                      outcome, code)
                    continue
                raise
            try:
                body(conn)
                commit_with_retry(conn, deadline, f"{stage}:commit")
                return
            except sqlite3.Error as exc:
                outcome = classify_error(exc)
                code = error_code(exc)
                try:
                    conn.rollback()
                except sqlite3.Error:
                    pass
                if outcome == OUTCOME_BUSY_SNAPSHOT:
                    attempt += 1
                    wait_before_retry(deadline, attempt, stage, outcome, code)
                    continue
                raise
        finally:
            conn.close()