import dataclasses
import os
import sqlite3
import threading
import time
import uuid
import json
import hashlib
import datetime
import logging
import re
from typing import Optional, List, Dict, Any, Tuple, Sequence

try:
    from . import dbretry
except ImportError:  # imported as a top-level module (scripts/benchmark_audit.py)
    import dbretry

logger = logging.getLogger(__name__)

# Import sqlite_vec at module level
try:
    import sqlite_vec
    SQLITE_VEC_AVAILABLE = True
except ImportError:
    sqlite_vec = None
    SQLITE_VEC_AVAILABLE = False


def host_machine(host_meta: Any) -> str:
    """The machine label stored inside ``sessions.host_meta``; "" when none.

    Laptop sessions carry ``{"machine": "laptop"}`` (§20); sessions recorded
    on the server carry nothing, so their label stays as it was.
    """
    value = host_meta
    if isinstance(value, str):
        if not value.strip():
            return ""
        try:
            value = json.loads(value)
        except ValueError:
            return ""
    if not isinstance(value, dict):
        return ""
    machine = value.get("machine")
    return machine.strip() if isinstance(machine, str) else ""


# --- SPEC-WEFTCTX-14 (A): schema preparation outside agent cloning ---------
#
# "Prepare the database" (DDL + schema-version check) runs ONCE per process
# and schema version; "create an agent instance" (WeftCore.__deepcopy__) only
# reuses the verified PreparedSchema -- no DDL, no COUNT(*), no vec-schema
# access and no SQLite wait under the lifecycle lock (REQ-14-01). Different
# processes coordinate through the init marker next to the database instead
# of repeating DDL (REQ-14-03); a stale marker (version / dimension / file
# identity mismatch) is never accepted as success (REQ-14-04); transient BUSY
# is retried within the SPEC-WEFTCTX-14 C budget and only budget exhaustion
# fails, with an explicit reason (REQ-14-05).

SCHEMA_VERSION = 1

_INIT_MARKER_SUFFIX = ".init.json"
# A "preparing" marker older than this window (or from a dead pid) is taken
# over instead of waited on forever.
STALE_INIT_LOCK_SECONDS = 60.0

_PREPARED_SCHEMAS: Dict[Tuple[str, int], "PreparedSchema"] = {}
_PREPARED_CACHE_LOCK = threading.Lock()


@dataclasses.dataclass(frozen=True)
class PreparedSchema:
    """The verified storage configuration a clone may reuse.

    REQ-14-02: shared between clones -- so immutable (frozen). Connections,
    transactions and mutable state stay per-instance; only path/config and
    this verified initialization are shared.
    """

    db_path: str            # canonical (realpath) database path
    embedding_dim: int
    schema_version: int
    vec_available: bool
    vec_dim: Optional[int]
    journal_mode: str
    db_inode: int
    db_device: int
    prepared_at: str

    def validate_for(self, db_path: str, embedding_dim: int) -> None:
        """REQ-14-04: reuse only while the configuration still matches the
        storage -- canonical path, dimension, schema version and file
        identity. A swapped/missing database file or a version mismatch
        raises: a clone must not come up on unverified storage."""
        problems: List[str] = []
        if os.path.realpath(db_path) != self.db_path:
            problems.append("path")
        if int(embedding_dim) != self.embedding_dim:
            problems.append("embedding_dim")
        if self.schema_version != SCHEMA_VERSION:
            problems.append("schema_version")
        try:
            st = os.stat(db_path)
        except OSError:
            problems.append("db file missing")
        else:
            if (st.st_ino, st.st_dev) != (self.db_inode, self.db_device):
                problems.append("db file identity changed")
        if problems:
            raise ValueError(
                "prepared storage configuration is not valid for this "
                "database: " + ", ".join(problems))


def _init_marker_path(db_path: str) -> str:
    return db_path + _INIT_MARKER_SUFFIX


def _read_init_marker(db_path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(_init_marker_path(db_path), "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _marker_prepared(marker: Optional[Dict[str, Any]], db_path: str,
                     embedding_dim: int) -> bool:
    """A marker is usable only when it says 'prepared' for THIS schema
    version, THIS dimension and the CURRENT database file (REQ-14-03/04)."""
    if not marker or marker.get("status") != "prepared":
        return False
    if marker.get("schema_version") != SCHEMA_VERSION:
        return False
    if marker.get("embedding_dim") != int(embedding_dim):
        return False
    try:
        st = os.stat(db_path)
    except OSError:
        return False
    return (marker.get("db_inode") == st.st_ino
            and marker.get("db_device") == st.st_dev)


def _prepared_from_marker(marker: Dict[str, Any], db_path: str,
                          embedding_dim: int) -> PreparedSchema:
    return PreparedSchema(
        db_path=os.path.realpath(db_path),
        embedding_dim=int(embedding_dim),
        schema_version=int(marker["schema_version"]),
        vec_available=bool(marker.get("vec_available")),
        vec_dim=marker.get("vec_dim"),
        journal_mode=str(marker.get("journal_mode") or ""),
        db_inode=int(marker["db_inode"]),
        db_device=int(marker["db_device"]),
        prepared_at=str(marker.get("prepared_at") or ""),
    )


def _pid_alive(pid) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True   # PermissionError etc.: the process exists
    return True


def _lock_is_stale(marker: Optional[Dict[str, Any]]) -> bool:
    """True when no live process is preparing: no/garbage marker, or a
    'preparing' record past the stale window or from a dead pid."""
    if not marker:
        return True
    if marker.get("status") != "preparing":
        return False
    ts = marker.get("ts")
    if not isinstance(ts, (int, float)) or time.time() - ts > STALE_INIT_LOCK_SECONDS:
        return True
    pid = marker.get("pid")
    return not (isinstance(pid, int) and _pid_alive(pid))


def _acquire_init_lock(db_path: str, embedding_dim: int) -> bool:
    """O_EXCL-create the marker as 'preparing'; False when it already exists
    (another process prepares or has prepared)."""
    record = json.dumps({"status": "preparing", "pid": os.getpid(),
                         "ts": time.time()})
    try:
        fd = os.open(_init_marker_path(db_path), os.O_CREAT | os.O_EXCL
                     | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(record)
    return True


def _write_prepared_marker(db_path: str, prepared: PreparedSchema) -> None:
    record = {
        "status": "prepared",
        "pid": os.getpid(),
        "ts": time.time(),
        "schema_version": prepared.schema_version,
        "embedding_dim": prepared.embedding_dim,
        "vec_available": prepared.vec_available,
        "vec_dim": prepared.vec_dim,
        "journal_mode": prepared.journal_mode,
        "db_inode": prepared.db_inode,
        "db_device": prepared.db_device,
        "prepared_at": prepared.prepared_at,
    }
    path = _init_marker_path(db_path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(record, handle)
    os.replace(tmp, path)


def _abandon_init_lock(db_path: str) -> None:
    """Preparation failed: drop OUR OWN 'preparing' marker so others do not
    wait for a dead preparation (a marker of another pid is left alone)."""
    marker = _read_init_marker(db_path)
    if (marker and marker.get("status") == "preparing"
            and marker.get("pid") == os.getpid()):
        try:
            os.unlink(_init_marker_path(db_path))
        except OSError:
            pass


def _cache_prepared(key: Tuple[str, int], prepared: PreparedSchema) -> None:
    with _PREPARED_CACHE_LOCK:
        _PREPARED_SCHEMAS[key] = prepared


def _probe_vec(conn):
    """sqlite-vec availability + vec0 dimension, probed once per process and
    schema version (REQ-14-01): clones read these facts from the verified
    configuration instead of touching the vec schema."""
    if not SQLITE_VEC_AVAILABLE:
        return False, None
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("SELECT vec_version()").fetchone()
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name='vec_items'").fetchone()
        match = re.search(r"float\[(\d+)\]", row[0]) if row else None
        return True, (int(match.group(1)) if match else None)
    except Exception as exc:
        logger.warning("sqlite-vec probe failed: %s. Vector search will use "
                       "Python fallback.", exc)
        return False, None


def _apply_schema_version(conn) -> int:
    """Schema-version handshake (REQ-14-01/04): the database carries the
    version in ``PRAGMA user_version``; a version that cannot be confirmed
    as exactly SCHEMA_VERSION is an error, never a silent success."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version < SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version != SCHEMA_VERSION:
        raise RuntimeError(
            f"incompatible schema version {version} (expected {SCHEMA_VERSION})")
    return int(version)


def _prepare_schema(db_path: str, embedding_dim: int,
                    deadline: "dbretry.OperationDeadline") -> PreparedSchema:
    """Run the schema DDL and the one-time storage checks under ONE deadline
    (REQ-14-01): the former ``ContextStore._init_db`` body plus the schema
    version, the events COUNT(*) / WAL policy and the sqlite-vec probe.
    BUSY/BUSY_SNAPSHOT are retried within the deadline; LOCKED/FULL/IOERR/
    CORRUPT fail immediately with their own reason (REQ-14-13)."""
    attempt = 0
    while True:
        conn = sqlite3.connect(db_path, timeout=dbretry.BUSY_TIMEOUT_SECONDS)
        try:
            ContextStore._run_schema_ddl(conn, embedding_dim)
            conn.commit()
            schema_version = _apply_schema_version(conn)
            # WAL only for databases that never held events: switching a
            # populated database is an explicit, backed-up operation
            # (migrations.enable_wal).
            if conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0:
                conn.execute("PRAGMA journal_mode=WAL")
            journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0])
            vec_available, vec_dim = _probe_vec(conn)
            st = os.stat(db_path)
            return PreparedSchema(
                db_path=os.path.realpath(db_path),
                embedding_dim=embedding_dim,
                schema_version=schema_version,
                vec_available=vec_available,
                vec_dim=vec_dim,
                journal_mode=journal_mode,
                db_inode=st.st_ino,
                db_device=st.st_dev,
                prepared_at=datetime.datetime.now(
                    datetime.timezone.utc).isoformat())
        except sqlite3.Error as exc:
            outcome = dbretry.classify_error(exc)
            code = dbretry.error_code(exc)
            if outcome not in dbretry.RETRYABLE_OUTCOMES:
                logger.error(
                    "weftctx db prepare failed: role=store-init stage=ddl "
                    "outcome=%s code=%s waited=%.2fs",
                    outcome, code, deadline.waited())
                raise
            attempt += 1
            dbretry.wait_before_retry(deadline, attempt, "ddl", outcome, code)
        finally:
            conn.close()


def ensure_schema(db_path: str, embedding_dim: int, *, role: str = "store-init",
                  budget_seconds: Optional[float] = None) -> PreparedSchema:
    """Prepare the database schema once per process and schema version
    (REQ-14-01) and hand every later construction the same verified config.

    Processes that find another process preparing wait with the
    SPEC-WEFTCTX-14 C budget (REQ-14-03); transient BUSY is retried, and
    only budget exhaustion fails -- with an explicit reason (REQ-14-05).
    """
    embedding_dim = int(embedding_dim)
    key = (os.path.realpath(db_path), embedding_dim)
    with _PREPARED_CACHE_LOCK:
        cached = _PREPARED_SCHEMAS.get(key)
    if cached is not None:
        return cached

    deadline = dbretry.OperationDeadline(
        dbretry.INTERACTIVE_DEADLINE_SECONDS if budget_seconds is None
        else budget_seconds, role)
    attempt = 0
    while True:
        marker = _read_init_marker(db_path)
        if _marker_prepared(marker, db_path, embedding_dim):
            prepared = _prepared_from_marker(marker, db_path, embedding_dim)
            _cache_prepared(key, prepared)
            return prepared
        if (marker is not None and marker.get("status") == "preparing"
                and not _lock_is_stale(marker)):
            # Another live process is preparing: wait with budget C, then loop.
            attempt += 1
            dbretry.wait_before_retry(deadline, attempt, "init-wait",
                                      dbretry.OUTCOME_BUSY, None)
            continue
        # No marker, a stale preparing lock, or an outdated prepared marker:
        # clear what is not a live lock and try to take over. (A process that
        # creates a fresh lock between this read and the unlink only causes
        # duplicated idempotent DDL -- the marker write stays atomic.)
        try:
            os.unlink(_init_marker_path(db_path))
        except OSError:
            pass
        if _acquire_init_lock(db_path, embedding_dim):
            try:
                prepared = _prepare_schema(db_path, embedding_dim, deadline)
                _write_prepared_marker(db_path, prepared)
                _cache_prepared(key, prepared)
                return prepared
            except BaseException:
                _abandon_init_lock(db_path)
                raise
        # The lock already existed (another process took it first): re-read
        # and loop.
        continue


class ContextStore:
    """Manages the SQLite database for the context engine plugin."""

    def __init__(self, db_path: str, embedding_dim: int = 1024,
                 prepared_schema: Optional[PreparedSchema] = None):
        self.db_path = db_path
        self.embedding_dim = int(embedding_dim)
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if prepared_schema is not None:
            # REQ-14-04: a clone reuses only a VERIFIED configuration; a
            # stale version, a swapped file or another dimension is an error
            # outward (the host falls back as it always has).
            prepared_schema.validate_for(db_path, self.embedding_dim)
            self._prepared_schema = prepared_schema
        else:
            self._prepared_schema = ensure_schema(db_path, self.embedding_dim)

    @property
    def prepared_schema(self) -> Optional[PreparedSchema]:
        """The verified storage configuration this store was built from."""
        return self._prepared_schema

    def _get_connection(self, load_vec: bool = False, timeout: float = 5.0):
        conn = sqlite3.connect(self.db_path, timeout=timeout)
        conn.row_factory = sqlite3.Row
        if load_vec and SQLITE_VEC_AVAILABLE:
            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
            except Exception:
                pass
        return conn

    @staticmethod
    def _run_schema_ddl(conn, embedding_dim: int):
        """SPEC-WEFTCTX-14 (REQ-14-01): the schema DDL -- run ONCE per
        process and schema version by ensure_schema, never by an agent
        clone. Creates tables if they don't exist."""
        # First, create tables that don't depend on vec0
        cursor = conn.cursor()

        # Sessions table (Change 2.2)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            parent_id TEXT NULL,
            interface TEXT NOT NULL,
            label TEXT NULL,
            created_at TEXT NOT NULL,
            last_active TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active'
        )
        """)

        columns = {r[1] for r in conn.execute("PRAGMA table_info(sessions)")}
        for column in ("agent", "cwd", "host_meta"):
            if column not in columns:
                conn.execute(f"ALTER TABLE sessions ADD COLUMN {column} TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_agent ON sessions(agent)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_cwd_active "
                     "ON sessions(cwd,last_active)")

        # Session lineage — tracks compression chain (old_session → new_session)
        # When Hermes compresses, it creates a new session. This table lets us
        # find all ancestor sessions so retrieval can search across the full history.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS session_lineage (
            old_session_id TEXT NOT NULL,
            new_session_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (old_session_id, new_session_id)
        )
        """)

        # Events table (Component 1)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            segment_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            type TEXT NOT NULL, -- user_message, assistant_message, tool_call, tool_output
            role TEXT NOT NULL, -- user, assistant, tool
            content TEXT,
            tool_name TEXT NULL,
            tool_input TEXT NULL, -- JSON
            token_estimate INTEGER DEFAULT 0
        )
        """)

        columns = {r[1] for r in conn.execute("PRAGMA table_info(events)")}
        if "tool_call_id" not in columns:
            conn.execute("ALTER TABLE events ADD COLUMN tool_call_id TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_events_session_segment_time "
                     "ON events(session_id,segment_id,timestamp)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_events_session_time "
                     "ON events(session_id,timestamp)")

        # Embedding Index (Component 2 + Change 1)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS embedding_index (
            event_id TEXT NOT NULL,
            segment_id TEXT NOT NULL,
            embedding BLOB NOT NULL, -- stored as bytes
            token_count INTEGER,
            type TEXT,
            embedding_model_id TEXT NOT NULL,
            PRIMARY KEY (event_id, embedding_model_id)
        )
        """)

        # Vector index for fast similarity search (optional — requires sqlite-vec)
        if SQLITE_VEC_AVAILABLE:
            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
                cursor.execute(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_items USING vec0(
                    embedding float[{embedding_dim}]
                );
                """)
            except Exception as _vec_err:
                logger.warning(f"vec0 not available: {_vec_err}. Vector search will use Python fallback.")
        else:
            logger.info("sqlite-vec Python package not available. Skipping vec0 table creation.")

        # Mapping table to link vec_items.rowid with event_id
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS vec_items_meta (
            rowid INTEGER PRIMARY KEY,
            event_id TEXT NOT NULL,
            embedding_model_id TEXT NOT NULL,
            segment_id TEXT NOT NULL
        );
        """)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_vec_meta_event_model "
                       "ON vec_items_meta(event_id,embedding_model_id)")

        # Execution State (Component 3)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS execution_state (
            session_id TEXT PRIMARY KEY,
            state_json TEXT NOT NULL, -- JSON blob
            updated_at TEXT NOT NULL
        )
        """)

        # Execution Graph (Component 5b)
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS execution_graph (
            from_event_id TEXT NOT NULL,
            to_event_id TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            session_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (from_event_id, to_event_id)
        )
        """)

        # State history — append-only log of execution_state snapshots so the
        # agent can review past goals via get_goal_history(). Sized at ~100B per
        # row (goal + current_step strings); negligible even on long sessions.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS state_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            goal TEXT,
            current_step TEXT,
            intent_label TEXT,
            decisions_added_json TEXT
        )
        """)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_state_history_session "
            "ON state_history(session_id, timestamp)"
        )

        # 0.6 sawtooth (additive): one row per assembly cycle. `snapshot_json`
        # (frozen P0/P1 bytes, anchor, budget) is written once at the rebuild;
        # `progress_json` (host message ids already sent, last call time,
        # calibration) advances on every call of the cycle.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS assembly_state (
            session_id TEXT NOT NULL,
            cycle_id INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            reason TEXT NOT NULL,
            snapshot_json TEXT NOT NULL,
            progress_json TEXT NOT NULL,
            PRIMARY KEY (session_id, cycle_id)
        )
        """)
        # Bytes a host message was first sent with (turn header prepended, or an
        # emergency truncation) — replayed verbatim on later calls of the cycle.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS message_overrides (
            session_id TEXT NOT NULL,
            cycle_id INTEGER NOT NULL,
            message_key TEXT NOT NULL,
            kind TEXT NOT NULL,
            message_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (session_id, cycle_id, message_key)
        )
        """)

        # SPEC-WEFTCTX-10: cycle-scoped ledger of model-visible context keys
        # (`context_event_ids` + ordinary-message prefix-key hashes). Additive
        # table (no existing table is altered); reset + seed on a completed
        # rebuild, appended on every actual recall injection. `kind='cycle'`
        # marks an active ledger for the cycle (old cycles have no rows).
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS cycle_context_events (
            profile_id TEXT NOT NULL,
            host_scope TEXT NOT NULL,
            session_id TEXT NOT NULL,
            cycle_id INTEGER NOT NULL,
            kind TEXT NOT NULL,
            ledger_key TEXT NOT NULL,
            source TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (profile_id, host_scope, session_id, cycle_id, kind, ledger_key)
        )
        """)

        # Host lifecycle markers (compaction, clear, session_end, ...) emitted
        # by non-Hermes writers; payload is JSON.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS host_markers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            ts TEXT NOT NULL,
            payload TEXT NULL
        )
        """)
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_host_markers_session "
            "ON host_markers(session_id, ts)"
        )

        # Byte/line cursor for tailing a host inbox file.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS inbox_progress (
            inbox_file TEXT PRIMARY KEY,
            byte_offset INTEGER NOT NULL DEFAULT 0,
            lines_done INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL
        )
        """)

        # SPEC-WEFTCTX-05 C7: durable admission / freeze / bound / generation CAS.
        # One row per admitted turn (freeze: the opportunity; bound_json: the
        # frozen attach decision bound at the INITIAL admission). The admit row
        # and its bound decision are written in ONE transaction (admit_turn).
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS admission_records (
            profile_id TEXT NOT NULL,
            host_scope TEXT NOT NULL,
            session_id TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            uid TEXT NOT NULL,
            predecessor_uid TEXT NULL,
            turn_id TEXT NOT NULL,
            source_mode TEXT NOT NULL,
            opportunity TEXT NOT NULL,
            outcome TEXT NULL,
            bound_json TEXT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (profile_id, host_scope, session_id, ordinal)
        )
        """)
        # Durable gate position: the monotonic ordinal counter (never resets on
        # restart -- a restored gate requires the strict +1 successor), the
        # committed head, and the once-per-head prepared markers.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS admission_meta (
            profile_id TEXT NOT NULL,
            host_scope TEXT NOT NULL,
            session_id TEXT NOT NULL,
            last_ordinal INTEGER NULL,
            committed_ordinal INTEGER NOT NULL DEFAULT -1,
            committed_uid TEXT NULL,
            prepared_json TEXT NOT NULL DEFAULT '{}',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (profile_id, host_scope, session_id)
        )
        """)
        # Confirmed materialization commits, keyed by the CAS generation token:
        # the SAME generation commits idempotently (no duplicate rows on
        # retry/resume); a DIFFERENT payload under one generation is a conflict.
        cursor.execute("""
        CREATE TABLE IF NOT EXISTS admission_generations (
            profile_id TEXT NOT NULL,
            host_scope TEXT NOT NULL,
            session_id TEXT NOT NULL,
            generation_id TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            bound_uid TEXT NOT NULL,
            cycle_id INTEGER NOT NULL,
            status TEXT NOT NULL,
            override_json TEXT NOT NULL,
            override_sha TEXT NOT NULL,
            acl_revision INTEGER NOT NULL,
            forget_revision INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (profile_id, host_scope, session_id, generation_id)
        )
        """)
        # The commit, the events COUNT(*) / WAL policy, the schema-version
        # handshake and the vec probe live in _prepare_schema (one deadline,
        # once per process and schema version).

    # --- Sawtooth assembly state (0.6) ---

    def save_assembly_cycle(self, session_id: str, cycle_id: int, reason: str,
                            snapshot: Dict[str, Any], progress: Dict[str, Any]) -> None:
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO assembly_state "
                "(session_id, cycle_id, created_at, reason, snapshot_json, progress_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, cycle_id, datetime.datetime.now(datetime.timezone.utc).isoformat(), reason,
                 json.dumps(snapshot, ensure_ascii=False, sort_keys=True),
                 json.dumps(progress, ensure_ascii=False, sort_keys=True)))
            conn.commit()
        finally:
            conn.close()

    def update_assembly_progress(self, session_id: str, cycle_id: int, progress: Dict[str, Any]) -> None:
        conn = self._get_connection()
        try:
            conn.execute(
                "UPDATE assembly_state SET progress_json=? WHERE session_id=? AND cycle_id=?",
                (json.dumps(progress, ensure_ascii=False, sort_keys=True), session_id, cycle_id))
            conn.commit()
        finally:
            conn.close()

    def load_latest_assembly_cycle(self, session_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT cycle_id, reason, created_at, snapshot_json, progress_json FROM assembly_state "
                "WHERE session_id=? ORDER BY cycle_id DESC LIMIT 1", (session_id,)).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        return {"cycle_id": row["cycle_id"], "reason": row["reason"], "created_at": row["created_at"],
                "snapshot": json.loads(row["snapshot_json"]), "progress": json.loads(row["progress_json"])}

    def save_message_override(self, session_id: str, cycle_id: int, message_key: str,
                              kind: str, message: Dict[str, Any]) -> None:
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT OR IGNORE INTO message_overrides "
                "(session_id, cycle_id, message_key, kind, message_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, cycle_id, message_key, kind, json.dumps(message, ensure_ascii=False),
                 datetime.datetime.now(datetime.timezone.utc).isoformat()))
            conn.commit()
        finally:
            conn.close()

    def load_message_overrides(self, session_id: str, cycle_id: int) -> Dict[str, Dict[str, Any]]:
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT message_key, message_json FROM message_overrides WHERE session_id=? AND cycle_id=?",
                (session_id, cycle_id)).fetchall()
        finally:
            conn.close()
        return {r["message_key"]: json.loads(r["message_json"]) for r in rows}

    # --- SPEC-WEFTCTX-10: cycle context ledger (context_event_ids) ---
    #
    # Keys are `event_id` (kind='event') and SHA-256 hashes of the prefix-key
    # `role + first 500 chars` (kind='prefix'); full event texts are never
    # duplicated here. Scope is (profile_id, host_scope, session_id, cycle_id).

    def replace_cycle_context_events(self, profile_id: str, host_scope: str, session_id: str,
                                     cycle_id: int, *, event_ids=(),
                                     prefix_keys=(), source: str) -> None:
        """Completed-rebuild reset + seed: drop the previous cycle's ledger rows
        for this session and insert the new cycle's keys (plus the active-cycle
        marker) in ONE transaction."""
        now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
        rows = [("event", str(e), source) for e in dict.fromkeys(event_ids or ()) if e]
        rows += [("prefix", str(k), source) for k in dict.fromkeys(prefix_keys or ()) if k]
        rows.append(("cycle", "1", source))
        conn = self._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "DELETE FROM cycle_context_events "
                "WHERE profile_id=? AND host_scope=? AND session_id=?",
                (profile_id, host_scope, session_id))
            conn.executemany(
                "INSERT OR IGNORE INTO cycle_context_events "
                "(profile_id, host_scope, session_id, cycle_id, kind, ledger_key, source, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(profile_id, host_scope, session_id, int(cycle_id), kind, key, src, now)
                 for kind, key, src in rows])
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def append_cycle_context_events(self, profile_id: str, host_scope: str, session_id: str,
                                    cycle_id: int, *, event_ids=(),
                                    prefix_keys=(), source: str) -> None:
        """Append actually-injected/visible keys to the CURRENT cycle's ledger
        (idempotent: one row per key per cycle)."""
        rows = [("event", str(e)) for e in dict.fromkeys(event_ids or ()) if e]
        rows += [("prefix", str(k)) for k in dict.fromkeys(prefix_keys or ()) if k]
        if not rows:
            return
        now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
        conn = self._get_connection()
        try:
            conn.executemany(
                "INSERT OR IGNORE INTO cycle_context_events "
                "(profile_id, host_scope, session_id, cycle_id, kind, ledger_key, source, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(profile_id, host_scope, session_id, int(cycle_id), kind, key, source, now)
                 for kind, key in rows])
            conn.commit()
        finally:
            conn.close()

    def load_cycle_context_events(self, profile_id: str, host_scope: str,
                                  session_id: str, cycle_id: int) -> Dict[str, Any]:
        """Read the ledger of one (profile, host scope, session, cycle).
        ``active`` is True only when rows exist (the rebuild marker or keys);
        cycles created before the ledger (or with no completed rebuild) return
        active=False -> callers must stay conservative and suppress nothing."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT kind, ledger_key FROM cycle_context_events "
                "WHERE profile_id=? AND host_scope=? AND session_id=? AND cycle_id=?",
                (profile_id, host_scope, session_id, int(cycle_id))).fetchall()
        finally:
            conn.close()
        event_ids, prefix_keys = set(), set()
        for r in rows:
            if r["kind"] == "event":
                event_ids.add(r["ledger_key"])
            elif r["kind"] == "prefix":
                prefix_keys.add(r["ledger_key"])
        return {"active": bool(rows), "event_ids": event_ids, "prefix_keys": prefix_keys}

    # --- SPEC-WEFTCTX-05 C7: durable admission / freeze / bound / generation CAS ---
    #
    # The durable atomic CAS behind weftctx.admission.StoreBackedGate. Multi-table
    # transactions follow the reassign_session pattern (explicit BEGIN IMMEDIATE,
    # commit at the end, rollback on error). The store is AUTHORITATIVE: the pure
    # in-memory AdmissionGate is a decision layer kept in sync, never the other
    # way round. Identity is (profile_id, host_scope, session_id) -- rows never
    # cross profiles/sessions.

    @staticmethod
    def _c7_revision_valid(rev: Any) -> bool:
        """A trustworthy ACL/forget revision: a non-bool int >= 0 (same rule as
        prepare_attach._revision_valid; duplicated here so the store stays
        standalone). UNKNOWN/None/str/bool are NOT valid -> fail closed."""
        return isinstance(rev, int) and not isinstance(rev, bool) and rev >= 0

    def admit_turn(self, *, profile_id: str, host_scope: str, session_id: str,
                   ordinal: int, uid: str, predecessor_uid: Optional[str],
                   turn_id: str, source_mode: str, opportunity: str,
                   bound: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        """Atomic durable admission: the admit record (freeze: the opportunity)
        AND its bound packet decision land in ONE BEGIN IMMEDIATE transaction --
        a restart can never observe a half admission (atomic freeze+bind).

        1:1 ordinal/UID CAS, the same rules as the pure AdmissionGate: a retry
        of the same ordinal+uid is idempotent (``already_admitted``) but metadata
        must not drift (``retry_metadata_mismatch``); a different uid at the same
        ordinal is ``ordinal_uid_conflict``; a uid never reappears at another
        ordinal (``uid_reused_different_ordinal``); once a durable position
        exists, the next admission must be the strict +1 successor
        (``ordinal_not_successor``); the predecessor must equal the uid admitted
        at ordinal-1 when that record is available (``wrong_predecessor``).
        Returns ``(admitted, reason)``.

        SPEC-WEFTCTX-14 (REQ-14-12): CAS-shaped -- rollback-then-retry under
        ONE deadline, the same shape as complete_turn. BUSY at BEGIN repeats
        the BEGIN; BUSY at commit repeats the COMMIT (not the inserts);
        BUSY_SNAPSHOT rolls back and re-runs the whole idempotent transaction
        -- every CAS check re-reads the durable admission_records, so a retry
        of an admission that DID land converges to ``already_admitted`` and
        the record is never frozen twice. LOCKED/FULL/IOERR/CORRUPT fail
        immediately with their own reason."""
        deadline = dbretry.OperationDeadline(
            dbretry.INTERACTIVE_DEADLINE_SECONDS, "store-admit")
        attempt = 0
        while True:
            # MINOR-1: the connection busy timeout matches BUSY_TIMEOUT_SECONDS
            # so one attempt cannot outwait the operation deadline.
            conn = self._get_connection(timeout=dbretry.BUSY_TIMEOUT_SECONDS)
            try:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                except sqlite3.Error as exc:
                    outcome_cls = dbretry.classify_error(exc)
                    code = dbretry.error_code(exc)
                    if outcome_cls == dbretry.OUTCOME_BUSY:
                        attempt += 1
                        dbretry.wait_before_retry(deadline, attempt,
                                                  "admit-turn:begin",
                                                  outcome_cls, code)
                        continue
                    raise
                try:
                    now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
                    meta = conn.execute(
                        "SELECT last_ordinal FROM admission_meta WHERE profile_id=? AND host_scope=? AND session_id=?",
                        (profile_id, host_scope, session_id)).fetchone()
                    rec = conn.execute(
                        "SELECT uid, predecessor_uid, turn_id, source_mode FROM admission_records "
                        "WHERE profile_id=? AND host_scope=? AND session_id=? AND ordinal=?",
                        (profile_id, host_scope, session_id, ordinal)).fetchone()
                    if rec is not None:
                        if rec["uid"] == uid:
                            if (rec["predecessor_uid"] != predecessor_uid or rec["turn_id"] != turn_id
                                    or rec["source_mode"] != source_mode):
                                conn.rollback()
                                return False, "retry_metadata_mismatch"
                            conn.rollback()
                            return False, "already_admitted"  # idempotent retry; no re-freeze
                        conn.rollback()
                        return False, "ordinal_uid_conflict"
                    seen = conn.execute(
                        "SELECT ordinal FROM admission_records "
                        "WHERE profile_id=? AND host_scope=? AND session_id=? AND uid=?",
                        (profile_id, host_scope, session_id, uid)).fetchone()
                    if seen is not None:
                        conn.rollback()
                        return False, "uid_reused_different_ordinal"
                    last = meta["last_ordinal"] if meta is not None else None
                    if last is not None and ordinal != last + 1:
                        conn.rollback()
                        return False, "ordinal_not_successor"
                    prior = conn.execute(
                        "SELECT uid FROM admission_records "
                        "WHERE profile_id=? AND host_scope=? AND session_id=? AND ordinal=?",
                        (profile_id, host_scope, session_id, ordinal - 1)).fetchone()
                    if prior is not None and prior["uid"] != predecessor_uid:
                        conn.rollback()
                        return False, "wrong_predecessor"
                    conn.execute(
                        "INSERT INTO admission_records (profile_id, host_scope, session_id, ordinal, uid, "
                        "predecessor_uid, turn_id, source_mode, opportunity, outcome, bound_json, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)",
                        (profile_id, host_scope, session_id, ordinal, uid, predecessor_uid, turn_id,
                         source_mode, opportunity,
                         json.dumps(bound, ensure_ascii=False, sort_keys=True) if bound is not None else None,
                         now))
                    conn.execute(
                        "INSERT INTO admission_meta (profile_id, host_scope, session_id, last_ordinal, "
                        "committed_ordinal, committed_uid, prepared_json, updated_at) "
                        "VALUES (?, ?, ?, ?, -1, NULL, '{}', ?) "
                        "ON CONFLICT(profile_id, host_scope, session_id) DO UPDATE SET "
                        "last_ordinal=excluded.last_ordinal, updated_at=excluded.updated_at",
                        (profile_id, host_scope, session_id, ordinal, now))
                    dbretry.commit_with_retry(conn, deadline, "admit-turn:commit")
                    return True, "admitted"
                except sqlite3.Error as exc:
                    outcome_cls = dbretry.classify_error(exc)
                    code = dbretry.error_code(exc)
                    try:
                        conn.rollback()
                    except sqlite3.Error:
                        pass
                    if outcome_cls == dbretry.OUTCOME_BUSY_SNAPSHOT:
                        attempt += 1
                        dbretry.wait_before_retry(deadline, attempt,
                                                  "admit-turn", outcome_cls, code)
                        continue
                    raise
            finally:
                conn.close()

    def complete_turn(self, *, profile_id: str, host_scope: str, session_id: str,
                      ordinal: int, outcome: str) -> bool:
        """Record how an admitted turn resolved -- TERMINAL IMMUTABLE, in one
        transaction (record outcome + committed-head advance together). The same
        outcome repeated is idempotent (True); a conflicting outcome is denied
        (False). Only ``committed`` advances the committed head, and an old
        completion never regresses it. False for an unknown ordinal.

        SPEC-WEFTCTX-14 (REQ-14-09/12): CAS-shaped -- rollback-then-retry
        under ONE deadline. BUSY at BEGIN repeats the BEGIN; BUSY at commit
        repeats the COMMIT (not the whole transaction); BUSY_SNAPSHOT rolls
        back and re-runs the whole idempotent transaction on a fresh snapshot.
        Every attempt re-reads the durable ``admission_records.outcome``, so a
        retry of an outcome that DID land (commit committed, the client saw an
        error) converges to the idempotent True -- the committed head is never
        advanced twice. LOCKED/FULL/IOERR/CORRUPT fail immediately."""
        deadline = dbretry.OperationDeadline(
            dbretry.INTERACTIVE_DEADLINE_SECONDS, "store-complete")
        attempt = 0
        while True:
            # MINOR-1: the connection busy timeout matches BUSY_TIMEOUT_SECONDS
            # so one attempt cannot outwait the operation deadline.
            conn = self._get_connection(timeout=dbretry.BUSY_TIMEOUT_SECONDS)
            try:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                except sqlite3.Error as exc:
                    outcome_cls = dbretry.classify_error(exc)
                    code = dbretry.error_code(exc)
                    if outcome_cls == dbretry.OUTCOME_BUSY:
                        attempt += 1
                        dbretry.wait_before_retry(deadline, attempt,
                                                  "complete-turn:begin",
                                                  outcome_cls, code)
                        continue
                    raise
                try:
                    rec = conn.execute(
                        "SELECT outcome FROM admission_records "
                        "WHERE profile_id=? AND host_scope=? AND session_id=? AND ordinal=?",
                        (profile_id, host_scope, session_id, ordinal)).fetchone()
                    if rec is None:
                        conn.rollback()
                        return False
                    if rec["outcome"] is not None:
                        same = outcome == rec["outcome"]
                        conn.rollback()
                        return same
                    conn.execute(
                        "UPDATE admission_records SET outcome=? "
                        "WHERE profile_id=? AND host_scope=? AND session_id=? AND ordinal=?",
                        (outcome, profile_id, host_scope, session_id, ordinal))
                    if outcome == "committed":
                        meta = conn.execute(
                            "SELECT committed_ordinal, committed_uid FROM admission_meta "
                            "WHERE profile_id=? AND host_scope=? AND session_id=?",
                            (profile_id, host_scope, session_id)).fetchone()
                        if meta is None or ordinal > (meta["committed_ordinal"] if meta else -1):
                            uid = conn.execute(
                                "SELECT uid FROM admission_records "
                                "WHERE profile_id=? AND host_scope=? AND session_id=? AND ordinal=?",
                                (profile_id, host_scope, session_id, ordinal)).fetchone()["uid"]
                            now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
                            conn.execute(
                                "UPDATE admission_meta SET committed_ordinal=?, committed_uid=?, updated_at=? "
                                "WHERE profile_id=? AND host_scope=? AND session_id=?",
                                (ordinal, uid, now, profile_id, host_scope, session_id))
                    dbretry.commit_with_retry(conn, deadline, "complete-turn:commit")
                    return True
                except sqlite3.Error as exc:
                    outcome_cls = dbretry.classify_error(exc)
                    code = dbretry.error_code(exc)
                    try:
                        conn.rollback()
                    except sqlite3.Error:
                        pass
                    if outcome_cls == dbretry.OUTCOME_BUSY_SNAPSHOT:
                        attempt += 1
                        dbretry.wait_before_retry(deadline, attempt,
                                                  "complete-turn", outcome_cls, code)
                        continue
                    raise
            finally:
                conn.close()

    def mark_prepared(self, *, profile_id: str, host_scope: str, session_id: str,
                      ordinal: int, fingerprint: str,
                      uid: Optional[str] = None) -> bool:
        """No duplicate prepare: accept ONLY the confirmed committed head
        (matching UID), once. A noncommitted / cancelled / failed / unknown /
        stale ordinal gets no job. Atomic with the head read (one transaction)."""
        conn = self._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            meta = conn.execute(
                "SELECT committed_ordinal, committed_uid, prepared_json FROM admission_meta "
                "WHERE profile_id=? AND host_scope=? AND session_id=?",
                (profile_id, host_scope, session_id)).fetchone()
            if meta is None or meta["committed_ordinal"] != ordinal:
                conn.rollback()
                return False                              # not the committed head -> no job
            if uid is not None and uid != meta["committed_uid"]:
                conn.rollback()
                return False                              # UID mismatch -> no job
            prepared = json.loads(meta["prepared_json"])
            if str(ordinal) in prepared:
                conn.rollback()
                return False                              # already prepared (once)
            prepared[str(ordinal)] = fingerprint
            now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
            conn.execute(
                "UPDATE admission_meta SET prepared_json=?, updated_at=? "
                "WHERE profile_id=? AND host_scope=? AND session_id=?",
                (json.dumps(prepared, ensure_ascii=False, sort_keys=True), now,
                 profile_id, host_scope, session_id))
            conn.commit()
            return True
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def load_admission_state(self, *, profile_id: str, host_scope: str,
                             session_id: str) -> Optional[Dict[str, Any]]:
        """Restore snapshot for a restarted gate (AdmissionGate.from_dict shape):
        the durable position (last_ordinal -> seeded +1 CAS), the committed head,
        the per-head prepared markers and every admission record with its frozen
        bound decision. None when nothing was ever admitted for this identity."""
        conn = self._get_connection()
        try:
            meta = conn.execute(
                "SELECT last_ordinal, committed_ordinal, committed_uid, prepared_json "
                "FROM admission_meta WHERE profile_id=? AND host_scope=? AND session_id=?",
                (profile_id, host_scope, session_id)).fetchone()
            if meta is None:
                return None
            rows = conn.execute(
                "SELECT ordinal, uid, predecessor_uid, turn_id, source_mode, opportunity, "
                "outcome, bound_json FROM admission_records "
                "WHERE profile_id=? AND host_scope=? AND session_id=? ORDER BY ordinal",
                (profile_id, host_scope, session_id)).fetchall()
        finally:
            conn.close()
        records, seen_uids = [], {}
        for r in rows:
            rd = {"ordinal": r["ordinal"], "uid": r["uid"],
                  "predecessor_uid": r["predecessor_uid"], "turn_id": r["turn_id"],
                  "source_mode": r["source_mode"], "opportunity": r["opportunity"],
                  "outcome": r["outcome"]}
            if r["bound_json"] is not None:
                rd["bound"] = json.loads(r["bound_json"])
            records.append(rd)
            seen_uids[r["uid"]] = r["ordinal"]
        return {"profile_id": profile_id, "host_scope": host_scope, "session_id": session_id,
                "last_ordinal": meta["last_ordinal"],
                "committed_ordinal": meta["committed_ordinal"],
                "committed_uid": meta["committed_uid"],
                "prepared": json.loads(meta["prepared_json"]),
                "records": records, "seen_uids": seen_uids}

    def confirm_generation(self, *, profile_id: str, host_scope: str, session_id: str,
                           ordinal: int, generation_id: str, bound_uid: str, cycle_id: int,
                           status: str, override: Dict[str, Any],
                           acl_revision: Any, forget_revision: Any) -> Tuple[bool, str]:
        """Atomic durable CONFIRMED commit (the C7 CAS): the generation check, the
        revision re-check and the materialization insert are ONE BEGIN IMMEDIATE
        transaction -- generation/revision are atomic with materialization
        (AC-05-33d), and a retry/resume re-checks them.

        Fail closed (no canonical write) on: an invalid generation/revision
        (``revision_invalid``); no admission record for the ordinal
        (``not_admitted`` -- a late attach after readiness has no admission to
        commit against); a frozen opportunity (``opportunity_frozen``); a bound
        decision that was not a success or bound a different generation
        (``stale_generation`` -- the prepare/attach race never applies a stale
        generation); bound authority revisions different from the presented ones
        (``revision_changed``); a different payload already committed under the
        same generation (``generation_conflict``). The SAME generation with the
        SAME payload commits idempotently (``already_committed``, no duplicate
        row). Otherwise the row is inserted and ``(True, "committed")`` returned.
        """
        if not isinstance(generation_id, str) or not generation_id:
            return False, "revision_invalid"
        if not (self._c7_revision_valid(acl_revision) and self._c7_revision_valid(forget_revision)):
            return False, "revision_invalid"
        override_json = json.dumps(override, ensure_ascii=False, sort_keys=True)
        override_sha = hashlib.sha256(override_json.encode("utf-8")).hexdigest()
        conn = self._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")
            rec = conn.execute(
                "SELECT uid, outcome, bound_json FROM admission_records "
                "WHERE profile_id=? AND host_scope=? AND session_id=? AND ordinal=?",
                (profile_id, host_scope, session_id, ordinal)).fetchone()
            if rec is None:
                conn.rollback()
                return False, "not_admitted"
            if rec["bound_json"] is None:
                conn.rollback()
                return False, "opportunity_frozen"
            bound = json.loads(rec["bound_json"])
            if bound.get("status") not in ("full", "partial"):
                conn.rollback()
                return False, "stale_generation"          # the bound decision failed
            if bound.get("generation") != generation_id:
                conn.rollback()
                return False, "stale_generation"          # a stale generation never applies
            authority = bound.get("authority")
            if authority is not None:
                if (authority.get("acl_revision") != acl_revision
                        or authority.get("forget_revision") != forget_revision):
                    conn.rollback()
                    return False, "revision_changed"
            existing = conn.execute(
                "SELECT override_sha FROM admission_generations "
                "WHERE profile_id=? AND host_scope=? AND session_id=? AND generation_id=?",
                (profile_id, host_scope, session_id, generation_id)).fetchone()
            if existing is not None:
                same = existing["override_sha"] == override_sha
                conn.rollback()
                return (True, "already_committed") if same else (False, "generation_conflict")
            now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO admission_generations (profile_id, host_scope, session_id, "
                "generation_id, ordinal, bound_uid, cycle_id, status, override_json, "
                "override_sha, acl_revision, forget_revision, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (profile_id, host_scope, session_id, generation_id, ordinal, bound_uid,
                 cycle_id, status, override_json, override_sha, acl_revision, forget_revision, now))
            conn.commit()
            return True, "committed"
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def load_generation(self, *, profile_id: str, host_scope: str, session_id: str,
                        generation_id: str) -> Optional[Dict[str, Any]]:
        """The confirmed materialization committed under a CAS generation
        (None when nothing was committed). Used by retry/resume re-validation."""
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT generation_id, ordinal, bound_uid, cycle_id, status, override_json, "
                "acl_revision, forget_revision, created_at FROM admission_generations "
                "WHERE profile_id=? AND host_scope=? AND session_id=? AND generation_id=?",
                (profile_id, host_scope, session_id, generation_id)).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        return {"generation_id": row["generation_id"], "ordinal": row["ordinal"],
                "bound_uid": row["bound_uid"], "cycle_id": row["cycle_id"],
                "status": row["status"], "override": json.loads(row["override_json"]),
                "acl_revision": row["acl_revision"], "forget_revision": row["forget_revision"],
                "created_at": row["created_at"]}

    def fetch_events_by_ids(self, event_ids: Sequence) -> Dict[str, Dict[str, Any]]:
        """Batched ref resolution (AC-05-33a): the cached event ids resolve with
        ONE batch SELECT -- never N per-id queries. Ids that are absent (revoked/
        deleted) are simply missing from the result (the caller drops them ->
        partial attach, the attach itself never fails on them, AC-05-33b)."""
        ids = [str(e) for e in dict.fromkeys(event_ids or ()) if e]
        if not ids:
            return {}
        placeholders = ",".join("?" * len(ids))
        conn = self._get_connection()
        try:
            rows = conn.execute(
                f"SELECT id, session_id, segment_id, timestamp, type, role, content "
                f"FROM events WHERE id IN ({placeholders})", ids).fetchall()
        finally:
            conn.close()
        return {r["id"]: {"event_id": r["id"], "session_id": r["session_id"],
                          "segment_id": r["segment_id"], "timestamp": r["timestamp"],
                          "type": r["type"], "role": r["role"], "content": r["content"]}
                for r in rows}

    # --- Session Methods ---

    def create_session(self, session_id: str, interface: str, parent_id: Optional[str] = None,
                       agent: Optional[str] = None, cwd: Optional[str] = None,
                       host_meta: Optional[Dict[str, Any]] = None):
        now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
        conn = self._get_connection()
        conn.execute(
            "INSERT OR IGNORE INTO sessions (session_id, parent_id, interface, created_at, last_active, status, agent, cwd, host_meta) "
            "VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?)",
            (session_id, parent_id, interface, now, now, agent, cwd,
             json.dumps(host_meta, ensure_ascii=False) if isinstance(host_meta, dict) else host_meta)
        )
        conn.commit()
        conn.close()

    def get_session_sources(self, session_ids) -> Dict[str, Dict[str, Any]]:
        """Return {session_id: {'agent', 'cwd', 'interface'[, 'machine']}}.

        Rows without an agent label predate multi-agent support and are
        Hermes's. Unknown ids are simply absent from the result. ``machine`` is
        present only for sessions recorded on a laptop (§20).
        """
        ids = [sid for sid in dict.fromkeys(session_ids or []) if sid]
        if not ids:
            return {}
        sources: Dict[str, Dict[str, Any]] = {}
        conn = self._get_connection()
        try:
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    f"SELECT session_id, agent, cwd, interface, host_meta FROM sessions "
                    f"WHERE session_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    entry = {
                        "agent": row["agent"] or "hermes",
                        "cwd": row["cwd"],
                        "interface": row["interface"],
                    }
                    machine = host_machine(row["host_meta"])
                    if machine:
                        entry["machine"] = machine
                    sources[row["session_id"]] = entry
        finally:
            conn.close()
        return sources

    # --- Event Methods ---

    @staticmethod
    def make_event_id(session_id: str, msg_index: int, role: str, content: str,
                      sub_index: int = 0) -> str:
        """Deterministic event_id derived from (session, message position, role, content).

        Same logical message produces the same id on re-ingest, so INSERT OR IGNORE
        on the events table makes ingest idempotent — critical for session resume
        after gateway restart, where Hermes may hand us the same buffer twice.

        sub_index disambiguates assistant messages with multiple tool_calls
        (one message → many events).
        """
        h = hashlib.sha256()
        h.update(session_id.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(msg_index).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(sub_index).encode("utf-8"))
        h.update(b"\x00")
        h.update((role or "").encode("utf-8"))
        h.update(b"\x00")
        h.update((content or "").encode("utf-8"))
        return h.hexdigest()

    def existing_event_id(self, event_ids: List[str], session_id: str) -> Optional[str]:
        conn = self._get_connection()
        try:
            for event_id in event_ids:
                if conn.execute("SELECT 1 FROM events WHERE id=? AND session_id=?",
                                (event_id, session_id)).fetchone():
                    return event_id
            return None
        finally:
            conn.close()

    def session_exists(self, session_id: str) -> Optional[str]:
        """Returns the session's status string if present in the sessions table,
        else None. Used to distinguish a truly fresh session_id from one that's
        being resumed after gateway restart."""
        conn = self._get_connection()
        row = conn.execute(
            "SELECT status FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        conn.close()
        return row["status"] if row else None

    def latest_segment_id(self, session_id: str) -> Optional[str]:
        """Returns segment_id of the most recent event in the given session,
        or None if the session has no events."""
        conn = self._get_connection()
        row = conn.execute(
            "SELECT segment_id FROM events WHERE session_id = ? "
            "ORDER BY timestamp DESC, rowid DESC LIMIT 1",
            (session_id,)
        ).fetchone()
        conn.close()
        return row["segment_id"] if row else None

    def reactivate_session(self, session_id: str) -> None:
        """Mark a session as 'active' again — used when resuming a session
        previously closed/compressed at gateway shutdown.

        After lazy session creation (A0), it is normal for the row to be
        absent here (e.g. fresh resume of a session_id that was never
        materialized). The UPDATE is a silent no-op in that case — we
        intentionally do not warn, because add_event() will UPSERT the row
        the moment a real event arrives.
        """
        conn = self._get_connection()
        conn.execute(
            "UPDATE sessions SET status='active', last_active=? WHERE session_id=?",
            (datetime.datetime.now(tz=datetime.timezone.utc).isoformat(), session_id)
        )
        conn.commit()
        conn.close()

    def get_session_stats(self, session_id: str) -> Dict[str, Any]:
        """B1: aggregate cheap counters for a session — used by the adaptive
        memory hint and surfaced through get_execution_state so the LLM has
        a concrete sense of how much context lives outside the active window.

        Returns a dict with: total_events, total_segments, events_by_type,
        first_event_ts, last_event_ts, compressed_ancestors_count.
        Empty/zero values when the session has no events yet.
        """
        conn = self._get_connection()
        try:
            agg = conn.execute(
                "SELECT COUNT(*) AS n, COUNT(DISTINCT segment_id) AS segs, "
                "MIN(timestamp) AS first_ts, MAX(timestamp) AS last_ts "
                "FROM events WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            by_type_rows = conn.execute(
                "SELECT type, COUNT(*) AS n FROM events WHERE session_id = ? GROUP BY type",
                (session_id,),
            ).fetchall()
            ancestors = conn.execute(
                "SELECT COUNT(*) AS n FROM session_lineage WHERE new_session_id = ?",
                (session_id,),
            ).fetchone()
        finally:
            conn.close()
        events_by_type = {r["type"]: int(r["n"]) for r in by_type_rows} if by_type_rows else {}
        return {
            "total_events": int(agg["n"]) if agg and agg["n"] else 0,
            "total_segments": int(agg["segs"]) if agg and agg["segs"] else 0,
            "events_by_type": events_by_type,
            "first_event_ts": agg["first_ts"] if agg else None,
            "last_event_ts": agg["last_ts"] if agg else None,
            "compressed_ancestors_count": int(ancestors["n"]) if ancestors else 0,
        }

    def get_lineage_chain(self, session_id: str) -> List[str]:
        """Return every session id in the same conversation thread as
        `session_id` — i.e. follow `session_lineage` backwards to the root
        AND forwards to the tip, then return the unique set as a list.

        Why this exists: after a long conversation WeftCtx accumulates
        a chain S0 → S1 → ... → Sn where reassign_session has moved all
        events forward. `self.session_id` may point at any middle node
        (e.g. immediately after a compression boundary, before the next
        compress() lands new events under the latest node), so a query
        keyed on the literal session_id misses everything. The chain is
        the right unit of "the current conversation".

        Returns at least [session_id] even if the lineage table has no
        rows for this id. Order is unspecified; callers should not rely
        on it.
        """
        if not session_id:
            return []
        seen = {session_id}
        # Walk backwards to ancestors.
        frontier = [session_id]
        conn = self._get_connection()
        try:
            while frontier:
                next_frontier: List[str] = []
                for sid in frontier:
                    rows = conn.execute(
                        "SELECT old_session_id FROM session_lineage WHERE new_session_id = ?",
                        (sid,),
                    ).fetchall()
                    for r in rows:
                        ancestor = r["old_session_id"]
                        if ancestor and ancestor not in seen:
                            seen.add(ancestor)
                            next_frontier.append(ancestor)
                frontier = next_frontier
            # Walk forwards to descendants.
            frontier = [session_id]
            while frontier:
                next_frontier = []
                for sid in frontier:
                    rows = conn.execute(
                        "SELECT new_session_id FROM session_lineage WHERE old_session_id = ?",
                        (sid,),
                    ).fetchall()
                    for r in rows:
                        descendant = r["new_session_id"]
                        if descendant and descendant not in seen:
                            seen.add(descendant)
                            next_frontier.append(descendant)
                frontier = next_frontier
        finally:
            conn.close()
        return list(seen)

    def find_last_active_session(self, exclude_session_id: Optional[str] = None,
                                 agent: Optional[str] = None) -> Optional[str]:
        """Return the session_id of the most recently active session (status='active')
        whose id is not `exclude_session_id`. Used by drift recovery after a
        process restart: when the plugin starts cold (self.session_id is None)
        and Hermes hands it a brand-new session id, this lets us find the
        previous live session and reassign its events instead of orphaning them.

        With `agent`, only sessions of that agent are considered ('hermes' for
        unlabeled legacy rows) — a shared database must not hand another
        agent's session to the caller.

        Returns None if no other active session exists.
        """
        conn = self._get_connection()
        try:
            sql = "SELECT session_id FROM sessions WHERE status='active'"
            params = []
            if exclude_session_id:
                sql += " AND session_id != ?"
                params.append(exclude_session_id)
            if agent is not None:
                sql += " AND COALESCE(agent,'hermes') = ?"
                params.append(agent)
            row = conn.execute(sql + " ORDER BY last_active DESC LIMIT 1", params).fetchone()
            return row["session_id"] if row else None
        finally:
            conn.close()

    def count_events(self, session_id: str) -> int:
        """Cheap count of events in a session (used by adaptive memory hint
        threshold and by external callers checking session emptiness)."""
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM events WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row["n"]) if row else 0
        finally:
            conn.close()

    def delete_empty_sessions(self, min_age_seconds: int = 86400) -> int:
        """Remove phantom sessions: rows in `sessions` that have NO events,
        are not compression-rollover children (parent_id IS NULL), and were
        last touched more than `min_age_seconds` ago.

        The age cutoff protects:
          * sessions just created and about to receive their first event,
          * compression rollovers whose first reassign happens shortly after
            the row appears.

        Returns the number of rows deleted.
        """
        cutoff_iso = (
            datetime.datetime.now(tz=datetime.timezone.utc)
            - datetime.timedelta(seconds=int(min_age_seconds))
        ).isoformat()
        conn = self._get_connection()
        try:
            cur = conn.execute(
                "DELETE FROM sessions "
                "WHERE parent_id IS NULL "
                "  AND last_active < ? "
                "  AND NOT EXISTS ("
                "      SELECT 1 FROM events e WHERE e.session_id = sessions.session_id"
                "  )",
                (cutoff_iso,),
            )
            conn.commit()
            return cur.rowcount or 0
        finally:
            conn.close()

    def add_event(self, session_id: str, segment_id: str, event_type: str, role: str,
                  content: str, tool_name: Optional[str] = None, tool_input: Optional[Dict] = None,
                  token_estimate: int = 0, event_id: Optional[str] = None,
                  tool_call_id: Optional[str] = None,
                  session_meta: Optional[Dict[str, Any]] = None,
                  timestamp: Optional[str] = None) -> Tuple[str, bool]:
        """Insert an event. If event_id is provided (deterministic), uses
        INSERT OR IGNORE and returns (event_id, inserted_flag) — inserted_flag
        is False when the row already existed (idempotent re-ingest).

        Without event_id, falls back to a fresh uuid4 (legacy behavior) and
        always returns inserted_flag=True.

        ``timestamp`` (ISO 8601) is the time of the host event behind this
        row — a turn is ingested at its Stop, and history is imported long
        after the fact, so "now" is only the fallback. The lazy `sessions`
        row takes it for created_at/last_active; an existing row keeps its
        created_at and only moves last_active forward.
        """
        if event_id is None:
            event_id = str(uuid.uuid4())
            sql = """INSERT INTO events (id, session_id, segment_id, timestamp, type, role, content, tool_name, tool_input, token_estimate, tool_call_id)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""
        else:
            sql = """INSERT OR IGNORE INTO events (id, session_id, segment_id, timestamp, type, role, content, tool_name, tool_input, token_estimate, tool_call_id)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""
        now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
        if isinstance(timestamp, str) and timestamp:
            now = timestamp

        conn = self._get_connection()
        # Lazy session row: materialize sessions row in the SAME transaction as
        # the first event. Guarantees the invariant "sessions row exists ⇔ at
        # least one event exists (or it is a compression rollover)".
        # Without this, callers that skipped create_session() would write events
        # whose session_id has no parent row.
        meta = session_meta or {}
        host_meta = meta.get("host_meta")
        conn.execute(
            "INSERT OR IGNORE INTO sessions "
            "(session_id, parent_id, interface, created_at, last_active, status, agent, cwd, host_meta) "
            "VALUES (?, NULL, ?, ?, ?, 'active', ?, ?, ?)",
            (session_id, meta.get("interface") or "unknown", now, now, meta.get("agent"),
             meta.get("cwd"),
             json.dumps(host_meta, ensure_ascii=False) if isinstance(host_meta, dict) else host_meta),
        )
        # Refresh last_active on every event so resume picks the right tail.
        # Never rewind: an imported event older than the row's last activity
        # leaves it as is (max(last_active, event time)).
        conn.execute(
            "UPDATE sessions SET last_active=? WHERE session_id=? AND last_active<?",
            (now, session_id, now),
        )
        cur = conn.execute(
            sql,
            (event_id, session_id, segment_id, now, event_type, role, content, tool_name,
             json.dumps(tool_input) if tool_input else None, token_estimate, tool_call_id)
        )
        inserted = cur.rowcount > 0
        conn.commit()
        conn.close()
        return event_id, inserted

    # --- State Methods ---

    def save_state(self, session_id: str, state_dict: Dict[str, Any]):
        now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
        conn = self._get_connection()
        conn.execute(
            """INSERT OR REPLACE INTO execution_state (session_id, state_json, updated_at) VALUES (?, ?, ?)""",
            (session_id, json.dumps(state_dict), now)
        )
        conn.commit()
        conn.close()

    def commit_state(self, session_id: str, state_dict: Dict[str, Any]) -> None:
        """Atomically write execution_state AND append a state_history snapshot
        in a single transaction (A4). Replaces the prior two-call pattern of
        save_state + append_state_history, which committed independently and
        could leave execution_state without a matching history row (or vice
        versa) on crash.

        History-append rule combines two conditions:

        1. **Diff-driven append** (legacy): write a row when (goal,
           current_step, intent_label) differ from the previous row. This
           still catches every real state change.

        2. **Keepalive append** (Fix B): in real sessions the goal is set
           from the first user_message and never changes, so condition (1)
           never fires after turn 1 and state_history stays empty for the
           rest of the conversation — get_goal_history returns ``[]`` and
           A3 crash-recovery has nothing to recover from. Force an append
           if the last row is older than `keepalive_seconds` (default 120s)
           OR if `last_tool` changed (a cheap proxy for "the agent did
           anything since the last snapshot").
        """
        if not state_dict:
            return
        goal = state_dict.get("goal") or None
        current_step = state_dict.get("current_step") or None
        enrichment = state_dict.get("enrichment") or {}
        intent_label = enrichment.get("intent_label") or None
        decisions = enrichment.get("decisions") or []
        decisions_json = (
            json.dumps(decisions, ensure_ascii=False) if decisions else None
        )
        last_tool = state_dict.get("last_tool") or None
        keepalive_seconds = 120
        now_dt = datetime.datetime.now(tz=datetime.timezone.utc)
        now = now_dt.isoformat()
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO execution_state "
                "(session_id, state_json, updated_at) VALUES (?, ?, ?)",
                (session_id, json.dumps(state_dict), now),
            )
            prev = conn.execute(
                "SELECT timestamp, goal, current_step, intent_label, "
                "       decisions_added_json "
                "FROM state_history "
                "WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            diff_changed = not (
                prev
                and prev["goal"] == goal
                and prev["current_step"] == current_step
                and prev["intent_label"] == intent_label
            )
            keepalive_due = False
            activity_since_prev = False
            if prev is not None and not diff_changed:
                # Time-based keepalive.
                try:
                    prev_ts = datetime.datetime.fromisoformat(prev["timestamp"])
                    age = (now_dt - prev_ts).total_seconds()
                    if age >= keepalive_seconds:
                        keepalive_due = True
                except Exception:
                    pass
                # Activity-based keepalive: any event landed in this session
                # since the previous snapshot. Catches tool_call, tool_output,
                # assistant_message — anything that proves progress was made.
                # state_history must reflect "did anything happen" granularly
                # enough for get_goal_history and A3 crash-recovery to be
                # useful; otherwise it stays at a single row for hours.
                try:
                    activity_row = conn.execute(
                        "SELECT 1 FROM events "
                        "WHERE session_id = ? AND timestamp > ? LIMIT 1",
                        (session_id, prev["timestamp"]),
                    ).fetchone()
                    if activity_row:
                        activity_since_prev = True
                except Exception:
                    pass
            should_append = diff_changed or keepalive_due or activity_since_prev
            if should_append:
                conn.execute(
                    "INSERT INTO state_history "
                    "(session_id, timestamp, goal, current_step, intent_label, decisions_added_json) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (session_id, now, goal, current_step, intent_label, decisions_json),
                )
            conn.commit()
        except Exception as e:
            logger.warning(f"commit_state failed for {session_id}: {e}")
            conn.rollback()
        finally:
            conn.close()

    def load_state(self, session_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_connection()
        row = conn.execute("SELECT state_json FROM execution_state WHERE session_id = ?", (session_id,)).fetchone()
        conn.close()
        if row:
            return json.loads(row['state_json'])
        return None

    # --- Embedding Methods ---
    # Note: add_embedding is now handled entirely by EmbeddingIndex to avoid duplication.
    # This method is kept for backward compatibility but delegates to the indexer.
    def add_embedding(self, event_id: str, segment_id: str, embedding: bytes, model_id: str, token_count: int, event_type: str):
        """Legacy delegate — embedding writes are handled by EmbeddingIndex."""
        conn = self._get_connection()
        try:
            conn.execute(
                """INSERT OR REPLACE INTO embedding_index
                (event_id, segment_id, embedding, embedding_model_id, token_count, type)
                VALUES (?, ?, ?, ?, ?, ?)""",
                (event_id, segment_id, embedding, model_id, token_count, event_type)
            )
            conn.commit()
        except Exception as e:
            logger.error(f"Failed to store embedding metadata: {e}")
        finally:
            conn.close()

    def get_latest_compressed_session(self, current_session_id: str) -> Optional[str]:
        """Find the most recent ancestor session that was compressed into current.
        Walks the lineage chain backwards to find the root compressed session."""
        conn = self._get_connection()
        try:
            # Find direct parent
            row = conn.execute(
                "SELECT old_session_id FROM session_lineage WHERE new_session_id = ? ORDER BY created_at DESC LIMIT 1",
                (current_session_id,)
            ).fetchone()
            if row:
                return row[0]
            return None
        finally:
            conn.close()

    def reassign_session(self, old_session_id: str, new_session_id: str,
                         interface: str = "unknown") -> int:
        """Move all data from old_session_id to new_session_id (compression
        inheritance). Atomically also materializes the `sessions` row for
        new_session_id (parent_id=old_session_id) and marks old as
        'compressed'. Returns total number of updated rows across all tables.

        Atomicity (A1): the new sessions row, the lineage record, and the
        old-session status update are all in the SAME transaction as the
        events/graph/state UPDATEs. A SIGKILL between them no longer leaves
        events under a session_id with no parent row.

        Cycle rejection (Fix D): if a lineage row already exists in the
        opposite direction (new_session_id → old_session_id), this call is
        a rollback / round-trip — the events are already under
        new_session_id from the previous reassign, and writing the reverse
        lineage row would create a cycle. Return 0 and skip without
        modifying any table.
        """
        if not old_session_id or not new_session_id or old_session_id == new_session_id:
            return 0
        # Fix D: refuse to create a reverse-edge cycle in session_lineage.
        # See tests/diagnostic/reproduce_state_bugs.py, scenario D.
        check_conn = self._get_connection()
        try:
            reverse = check_conn.execute(
                "SELECT 1 FROM session_lineage "
                "WHERE old_session_id = ? AND new_session_id = ? LIMIT 1",
                (new_session_id, old_session_id),
            ).fetchone()
        finally:
            check_conn.close()
        if reverse:
            logger.info(
                f"reassign_session: refusing rollback {old_session_id} -> {new_session_id} "
                f"(reverse lineage already exists)."
            )
            return 0
        conn = self._get_connection()
        total = 0
        try:
            conn.execute("BEGIN IMMEDIATE")
            now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
            # Materialize sessions row for new_session_id FIRST so any FK-like
            # check or subsequent reader sees a consistent state.
            inherited = conn.execute(
                "SELECT agent, cwd, host_meta FROM sessions WHERE session_id = ?",
                (old_session_id,),
            ).fetchone()
            conn.execute(
                "INSERT OR IGNORE INTO sessions "
                "(session_id, parent_id, interface, created_at, last_active, status, agent, cwd, host_meta) "
                "VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?)",
                (new_session_id, old_session_id, interface, now, now,
                 inherited["agent"] if inherited else None,
                 inherited["cwd"] if inherited else None,
                 inherited["host_meta"] if inherited else None),
            )
            # Scope all metadata updates through the moved event IDs. A substring
            # match on metadata alone can rewrite a completely unrelated session.
            segments = [r[0] for r in conn.execute(
                "SELECT DISTINCT segment_id FROM events WHERE session_id=?", (old_session_id,))]
            occupied = {r[0] for r in conn.execute(
                "SELECT DISTINCT segment_id FROM events WHERE session_id=?", (new_session_id,))}
            mapping = {}
            numeric = re.compile(r"^seg_" + re.escape(new_session_id) + r"_(\d+)$")
            counter = max([int(m.group(1)) for value in occupied
                           if (m := numeric.match(value))] or [0])
            prefix = f"seg_{old_session_id}_"
            for segment in segments:
                suffix = segment[len(prefix):] if segment.startswith(prefix) else "legacy1"
                target = f"seg_{new_session_id}_{suffix}"
                if target in occupied:
                    counter += 1
                    target = f"seg_{new_session_id}_{counter}"
                    while target in occupied:
                        counter += 1
                        target = f"seg_{new_session_id}_{counter}"
                occupied.add(target)
                match = numeric.match(target)
                if match:
                    counter = max(counter, int(match.group(1)))
                mapping[segment] = target
            conn.execute("CREATE TEMP TABLE segment_rebind_map "
                         "(source TEXT PRIMARY KEY,target TEXT NOT NULL)")
            conn.executemany("INSERT INTO segment_rebind_map VALUES (?,?)", mapping.items())
            for table in ("embedding_index", "vec_items_meta"):
                conn.execute(f"UPDATE {table} SET segment_id=(SELECT m.target FROM events e "
                             f"JOIN segment_rebind_map m ON m.source=e.segment_id WHERE e.id={table}.event_id "
                             "AND e.session_id=?) WHERE event_id IN "
                             "(SELECT id FROM events WHERE session_id=?)",
                             (old_session_id, old_session_id))
            conn.execute("UPDATE events SET segment_id=(SELECT target FROM segment_rebind_map "
                         "WHERE source=events.segment_id) WHERE session_id=?", (old_session_id,))
            cur = conn.execute("UPDATE events SET session_id=? WHERE session_id=?",
                               (new_session_id, old_session_id))
            total += cur.rowcount or 0
            cur = conn.execute("UPDATE execution_graph SET session_id=? WHERE session_id=?",
                               (new_session_id, old_session_id))
            total += cur.rowcount or 0
            saved = conn.execute("SELECT state_json FROM execution_state WHERE session_id=?",
                                 (old_session_id,)).fetchone()
            if saved:
                state = json.loads(saved[0])
                state["session_id"] = new_session_id
                state["segment_id"] = mapping.get(state.get("segment_id"), state.get("segment_id"))
                conn.execute("DELETE FROM execution_state WHERE session_id=?", (old_session_id,))
                conn.execute("INSERT OR REPLACE INTO execution_state VALUES (?,?,?)",
                             (new_session_id, json.dumps(state), now))
                total += 1
            conn.execute("UPDATE state_history SET session_id=? WHERE session_id=?",
                         (new_session_id, old_session_id))
            # Record lineage
            conn.execute("INSERT OR IGNORE INTO session_lineage (old_session_id, new_session_id, created_at) VALUES (?, ?, ?)",
                        (old_session_id, new_session_id, now))
            # Update sessions table — mark old as compressed, keep for reference
            conn.execute("UPDATE sessions SET status = 'compressed', last_active = ? WHERE session_id = ?",
                        (now, old_session_id))
            conn.commit()
            logger.info(f"Reassigned session {old_session_id} -> {new_session_id}: {total} rows updated")
        except Exception as e:
            logger.error(f"Failed to reassign session: {e}")
            conn.rollback()
            raise
        finally:
            conn.close()
        return total

    def get_recent_turns(self, session_id: str, turns: int = 5) -> List[Dict[str, Any]]:
        """B7: return the last N user turns plus all events that followed
        each user message until the next one. Each turn entry groups
        user_message + subsequent assistant/tool events in chronological
        order so the LLM gets a clean "what happened N turns ago" view
        without having to walk events one by one.
        """
        turns = max(1, int(turns))
        conn = self._get_connection()
        try:
            user_rows = conn.execute(
                "SELECT id, timestamp FROM events "
                "WHERE session_id = ? AND type = 'user_message' "
                "ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                (session_id, turns),
            ).fetchall()
            user_rows = list(reversed(user_rows))  # chronological order
            if not user_rows:
                return []
            user_ts = [r["timestamp"] for r in user_rows]
            # Boundaries: each turn spans [user_ts[i], user_ts[i+1]); the
            # last turn spans [user_ts[-1], +∞).
            out: List[Dict[str, Any]] = []
            for i, start_ts in enumerate(user_ts):
                end_ts = user_ts[i + 1] if i + 1 < len(user_ts) else None
                if end_ts is not None:
                    rows = conn.execute(
                        "SELECT id, type, role, content, tool_name, timestamp, segment_id "
                        "FROM events WHERE session_id = ? AND timestamp >= ? AND timestamp < ? "
                        "ORDER BY timestamp, rowid",
                        (session_id, start_ts, end_ts),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT id, type, role, content, tool_name, timestamp, segment_id "
                        "FROM events WHERE session_id = ? AND timestamp >= ? "
                        "ORDER BY timestamp, rowid",
                        (session_id, start_ts),
                    ).fetchall()
                events = []
                for r in rows:
                    content = r["content"] or ""
                    if len(content) > 600:
                        content = content[:600] + "…"
                    events.append({
                        "event_id": r["id"],
                        "type": r["type"],
                        "role": r["role"],
                        "tool_name": r["tool_name"],
                        "timestamp": r["timestamp"],
                        "segment_id": r["segment_id"],
                        "content": content,
                    })
                out.append({
                    "turn_index": i + 1,
                    "user_timestamp": start_ts,
                    "events": events,
                })
            return out
        finally:
            conn.close()

    def get_recent_events(self, session_id: str, limit: int = 6) -> List[Dict[str, Any]]:
        """Fetch recent events for a session."""
        conn = self._get_connection()
        cursor = conn.execute(
            """SELECT id, type, role, content, tool_name, timestamp
            FROM events
            WHERE session_id = ?
            ORDER BY timestamp DESC, rowid DESC LIMIT ?""",
            (session_id, limit)
        )
        rows = cursor.fetchall()
        conn.close()

        events = []
        for row in rows:
            events.append({
                "id": row["id"],
                "type": row["type"],
                "role": row["role"],
                "content": row["content"],
                "tool_name": row["tool_name"],
                "timestamp": row["timestamp"]
            })
        return list(reversed(events)) # Return in chronological order

    # --- State History (append-only log of execution_state snapshots) ---

    def append_state_history(self, session_id: str, state_dict: Dict[str, Any]) -> None:
        """Append a snapshot row to state_history. Skips no-op writes where
        goal+current_step+intent_label are unchanged from the previous row —
        the enricher fires every N turns and would otherwise spam duplicates."""
        if not state_dict:
            return
        goal = state_dict.get("goal") or None
        current_step = state_dict.get("current_step") or None
        enrichment = state_dict.get("enrichment") or {}
        intent_label = enrichment.get("intent_label") or None
        decisions = enrichment.get("decisions") or []
        decisions_json = json.dumps(decisions, ensure_ascii=False) if decisions else None

        conn = self._get_connection()
        try:
            prev = conn.execute(
                "SELECT goal, current_step, intent_label FROM state_history "
                "WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                (session_id,)
            ).fetchone()
            if prev and prev["goal"] == goal and prev["current_step"] == current_step \
                    and prev["intent_label"] == intent_label:
                return
            now = datetime.datetime.now(tz=datetime.timezone.utc).isoformat()
            conn.execute(
                "INSERT INTO state_history (session_id, timestamp, goal, current_step, "
                "intent_label, decisions_added_json) VALUES (?, ?, ?, ?, ?, ?)",
                (session_id, now, goal, current_step, intent_label, decisions_json)
            )
            conn.commit()
        except Exception as e:
            logger.warning(f"append_state_history failed: {e}")
        finally:
            conn.close()

    def get_state_history(self, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Return the most recent state_history rows for a session, oldest-first."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT timestamp, goal, current_step, intent_label, decisions_added_json "
                "FROM state_history WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, int(limit))
            ).fetchall()
        finally:
            conn.close()
        out = []
        for r in reversed(rows):
            decisions = []
            if r["decisions_added_json"]:
                try:
                    decisions = json.loads(r["decisions_added_json"])
                except Exception:
                    decisions = []
            out.append({
                "timestamp": r["timestamp"],
                "goal": r["goal"],
                "current_step": r["current_step"],
                "intent_label": r["intent_label"],
                "decisions": decisions,
            })
        return out

    def get_recent_unique_goals(self, session_id: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Last N distinct goals (most recent unique goal strings, chronological).
        Used to inject [GOAL TRAIL] into the system prompt every turn."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT timestamp, goal FROM state_history "
                "WHERE session_id = ? AND goal IS NOT NULL AND goal != '' "
                "ORDER BY id DESC",
                (session_id,)
            ).fetchall()
        finally:
            conn.close()
        seen = set()
        out: List[Dict[str, Any]] = []
        for r in rows:
            g = r["goal"]
            if g in seen:
                continue
            seen.add(g)
            out.append({"timestamp": r["timestamp"], "goal": g})
            if len(out) >= int(limit):
                break
        return list(reversed(out))

    # --- Host markers and inbox progress (universal memory) ---

    def add_host_marker(self, session_id: str, kind: str, ts: str,
                        payload: Optional[Dict[str, Any]] = None) -> None:
        """Insert one lifecycle marker unless (session, kind, ts) already exists.

        Replaying a queue file re-emits the same markers with the original
        envelope timestamp, so the no-op branch keeps a retry idempotent.
        """
        data = None if payload is None else json.dumps(payload, ensure_ascii=False)
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT INTO host_markers (session_id, kind, ts, payload) "
                "SELECT ?, ?, ?, ? WHERE NOT EXISTS ("
                "  SELECT 1 FROM host_markers WHERE session_id=? AND kind=? AND ts=?)",
                (session_id, kind, ts, data, session_id, kind, ts))
            conn.commit()
        finally:
            conn.close()

    def list_host_markers(self, session_id: str) -> List[Dict[str, Any]]:
        """Markers of one session, oldest first."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT kind, ts, payload FROM host_markers "
                "WHERE session_id=? ORDER BY ts, id", (session_id,)).fetchall()
        finally:
            conn.close()
        markers = []
        for row in rows:
            payload = row["payload"]
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except ValueError:
                    pass
            markers.append({"kind": row["kind"], "ts": row["ts"], "payload": payload})
        return markers

    def set_session_status(self, session_id: str, status: str) -> None:
        """Set the status of an existing session; unknown sessions are a no-op."""
        conn = self._get_connection()
        try:
            conn.execute(
                "UPDATE sessions SET status=?, last_active=? WHERE session_id=?",
                (status, datetime.datetime.now(tz=datetime.timezone.utc).isoformat(), session_id))
            conn.commit()
        finally:
            conn.close()

    def get_inbox_progress(self, inbox_file: str) -> Dict[str, int]:
        """Bytes and lines consumed from one queue file; zeros when never read."""
        conn = self._get_connection()
        try:
            row = conn.execute(
                "SELECT byte_offset, lines_done FROM inbox_progress WHERE inbox_file=?",
                (inbox_file,)).fetchone()
        finally:
            conn.close()
        if not row:
            return {"byte_offset": 0, "lines_done": 0}
        return {"byte_offset": int(row["byte_offset"]), "lines_done": int(row["lines_done"])}

    def set_inbox_progress(self, inbox_file: str, byte_offset: int, lines_done: int) -> None:
        conn = self._get_connection()
        try:
            conn.execute(
                "INSERT OR REPLACE INTO inbox_progress "
                "(inbox_file, byte_offset, lines_done, updated_at) VALUES (?, ?, ?, ?)",
                (inbox_file, int(byte_offset), int(lines_done),
                 datetime.datetime.now(tz=datetime.timezone.utc).isoformat()))
            conn.commit()
        finally:
            conn.close()

    def delete_inbox_progress(self, inbox_file: str) -> None:
        """Forget one queue file; used when its fully processed file is removed."""
        conn = self._get_connection()
        try:
            conn.execute("DELETE FROM inbox_progress WHERE inbox_file=?", (inbox_file,))
            conn.commit()
        finally:
            conn.close()

    # --- Segment manifest (used by list_segments tool) ---

    def list_segments(self, session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Aggregate per-segment stats for the given session.

        B3: for each segment we now return events_by_type (so the LLM can see
        whether a segment is conversation-heavy or tool-heavy at a glance),
        goal_at_end (the last goal recorded in state_history while this
        segment was active), and topic_tags from current execution_state
        enrichment (still session-wide in the current schema; per-segment
        topic_tags would need a schema change).
        """
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT segment_id, COUNT(*) AS n, MIN(timestamp) AS first_ts, "
                "MAX(timestamp) AS last_ts FROM events WHERE session_id = ? "
                "GROUP BY segment_id ORDER BY last_ts DESC LIMIT ?",
                (session_id, int(limit))
            ).fetchall()
            # Pull session-wide enrichment once (topic_tags live there).
            topic_tags: List[str] = []
            try:
                state_row = conn.execute(
                    "SELECT state_json FROM execution_state WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                if state_row and state_row["state_json"]:
                    state_obj = json.loads(state_row["state_json"]) or {}
                    enrichment = state_obj.get("enrichment") or {}
                    topic_tags = list(enrichment.get("topic_tags") or [])
            except Exception as e:
                logger.warning(f"list_segments: topic_tags fetch failed: {e}")
            out = []
            for r in rows:
                seg_id = r["segment_id"]
                last_user = conn.execute(
                    "SELECT content FROM events WHERE session_id = ? AND segment_id = ? "
                    "AND type = 'user_message' ORDER BY timestamp DESC, rowid DESC LIMIT 1",
                    (session_id, seg_id)
                ).fetchone()
                first_user = conn.execute(
                    "SELECT content FROM events WHERE session_id = ? AND segment_id = ? "
                    "AND type = 'user_message' ORDER BY timestamp, rowid LIMIT 1",
                    (session_id, seg_id)
                ).fetchone()
                # Per-type breakdown for this segment.
                type_rows = conn.execute(
                    "SELECT type, COUNT(*) AS n FROM events "
                    "WHERE session_id = ? AND segment_id = ? GROUP BY type",
                    (session_id, seg_id),
                ).fetchall()
                events_by_type = {tr["type"]: int(tr["n"]) for tr in type_rows}
                # goal_at_end: the most recent state_history.goal whose
                # timestamp falls within this segment's time window. State
                # history is session-wide so we filter by timestamp.
                goal_at_end = None
                try:
                    goal_row = conn.execute(
                        "SELECT goal FROM state_history "
                        "WHERE session_id = ? AND timestamp <= ? AND goal IS NOT NULL "
                        "ORDER BY id DESC LIMIT 1",
                        (session_id, r["last_ts"]),
                    ).fetchone()
                    if goal_row and goal_row["goal"]:
                        goal_at_end = goal_row["goal"]
                except Exception as e:
                    logger.warning(f"list_segments: goal_at_end fetch failed: {e}")
                out.append({
                    "segment_id": seg_id,
                    "event_count": r["n"],
                    "events_by_type": events_by_type,
                    "first_ts": r["first_ts"],
                    "last_ts": r["last_ts"],
                    "first_user_snippet": (first_user["content"] or "")[:200] if first_user else None,
                    "last_user_snippet": (last_user["content"] or "")[:200] if last_user else None,
                    "goal_at_end": goal_at_end,
                    "topic_tags": topic_tags,  # session-wide for now
                })
            return out
        finally:
            conn.close()

    def get_segment_skeleton(self, session_id: str, segment_id: str,
                             max_events: int = 15) -> List[Dict[str, Any]]:
        """Pick the 'spine' of a segment for expand_context(mode='segment').
        Returns up to max_events: every user_message + every tool_call name +
        the last assistant_message. Long content snippets are truncated."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT id, type, role, content, tool_name, timestamp "
                "FROM events WHERE session_id = ? AND segment_id = ? "
                "ORDER BY timestamp, rowid",
                (session_id, segment_id)
            ).fetchall()
        finally:
            conn.close()
        users = [r for r in rows if r["type"] == "user_message"]
        tools = [r for r in rows if r["type"] == "tool_call"]
        last_asst = next((r for r in reversed(rows) if r["type"] == "assistant_message"), None)
        # Combine, dedup by id, sort, cap.
        combined = {r["id"]: r for r in users}
        for r in tools:
            combined.setdefault(r["id"], r)
        if last_asst is not None:
            combined.setdefault(last_asst["id"], last_asst)
        ordered = sorted(combined.values(), key=lambda r: r["timestamp"])
        if len(ordered) > max_events:
            # Keep first 5 and last (max-5) to preserve both ends of the segment.
            head = ordered[:5]
            tail = ordered[-(max_events - 5):]
            ordered = head + tail
        return [
            {
                "event_id": r["id"],
                "type": r["type"],
                "tool_name": r["tool_name"],
                "timestamp": r["timestamp"],
                "snippet": (r["content"] or "")[:200],
            }
            for r in ordered
        ]
