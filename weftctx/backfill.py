"""Fill in the vectors an event needs, newest first, a bounded window at a time.

Search runs over the vectors of the configured embedding model only: the
primary key of ``embedding_index`` is ``(event_id, embedding_model_id)``, so
vectors of several models can coexist while only one of them is visible to
retrieval. Two situations leave an eligible event without such a vector:

* it was stored while the embedding service was down or switched off (§12
  LIMITED mode), or
* the model was changed, so the old vectors are invisible to search.

Both are the same job: "embed every eligible event that has no vector of the
configured model". ``Backfill`` does it in ``rowid`` windows of ``WINDOW`` rows,
so one step never scans the whole events table; the queue worker calls one step
whenever it has nothing else to do, and ``weftctx reindex`` loops until the pass
is finished.

The pass cooperates with the rest of the engine: it shares the breaker in
``service_health.json`` and never calls a service the breaker holds down, takes
``backfill.lock`` so only one process backfills at a time, and remembers texts
the service keeps rejecting, so one bad event cannot make a pass loop forever.
"""

from __future__ import annotations

import fcntl
import logging
import os
import sqlite3
from typing import Any, Dict, List, Optional, Set

try:
    from . import compressor, dbretry, health
    from .config import cfg_value
except ImportError:  # imported as a top-level module
    import compressor
    import dbretry
    import health
    from config import cfg_value

try:
    import sqlite_vec
except Exception:  # no vec0 table to mirror; plain SQL still works
    sqlite_vec = None

logger = logging.getLogger(__name__)

# One step looks at one window of this many rows (newest first).
WINDOW = 5000
# A finished pass starts again after this long even without a fresh failure:
# new events are also written by hosts whose worker never saw the outage.
RESCAN_SECONDS = 3600
# Only one process backfills at a time.
LOCK_NAME = "backfill.lock"
# The same eligibility rule as the core's own re-embed pass.
ELIGIBLE = "e.content IS NOT NULL AND length(trim(e.content)) > 5"


def _connect(db_path: str, load_vec: bool = False) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=5.0)
    conn.row_factory = sqlite3.Row
    if load_vec and sqlite_vec is not None:
        # A vec0 table cannot even be deleted from without its module loaded.
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
        except Exception:
            pass
    return conn


def counts(db_path: str, model_id: str) -> Dict[str, Any]:
    """How many eligible events have a vector of ``model_id`` and how many do not.

    ``other_models`` maps every other model id to the number of its vectors:
    those rows are invisible to search and can be dropped once the current
    model has caught up.
    """
    conn = _connect(db_path)
    try:
        eligible = int(conn.execute(
            f"SELECT COUNT(*) FROM events e WHERE {ELIGIBLE}").fetchone()[0])
        with_vector = int(conn.execute(
            f"SELECT COUNT(*) FROM events e WHERE {ELIGIBLE} AND EXISTS "
            "(SELECT 1 FROM embedding_index i WHERE i.event_id = e.id "
            "AND i.embedding_model_id = ?)", (model_id,)).fetchone()[0])
        other = {str(row[0]): int(row[1]) for row in conn.execute(
            "SELECT embedding_model_id, COUNT(*) FROM embedding_index "
            "WHERE embedding_model_id <> ? GROUP BY embedding_model_id "
            "ORDER BY embedding_model_id", (model_id,)) if row[0]}
    finally:
        conn.close()
    return {"eligible": eligible, "with_vector": with_vector,
            "missing": eligible - with_vector, "other_models": other}


def drop_other_models(db_path: str, keep_model_id: str) -> int:
    """Delete every vector of a model other than ``keep_model_id``.

    Returns the number of ``embedding_index`` rows removed. The matching
    ``vec_items_meta`` rows and their ``vec_items`` rows go with them, so the
    vector table does not keep orphans.
    """
    conn = _connect(db_path, load_vec=True)
    try:
        rowids = [row[0] for row in conn.execute(
            "SELECT rowid FROM vec_items_meta WHERE embedding_model_id <> ?",
            (keep_model_id,))]
        if rowids:
            try:
                conn.executemany("DELETE FROM vec_items WHERE rowid = ?",
                                 [(rowid,) for rowid in rowids])
            except sqlite3.Error as exc:
                # No vec0 table (sqlite-vec unavailable): nothing to mirror.
                logger.warning("Backfill: vec_items delete failed: %s", exc)
        conn.execute("DELETE FROM vec_items_meta WHERE embedding_model_id <> ?",
                     (keep_model_id,))
        removed = conn.execute("DELETE FROM embedding_index WHERE embedding_model_id <> ?",
                               (keep_model_id,)).rowcount or 0
        conn.commit()
        return int(removed)
    finally:
        conn.close()


class Backfill:
    """Embed the eligible events that have no vector of the configured model."""

    def __init__(self, indexer, config):
        self.indexer = indexer
        self.config = config
        self.db_path = indexer.db_path
        self.model_id = indexer.model_id
        # Exclusive upper bound of the next query; None until the first step.
        self._cursor: Optional[int] = None
        self._finished_at: Optional[float] = None
        # Texts the service rejects: retried never again in this process.
        self._skipped: Set[str] = set()
        # SPEC-WEFTCTX-14 (REQ-14-08): set when the DATABASE failed to store a
        # batch (transient lock / budget gone) -- a distinct signal from the
        # service answering and rejecting a text. While it is set, the batch
        # is neither split nor skipped: the cursor stays and the chunk is
        # retried on a later step.
        self._db_failed = False
        folder = os.path.dirname(os.path.abspath(self.db_path))
        self.lock_path = os.path.join(folder, LOCK_NAME)

    @property
    def finished(self) -> bool:
        """True when the current pass walked down to the oldest event."""
        return self._finished_at is not None

    def step(self, max_events: int = 32, blocking: bool = False) -> int:
        """Embed up to ``max_events`` missing events; return how many got a vector.

        Does nothing (and makes no HTTP call) while embeddings are switched off
        or the shared breaker holds the service down. A concurrent backfill
        makes a non-blocking step return 0 at once; ``blocking=True`` waits for
        it (the reindex command does).
        """
        if not self.indexer.embedding_enabled:
            return 0
        if self.indexer.health.is_open("embedding", self.indexer.embedding_endpoint):
            return 0
        handle = self._acquire(blocking)
        if handle is None:
            return 0
        try:
            self._restart_if_stale()
            return self._work(max(1, int(max_events)))
        finally:
            self._release(handle)

    # --- pass bookkeeping --------------------------------------------------

    def _restart_if_stale(self) -> None:
        """Start a new pass after a failure newer than the last one, or hourly.

        Events stored while the service was down sit above the finished pass's
        cursor, so only a new pass can reach them; a fresh failure is the
        signal that such events may exist.
        """
        if self._finished_at is None:
            return
        now = health._now()
        failed_at = self.indexer.health.last_failure_at(
            "embedding", self.indexer.embedding_endpoint)
        if failed_at > self._finished_at or now - self._finished_at >= RESCAN_SECONDS:
            self._cursor = None
            self._finished_at = None

    def _finish(self) -> None:
        self._cursor = 0
        self._finished_at = health._now()

    # --- one window --------------------------------------------------------

    def _work(self, limit: int) -> int:
        # REQ-14-08: the DB-failure signal is per step; a stale flag from a
        # previous step must not hold this step's cursor.
        self._db_failed = False
        if self._finished_at is not None:
            # A finished pass waits for _restart_if_stale; re-finishing here would
            # keep moving _finished_at and the hourly rescan would never come.
            return 0
        window = int(WINDOW)
        if self._cursor is None:
            self._cursor = self._max_rowid() + 1
        top = self._cursor
        fetched = self._candidates(top, window, limit)
        if not fetched:
            # The window held nothing to embed: step over it.
            self._cursor = top - window
            if self._cursor <= 1:
                self._finish()
            return 0
        records: List[tuple] = []
        for row in fetched:
            if row["id"] in self._skipped:
                continue
            text = self._text_for(row)
            if text is None:
                self._skipped.add(row["id"])
                continue
            records.append((row["id"], row["segment_id"], text, self.model_id,
                            row["token_estimate"] or 0, row["type"]))
        stored = self._embed(records) if records else 0
        if self._db_failed:
            # SPEC-WEFTCTX-14 (REQ-14-08): the DATABASE failed, the service
            # may well have answered -- the batch is NOT rejected text. Keep
            # the cursor so the next step retries these events instead of
            # stepping over them.
            return stored
        if records and not self.indexer.last_batch_answered:
            # The service did not answer: keep the cursor so the next step
            # retries these events instead of stepping over them.
            return stored
        # Newest → oldest: the last row of a DESC page is the next cursor. A
        # skipped event still counts as walked, or the page would never move on.
        self._cursor = int(fetched[-1]["rowid"])
        if len(fetched) < limit:
            # The page ended before the limit: the whole window is scanned.
            self._cursor = top - window
            if self._cursor <= 1:
                self._finish()
        return stored

    def _candidates(self, top: int, window: int, limit: int) -> List[sqlite3.Row]:
        conn = _connect(self.db_path)
        try:
            rows = conn.execute(
                "SELECT e.id, e.rowid, e.segment_id, e.content, e.type, e.token_estimate "
                "FROM events e "
                # The index probe goes first: most events already have a vector,
                # and the eligibility test reads the whole (often long) content.
                "WHERE e.rowid < ? AND e.rowid >= ? AND NOT EXISTS (SELECT 1 FROM "
                "embedding_index i WHERE i.event_id = e.id AND i.embedding_model_id = ?) "
                "AND " + ELIGIBLE + " ORDER BY e.rowid DESC LIMIT ?",
                (top, top - window, self.model_id, int(limit))).fetchall()
        finally:
            conn.close()
        return list(rows)

    def _max_rowid(self) -> int:
        conn = _connect(self.db_path)
        try:
            return int(conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM events").fetchone()[0])
        finally:
            conn.close()

    def _text_for(self, row: sqlite3.Row) -> Optional[str]:
        """The text to embed, or None when this event cannot be embedded at all."""
        content = row["content"]
        if not content:
            return None
        text = content
        if row["type"] == "tool_output":
            text = compressor.summarize_for_embedding(
                content,
                threshold_tokens=cfg_value(self.config, "tool_output_compress_threshold_tokens"),
                summary_tokens=cfg_value(self.config, "tool_output_summary_tokens"),
            )
        if not text or len(text.strip()) <= 5:
            return None
        return text

    # --- embedding ---------------------------------------------------------

    def _embed(self, records: List[tuple]) -> int:
        batch = max(1, int(cfg_value(self.config, "embedding_batch_size") or 1))
        stored = 0
        for start in range(0, len(records), batch):
            stored += self._embed_chunk(records[start:start + batch])
            if self._db_failed:
                # REQ-14-08: a DB failure is not a rejected text -- stop
                # splitting; the remaining chunks stay for the next step.
                break
        return stored

    def _embed_chunk(self, chunk: List[tuple]) -> int:
        """Store one batch; isolate and skip a text the service keeps rejecting."""
        if not chunk:
            return 0
        try:
            stored = self.indexer.add_embeddings_batch(chunk)
        except (sqlite3.Error, dbretry.DbBudgetExhausted) as exc:
            # SPEC-WEFTCTX-14 (REQ-14-08): the DB failed -- this is NOT the
            # service rejecting the text. Do not halve the batch, do not skip
            # anything: the chunk stays for the next step.
            self._db_failed = True
            logger.warning("Backfill: DB failed to store the batch, it stays "
                           "for the next step: %s", exc)
            return 0
        if stored:
            return stored
        if not self.indexer.last_batch_answered:
            # The service did not answer: the events stay for a later step.
            return 0
        if len(chunk) == 1:
            logger.warning("Backfill: skipping event %s, the service rejects its text",
                           chunk[0][0])
            self._skipped.add(chunk[0][0])
            return 0
        # One bad text fails the whole request; halve until it is alone.
        middle = len(chunk) // 2
        first = self._embed_chunk(chunk[:middle])
        if self._db_failed:
            return first
        return first + self._embed_chunk(chunk[middle:])

    # --- process lock ------------------------------------------------------

    def _acquire(self, blocking: bool):
        handle = None
        try:
            os.makedirs(os.path.dirname(self.lock_path), exist_ok=True)
            handle = open(self.lock_path, "a", encoding="utf-8")
            operation = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(handle, operation)
            return handle
        except OSError:
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
            return None

    @staticmethod
    def _release(handle) -> None:
        try:
            fcntl.flock(handle, fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            handle.close()
        except Exception:
            pass
