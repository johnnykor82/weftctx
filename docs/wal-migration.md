# WAL migration — operator checklist

Switching an existing database to WAL mode is an operator step done in an
agreed window (SPEC-WEFTCTX-14, REQ-14-19…21). The command itself is
`weftctx enable-wal --backup PATH [--db PATH]`; this checklist is what you do
around it. Rehearse the whole window on a copy of the database first.

## Before the window

1. **Check the SQLite each client actually loaded** — gateway, MCP, worker,
   viewer and any utilities (`python3 -c "import sqlite3; print(sqlite3.sqlite_version)"`
   in each runtime, not the version you expect). Writers and checkpointers need
   a build with the WAL-reset fix (>= 3.51.3, or a distribution backport you
   have confirmed). A client on an older build must not be the writer.
2. **Choose `synchronous` explicitly** for the new mode and know what you
   promised: `NORMAL` (the usual WAL choice) can lose the last transactions on
   power loss; `FULL` keeps every commit durable at a write-speed cost.
3. **Check permissions on `-wal` and `-shm`**: every client process (same user
   or the service user) must be able to create and write both sidecar files
   next to the database — a directory that blocks their creation breaks WAL.

## The switch

4. Stop **all** clients (gateway, MCP, worker, viewer, auto-restarts), verify
   the database is not busy, make sure there is disk space for the backup, and
   run `weftctx enable-wal --backup PATH`. Exit code 0 only when the backup,
   the switch and the post-checks all passed.
5. **The viewer must not open the database with `immutable=1`** — that flag
   tells SQLite the file never changes and skips `-wal`/`-shm` entirely, so an
   `immutable=1` viewer sees a stale snapshot of a WAL database.

## After the switch

6. For **each** client, reconnect and confirm on a NEW connection that it
   sees `journal_mode=wal` (`PRAGMA journal_mode`), then exercise a real
   read, a real write and a search through that client.
7. **Observe for a while**: uncheckpointed frames in the `-wal` file
   (`PRAGMA wal_checkpoint` state, or `-wal` size), snapshot age, and free
   disk space. A `-wal` file that only grows means checkpointing is not
   happening (a client holds a read transaction, or its SQLite build cannot
   checkpoint WAL properly).

## Rollback

8. **First choice: return the mode on the CURRENT (live) database** — in a
   closed window, with all clients stopped, `PRAGMA journal_mode=DELETE` on
   the live file. Only if the live database is unusable, restore the backup —
   and do that consciously: everything written after the backup is lost.

## Standing rules

- Never delete `-wal` / `-shm` by hand; SQLite owns them, and deleting them
  under a live client loses uncheckpointed frames.
- Do not force `TRUNCATE` checkpointing on every turn — it defeats the point
  of WAL and adds fsync cost; let auto-checkpointing run.