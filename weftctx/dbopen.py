"""Open the memory database for reading only — also when it is in WAL mode.

On older SQLite builds a WAL database can be opened with ``mode=ro`` only while
its ``-wal``/``-shm`` files exist, that is while some writer keeps it open;
SQLite removes them when the last connection closes, and a read-only connection
cannot create them, so the first query fails with "unable to open database
file" (the macOS ``sqlite3`` tool does exactly that; recent builds cope). Then we
open the file normally and switch the connection to ``query_only``: it may
create the two WAL helper files, but it can never change the data.
"""
import sqlite3
from pathlib import Path


def connect_readonly(path, timeout: float = 2.0) -> sqlite3.Connection:
    """A connection that cannot write: ``mode=ro``, else ``query_only``."""
    conn = sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True, timeout=timeout)
    try:
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.OperationalError:
        conn.close()
    conn = sqlite3.connect(str(path), timeout=timeout)
    conn.execute("PRAGMA query_only = ON")
    return conn
