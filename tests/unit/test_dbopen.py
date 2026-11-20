"""A WAL database must stay readable when no writer keeps it open (brief, doctor)."""
import os
import sqlite3

import pytest

from weftctx.dbopen import connect_readonly


def _wal_db(tmp_path):
    path = tmp_path / "plugin.db"
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (x)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()  # the last connection: SQLite removes -wal and -shm
    assert not os.path.exists(str(path) + "-shm")
    return path


def test_connect_readonly_reads_it_and_still_cannot_write(tmp_path):
    path = _wal_db(tmp_path)
    conn = connect_readonly(path)
    try:
        assert conn.execute("SELECT x FROM t").fetchone() == (1,)
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t VALUES (2)")
    finally:
        conn.close()


def test_the_brief_reads_a_closed_wal_database(tmp_path):
    from weftctx import brief

    path = _wal_db(tmp_path)
    db = brief._Db(str(path))
    assert not db.broken
