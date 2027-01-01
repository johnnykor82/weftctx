"""REQ-14-18: the operator `weftctx enable-wal` command (SPEC-WEFTCTX-14 §E).

Backup is mandatory and verified; the switch runs only while no writer holds
the database; the result is verified on a NEW connection; a repeated call on
an already-WAL database is a no-op.
"""
import sqlite3

import pytest

from weftctx import cli

LEGACY_SCHEMA = """
CREATE TABLE events (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT
);
"""


def _legacy_db(path, events=2):
    conn = sqlite3.connect(path)
    conn.executescript(LEGACY_SCHEMA)
    for i in range(events):
        conn.execute(
            "INSERT INTO events (id, session_id, segment_id, timestamp, type, role, content) "
            "VALUES (?, 's1', 'seg_1', ?, 'user_message', 'user', ?)",
            (f"e{i}", f"2027-01-0{i + 1}", f"hello {i}"))
    conn.commit()
    conn.close()
    return path


def _journal_mode(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()


def _run(tmp_path, *extra):
    db = str(tmp_path / "plugin.db")
    return cli.main(["enable-wal", "--db", db, *extra])


def test_enable_wal_backs_up_then_switches_and_verifies(tmp_path, capsys):
    db = _legacy_db(tmp_path / "plugin.db")
    backup = tmp_path / "backup.db"

    assert _run(tmp_path, "--backup", str(backup)) == 0

    # The explicit result: WAL on a NEW connection, integrity ok.
    conn = sqlite3.connect(db)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
    conn.close()
    # The backup exists, is intact and keeps the pre-migration mode.
    assert backup.exists()
    conn = sqlite3.connect(backup)
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
    conn.close()
    assert _journal_mode(backup) != "wal"
    out = capsys.readouterr().out
    assert "WAL" in out and str(backup) in out


def test_enable_wal_backup_directory_gets_a_timestamped_file(tmp_path):
    db = _legacy_db(tmp_path / "plugin.db")
    backups = tmp_path / "backups"
    backups.mkdir()

    assert _run(tmp_path, "--backup", str(backups)) == 0

    created = list(backups.iterdir())
    assert len(created) == 1 and created[0].name.startswith("plugin-wal-backup-")
    assert _journal_mode(db) == "wal"


def test_enable_wal_refuses_while_a_writer_holds_the_database(tmp_path, capsys):
    db = _legacy_db(tmp_path / "plugin.db")
    backup = tmp_path / "backup.db"
    holder = sqlite3.connect(db, timeout=1.0)
    holder.execute("BEGIN IMMEDIATE")  # RESERVED lock, like a writer in commit()
    try:
        assert _run(tmp_path, "--backup", str(backup)) == 1
    finally:
        holder.rollback()
        holder.close()

    assert _journal_mode(db) == "delete"  # nothing switched, nothing written
    assert not backup.exists()
    assert "занята" in capsys.readouterr().out


def test_enable_wal_refuses_a_missing_database(tmp_path, capsys):
    assert _run(tmp_path, "--backup", str(tmp_path / "backup.db")) == 1
    assert "не найдена" in capsys.readouterr().out


def test_enable_wal_refuses_an_existing_backup_file(tmp_path):
    db = _legacy_db(tmp_path / "plugin.db")
    backup = tmp_path / "backup.db"
    backup.write_text("preserve")

    assert _run(tmp_path, "--backup", str(backup)) == 1

    assert backup.read_text() == "preserve"
    assert _journal_mode(db) == "delete"


def test_enable_wal_is_idempotent_when_already_wal(tmp_path, capsys):
    db = _legacy_db(tmp_path / "plugin.db")
    backup = tmp_path / "backup.db"

    assert _run(tmp_path, "--backup", str(backup)) == 0
    first = backup.read_bytes()

    # A repeated call: no-op, no new backup, still verified WAL.
    assert _run(tmp_path, "--backup", str(backup)) == 0
    assert backup.read_bytes() == first
    assert _journal_mode(db) == "wal"
    assert "уже в режиме WAL" in capsys.readouterr().out


def test_help_lists_enable_wal():
    parser = cli._parser("/tmp/whatever")
    assert "enable-wal" in parser.format_help()