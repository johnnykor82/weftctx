"""A worker started before an update lets go of the queue (§20 follow-up).

An MCP server keeps ``run_forever`` (and its agent's lock) for the whole
session. After weftctx is reinstalled that old process would keep recording
the queue with the old code, so it compares the code on disk with the code it
started with, releases the locks and lets the next hook start a fresh worker.
"""
import fcntl
import io
import json
import os
import threading
import time

import pytest

from weftctx import config as config_module
from weftctx import doctor, inbox
from weftctx import worker as worker_module
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.worker import Worker, code_stamp


# ------------------------------------------------------------------ helpers


def _config(**overrides):
    values = {"adapter_capabilities": ["memory"], "llm_enrichment_enabled": False,
              "reranker_enabled": False, "pass_through_overhead_initial": 0,
              "embedding_dim": 2, **overrides}
    return PluginConfig(values)


def _engine_factory(db_path, cfg):
    def make(agent):
        core = WeftCore(db_path, cfg, agent=agent)
        core.indexer.get_embedding = lambda text: [1.0, 0.0]
        core.indexer.get_embeddings_batch = lambda texts: [[1.0, 0.0] for _ in texts]
        return core

    return make


def _queue(home, session, texts):
    inbox.append_event(home, "dummy", "session_start",
                       {"session_id": session, "source": "startup"}, session)
    for text in texts:
        inbox.append_event(home, "dummy", "user_message",
                           {"session_id": session, "text": text}, session)


def _worker(tmp_path):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    cfg = _config()
    return Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg))


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Doctor tests: every check reads this folder and nothing outside it."""
    folder = tmp_path / "home"
    monkeypatch.setenv("WEFTCTX_HOME", str(folder))
    monkeypatch.setattr(config_module, "PLUGIN_DIR", str(folder))
    return folder


# --------------------------------------------------------------- code stamp


def test_code_stamp_watches_python_files_only(tmp_path):
    root = tmp_path / "pkg"
    (root / "sub").mkdir(parents=True)
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    (root / "sub" / "b.py").write_text("y = 2\n", encoding="utf-8")
    (root / "notes.txt").write_text("ignored\n", encoding="utf-8")
    os.utime(root / "a.py", ns=(1_000_000_000, 1_000_000_000))

    first = code_stamp(str(root))
    assert first == code_stamp(str(root))
    assert len(first) == 12

    # Other files are not code: their size and time do not matter.
    (root / "notes.txt").write_text("still ignored, but longer now\n", encoding="utf-8")
    (root / "sub" / "more.txt").write_text("x\n", encoding="utf-8")
    assert code_stamp(str(root)) == first

    # A new Python file is an update.
    (root / "c.py").write_text("z = 3\n", encoding="utf-8")
    second = code_stamp(str(root))
    assert second != first

    # An edited file is an update too: its size and mtime both changed.
    (root / "a.py").write_text("x = 42\n", encoding="utf-8")
    os.utime(root / "a.py", ns=(2_000_000_000, 2_000_000_000))
    assert code_stamp(str(root)) != second


# ------------------------------------------------------------------ handover


def test_an_outdated_worker_hands_the_queue_over(tmp_path, monkeypatch):
    holder = {"stamp": "old-code-0001"}
    monkeypatch.setattr(worker_module, "code_stamp", lambda *args, **kwargs: holder["stamp"])
    monkeypatch.setattr(worker_module, "CODE_CHECK_INTERVAL", 0.05)
    home = str(tmp_path / "home")
    _queue(home, "s", ["hello"])

    worker = _worker(tmp_path)
    assert worker.code == "old-code-0001"
    stop = threading.Event()
    thread = threading.Thread(target=worker.run_forever, args=(stop, 0.02))
    thread.start()
    try:
        for _ in range(200):
            if worker._held_locks:
                break
            time.sleep(0.02)
        assert worker._held_locks, "the worker never took the queue"

        holder["stamp"] = "new-code-0002"  # weftctx was updated under the worker
        thread.join(10)
        assert not thread.is_alive(), "run_forever did not return on its own"
        assert not stop.is_set()
        assert worker._held_locks == {}
        assert inbox.worker_running(home, "dummy") is False
    finally:
        stop.set()
        thread.join(10)
        worker.close()

    log = (tmp_path / "home" / "logs" / "worker.log").read_text(encoding="utf-8")
    assert "отдаёт очередь" in log
    assert f"pid {os.getpid()}" in log


def test_an_outdated_worker_takes_no_new_lock(tmp_path, monkeypatch):
    holder = {"stamp": "old-code-0001"}
    monkeypatch.setattr(worker_module, "code_stamp", lambda *args, **kwargs: holder["stamp"])
    monkeypatch.setattr(worker_module, "CODE_CHECK_INTERVAL", 0.0)
    home = str(tmp_path / "home")
    _queue(home, "s", ["hello"])

    worker = _worker(tmp_path)
    holder["stamp"] = "new-code-0002"
    stop = threading.Event()
    thread = threading.Thread(target=worker.run_forever, args=(stop, 0.05))
    thread.start()
    thread.join(10)
    try:
        assert not thread.is_alive()
        assert not stop.is_set()
        assert worker._held_locks == {}
        assert inbox.worker_running(home, "dummy") is False
        # It never held the queue, so nothing of it was recorded.
        assert worker.store.get_inbox_progress("dummy/s.jsonl")["byte_offset"] == 0
        assert worker.store.count_events("dummy:s") == 0
    finally:
        stop.set()
        thread.join(10)
        worker.close()


def test_a_fresh_worker_writes_who_holds_the_lock(tmp_path):
    home = str(tmp_path / "home")
    _queue(home, "s", ["hello"])
    path = inbox.worker_lock_path(home, "dummy")

    worker = _worker(tmp_path)
    try:
        handle = worker._try_lock("dummy")
        assert handle is not None
        with open(path, "r", encoding="utf-8") as reader:
            note = json.loads(reader.read())
        assert note == {"pid": os.getpid(), "started_at": worker.started_at, "code": worker.code}

        # Letting go erases the note: an older worker that writes none may
        # take the queue next, and doctor must not credit it with this note.
        worker._unlock(handle)
        with open(path, "r", encoding="utf-8") as reader:
            assert reader.read() == ""
        assert not inbox.worker_running(home, "dummy")

        worker.run_once()
        with open(path, "r", encoding="utf-8") as reader:
            assert reader.read() == ""
    finally:
        worker.close()


# -------------------------------------------------------------------- doctor


def _doctor(home):
    out = io.StringIO()
    code = doctor.run_doctor(str(home), out=out, probe=False)
    return code, out.getvalue()


def _hold_lock(home, agent, note):
    """Hold one agent's queue the way a worker does; None leaves the file empty."""
    path = inbox.worker_lock_path(str(home), agent)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if note is not None:
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(note) + "\n")
        handle.flush()
    return handle


def test_doctor_is_quiet_when_the_worker_runs_the_same_code(home):
    handle = _hold_lock(home, "codex", {"pid": os.getpid(),
                                        "started_at": "2026-11-19T07:00:00+00:00",
                                        "code": code_stamp()})
    try:
        code, text = _doctor(home)
    finally:
        handle.close()

    assert code == 0
    assert "старой версии" not in text
    assert "без отметки" not in text


def test_doctor_names_a_worker_of_an_older_version(home):
    handle = _hold_lock(home, "codex", {"pid": os.getpid(),
                                        "started_at": "2026-11-19T07:00:00+00:00",
                                        "code": "0123456789ab"})
    try:
        code, text = _doctor(home)
    finally:
        handle.close()

    assert code == 0
    assert ("Очередь codex: её держит обработчик старой версии weftctx "
            f"(pid {os.getpid()}, запущен 2026-11-19T07:00:00+00:00).") in text
    assert "Он сам отдаст очередь в течение минуты." in text
    assert f"заверши процесс {os.getpid()}" in text


def test_doctor_recognises_a_worker_without_the_note(home):
    handle = _hold_lock(home, "codex", None)
    try:
        code, text = _doctor(home)
    finally:
        handle.close()

    assert code == 0
    assert "Очередь codex: её держит обработчик weftctx старше этого обновления" in text
    assert "без отметки о себе" in text
    assert "перезапусти сессии агента, открытые до обновления weftctx" in text
    assert "старой версии" not in text


def test_doctor_ignores_a_note_left_by_a_dead_worker(home):
    import subprocess
    import sys

    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    handle = _hold_lock(home, "codex", {"pid": gone.pid,
                                        "started_at": "2026-11-19T07:00:00+00:00",
                                        "code": code_stamp()})
    try:
        code, text = _doctor(home)
    finally:
        handle.close()

    assert code == 0
    assert "без отметки о себе" in text
