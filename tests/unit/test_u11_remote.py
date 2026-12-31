"""Режим ноутбука, шаг Н1: `weftctx receive` (сервер) и `weftctx push` (ноутбук).

SSH здесь
не запускается: `remote.run_remote` подменён вызовом серверного `receive` в
этом же процессе с домашней папкой сервера. Все данные — в tmp_path.
"""
import fcntl
import importlib.util
import io
import json
import os
import pathlib
import sqlite3
import subprocess
import sys
import types

import pytest

from weftctx import inbox, remote, transfer
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.doctor import run_doctor
from weftctx.store import ContextStore
from weftctx.tools import ContextTools
from weftctx.worker import Worker

ROOT = pathlib.Path(__file__).resolve().parents[2]
MACHINE = "laptop"
SESSION = "s1"
# The autouse fixture below replaces spawn_worker for the receive tests; the
# spawn test itself puts the real one back.
_REAL_SPAWN = inbox.spawn_worker


# ------------------------------------------------------------------ helpers


@pytest.fixture(autouse=True)
def no_spawn(monkeypatch):
    """The server would start a real worker; tests only count the request."""
    spawned = []
    monkeypatch.setattr(inbox, "spawn_worker", lambda home, agent: spawned.append((home, agent)))
    return spawned


@pytest.fixture
def homes(tmp_path):
    laptop = tmp_path / "laptop"
    server = tmp_path / "server"
    laptop.mkdir()
    server.mkdir()
    return laptop, server


def _laptop_config(**extra):
    return PluginConfig({
        "remote_ssh": "srv@test",
        "remote_machine": MACHINE,
        "adapter_capabilities": ["memory"],
        "embedding_dim": 2,
        "llm_enrichment_enabled": False,
        "reranker_enabled": False,
        **extra,
    })


def _queue(laptop, texts):
    """A session on the laptop, written exactly as the hooks write it."""
    inbox.append_event(str(laptop), "dummy", "session_start",
                       {"session_id": SESSION, "source": "startup"}, SESSION)
    for text in texts:
        inbox.append_event(str(laptop), "dummy", "user_message",
                           {"session_id": SESSION, "text": text}, SESSION)
    return laptop / "inbox" / "dummy" / f"{SESSION}.jsonl"


def _server_receive(server):
    """Stand-in for ssh: run the server's `receive` on this very input."""
    def run(config, args, stdin_bytes, timeout):
        assert list(args[:1]) == ["receive"], args
        machine = args[args.index("--machine") + 1]
        out = io.StringIO()
        code = transfer.receive(str(server), machine, io.BytesIO(stdin_bytes), out,
                                PluginConfig({"embedding_dim": 2}))
        return code, out.getvalue().encode("utf-8"), ""
    return run


def _answers(code, raw, stderr=""):
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


def _sent(laptop):
    path = laptop / "inbox" / "dummy" / ".sent.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _server_file(server):
    return server / "inbox" / "dummy" / f"{MACHINE}--{SESSION}.jsonl"


def _server_envelopes(server):
    return [json.loads(line) for line in _server_file(server).read_text(encoding="utf-8").splitlines()]


# ------------------------------------------------------------------- remote


def test_ssh_argv_is_the_one_documented_shape():
    config = PluginConfig({"remote_ssh": "user@my-server", "remote_machine": "",
                           "remote_ssh_options": ["-o", "BatchMode=yes"]})
    assert remote.ssh_argv(config, "receive", "--machine", "laptop") == [
        "ssh", "-o", "BatchMode=yes", "-T", "user@my-server",
        "~/.local/bin/weftctx", "receive", "--machine", "laptop"]
    assert remote.is_laptop(config) is True
    assert remote.is_laptop(PluginConfig({"remote_ssh": ""})) is False


def test_machine_name_falls_back_to_the_short_hostname(monkeypatch):
    assert remote.machine_name(PluginConfig({"remote_machine": "laptop"})) == "laptop"
    monkeypatch.setattr(remote.socket, "gethostname", lambda: "Laptop.local")
    # remote_machine pinned empty: the test is about the hostname fallback, and
    # the 0.9.0 built-in default is the production name "main"
    assert remote.machine_name(PluginConfig({"remote_machine": ""})) == "laptop"


def test_run_remote_reports_a_missing_ssh_without_raising(monkeypatch):
    def broken(argv, **kwargs):
        raise FileNotFoundError("ssh: not found")

    monkeypatch.setattr(remote.subprocess, "run", broken)
    code, raw, text = remote.run_remote(_laptop_config(), ("--version",), b"", 1.0)
    assert code == 255 and raw == b"" and "ssh" in text


# --------------------------------------------------------------------- push


def test_push_sends_new_lines_and_stamps_the_machine(homes, monkeypatch, no_spawn):
    laptop, server = homes
    path = _queue(laptop, ["hello"])
    size = path.stat().st_size
    monkeypatch.setattr(remote, "run_remote", _server_receive(server))

    assert transfer.push(str(laptop), config=_laptop_config()) == 0

    envelopes = _server_envelopes(server)
    assert [item["event"] for item in envelopes] == ["session_start", "user_message"]
    assert all(item["machine"] == MACHINE for item in envelopes)
    assert envelopes[1]["payload"]["text"] == "hello"
    assert _sent(laptop) == {f"{SESSION}.jsonl": size}
    assert (str(server), "dummy") in no_spawn      # the server starts its own worker


def test_second_push_sends_nothing(homes, monkeypatch):
    laptop, server = homes
    _queue(laptop, ["hello"])
    calls = []
    receive = _server_receive(server)

    def counting(config, args, stdin_bytes, timeout):
        calls.append(stdin_bytes)
        return receive(config, args, stdin_bytes, timeout)

    monkeypatch.setattr(remote, "run_remote", counting)
    assert transfer.push(str(laptop), config=_laptop_config()) == 0
    assert len(calls) == 1

    calls.clear()
    assert transfer.push(str(laptop), config=_laptop_config()) == 0
    assert calls == []


def test_append_sends_only_the_new_lines(homes, monkeypatch):
    laptop, server = homes
    path = _queue(laptop, ["first"])
    calls = []
    receive = _server_receive(server)

    def counting(config, args, stdin_bytes, timeout):
        calls.append(stdin_bytes)
        return receive(config, args, stdin_bytes, timeout)

    monkeypatch.setattr(remote, "run_remote", counting)
    assert transfer.push(str(laptop), config=_laptop_config()) == 0
    first_size = path.stat().st_size

    inbox.append_event(str(laptop), "dummy", "user_message",
                       {"session_id": SESSION, "text": "second"}, SESSION)
    assert transfer.push(str(laptop), config=_laptop_config()) == 0

    payload = calls[-1]
    header, _, body = payload.partition(b"\n")
    head = json.loads(header)
    assert head == {"agent": "dummy", "file": f"{SESSION}.jsonl",
                    "offset": first_size, "bytes": path.stat().st_size - first_size}
    assert json.loads(body)["payload"]["text"] == "second"
    assert [item["payload"]["text"] for item in _server_envelopes(server)
            if item["event"] == "user_message"] == ["first", "second"]


def test_a_lost_answer_does_not_duplicate_events(homes, monkeypatch):
    """The server wrote the chunk, the laptop never saw the answer."""
    laptop, server = homes
    path = _queue(laptop, ["first", "second"])
    size = path.stat().st_size
    receive = _server_receive(server)

    def lost(config, args, stdin_bytes, timeout):
        receive(config, args, stdin_bytes, timeout)   # the server takes the chunk…
        return 255, b"", "connection reset"           # …but the answer never arrives

    monkeypatch.setattr(remote, "run_remote", lost)

    assert transfer.push(str(laptop), config=_laptop_config()) == 0
    assert len(_server_envelopes(server)) == 3      # SessionStart + two messages

    monkeypatch.setattr(remote, "run_remote", receive)
    assert transfer.push(str(laptop), config=_laptop_config()) == 0
    assert len(_server_envelopes(server)) == 3      # nothing doubled
    assert _sent(laptop) == {f"{SESSION}.jsonl": size}


def test_a_gap_is_answered_and_resent_from_the_server_offset(homes, monkeypatch):
    """The laptop thinks more was sent than the server has: it resends from `have`."""
    laptop, server = homes
    path = _queue(laptop, ["first", "second"])
    size = path.stat().st_size
    first_line = path.read_bytes().split(b"\n")[0] + b"\n"
    (laptop / "inbox" / "dummy" / ".sent.json").write_text(
        json.dumps({f"{SESSION}.jsonl": len(first_line)}), encoding="utf-8")

    rounds = []
    receive = _server_receive(server)

    def counting(config, args, stdin_bytes, timeout):
        code, raw, stderr = receive(config, args, stdin_bytes, timeout)
        head = json.loads(stdin_bytes.split(b"\n", 1)[0])
        rounds.append((head["offset"], _answers(code, raw)))
        return code, raw, stderr

    monkeypatch.setattr(remote, "run_remote", counting)
    assert transfer.push(str(laptop), config=_laptop_config()) == 0

    name = f"{SESSION}.jsonl"
    assert rounds[0][0] == len(first_line)          # offset 100 > have 0: a hole
    assert rounds[0][1] == [{"file": name, "ok": False, "have": 0}]
    assert rounds[1][0] == 0                        # resent from the server's offset
    assert rounds[1][1] == [{"file": name, "ok": True, "have": size}]
    assert _sent(laptop) == {name: size}
    assert len(_server_envelopes(server)) == 3


def test_ssh_failure_keeps_everything_and_exits_zero(homes, monkeypatch):
    laptop, server = homes
    _queue(laptop, ["hello"])
    before = (laptop / "inbox" / "dummy" / f"{SESSION}.jsonl").read_bytes()
    monkeypatch.setattr(remote, "run_remote",
                        lambda config, args, stdin, timeout: (255, b"", "ssh: connect to host: refused"))

    assert transfer.push(str(laptop), config=_laptop_config()) == 0

    assert (laptop / "inbox" / "dummy" / f"{SESSION}.jsonl").read_bytes() == before
    assert not (laptop / "inbox" / "dummy" / ".sent.json").exists()
    log = (laptop / "logs" / "hooks.log").read_text(encoding="utf-8")
    assert "push" in log and "255" in log


def test_a_second_push_exits_at_once(homes, monkeypatch):
    laptop, server = homes
    _queue(laptop, ["hello"])
    calls = []
    monkeypatch.setattr(remote, "run_remote",
                        lambda config, args, stdin, timeout: calls.append(stdin) or (0, b"", ""))
    lock_path = laptop / "inbox" / ".push.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(lock_path, "a", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        assert transfer.push(str(laptop), config=_laptop_config()) == 0
    finally:
        handle.close()
    assert calls == []


def test_push_outside_laptop_mode_says_there_is_nowhere_to_send(homes):
    laptop, _server = homes
    out = io.StringIO()
    assert transfer.push(str(laptop), config=PluginConfig({"remote_ssh": ""}), out=out) == 0
    assert "отправлять на сервер нечего" in out.getvalue()


def test_a_fully_sent_old_queue_file_is_removed(homes, monkeypatch):
    laptop, _server = homes
    path = _queue(laptop, ["hello"])
    size = path.stat().st_size
    (laptop / "inbox" / "dummy" / ".sent.json").write_text(
        json.dumps({f"{SESSION}.jsonl": size}), encoding="utf-8")
    old = path.stat().st_mtime - 40 * 86400
    os.utime(path, (old, old))
    monkeypatch.setattr(remote, "run_remote",
                        lambda *args, **kwargs: pytest.fail("nothing to send"))

    assert transfer.push(str(laptop), config=_laptop_config()) == 0

    assert not path.exists()
    assert json.loads((laptop / "inbox" / "dummy" / ".sent.json").read_text()) == {}


# ------------------------------- CLI receive in a child process (SPEC-WEFTCTX-11)


def test_cli_receive_in_a_child_process_answers_protocol_only(homes):
    """REQ-11-04b (issue #7): the real CLI in a child process on a valid fake
    chunk — stdout holds only the protocol answer (parsed without filtering),
    errors stay visible on stderr, the chunk is stored on the server."""
    laptop, server = homes
    path = _queue(laptop, ["hello"])
    body = path.read_bytes()
    header = json.dumps({"agent": "dummy", "file": f"{SESSION}.jsonl",
                         "offset": 0, "bytes": len(body)}) + "\n"
    env = dict(os.environ, WEFTCTX_HOME=str(server), WEFTCTX_EMBEDDING_ENABLED="false")
    proc = subprocess.run(
        [sys.executable, "-m", "weftctx.cli", "receive", "--machine", MACHINE],
        input=header.encode("utf-8") + body, capture_output=True, env=env,
        cwd=str(ROOT), timeout=120)
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    # stdout is the protocol channel: every line parses as the answer, no extras.
    answers = [json.loads(line)
               for line in proc.stdout.decode("utf-8").splitlines() if line.strip()]
    assert answers == [{"file": f"{SESSION}.jsonl", "ok": True, "have": len(body)}]
    # The chunk was stored: queue file with the machine stamp, one line per event.
    envelopes = _server_envelopes(server)
    assert [item["event"] for item in envelopes] == ["session_start", "user_message"]
    assert [item["payload"]["text"] for item in envelopes
            if item["event"] == "user_message"] == ["hello"]
    assert all(item["machine"] == MACHINE for item in envelopes)


# ------------------------------------------------- worker records the machine


def test_the_worker_puts_the_machine_into_the_sessions_host_meta(homes, monkeypatch):
    laptop, server = homes
    _queue(laptop, ["hello"])
    monkeypatch.setattr(remote, "run_remote", _server_receive(server))
    assert transfer.push(str(laptop), config=_laptop_config()) == 0

    db_path = os.path.join(str(server), "db", "plugin.db")
    config = PluginConfig({"adapter_capabilities": ["memory"], "embedding_dim": 2,
                           "llm_enrichment_enabled": False, "reranker_enabled": False})

    def engine(agent):
        core = WeftCore(db_path, config, agent=agent)
        core.indexer.get_embedding = lambda text: [1.0, 0.0]
        core.indexer.get_embeddings_batch = lambda texts: [[1.0, 0.0] for _ in texts]
        return core

    worker = Worker(home=str(server), config=config, engine_factory=engine)
    try:
        stats = worker.run_once()
    finally:
        worker.close()
    assert stats["errors"] == 0 and stats["lines"] == 2

    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT host_meta FROM sessions WHERE session_id='dummy:s1'").fetchone()
    finally:
        conn.close()
    assert row is not None and json.loads(row[0])["machine"] == MACHINE


# ------------------------------------------------------------------ spawn


def test_spawn_switches_to_push_in_laptop_mode(tmp_path, monkeypatch, no_spawn):
    monkeypatch.setattr(inbox, "spawn_worker", _REAL_SPAWN)
    spawned = []

    class FakePopen:
        def __init__(self, argv, **kwargs):
            spawned.append(argv)

    monkeypatch.setattr(inbox.subprocess, "Popen", FakePopen)

    server_home = tmp_path / "server-home"
    server_home.mkdir()
    inbox.spawn_worker(str(server_home), "dummy")
    assert spawned[-1][3:] == ["worker", "--once", "--agent", "dummy"]

    laptop_home = tmp_path / "laptop-home"
    laptop_home.mkdir()
    (laptop_home / "config.yaml").write_text(
        "remote:\n  ssh: srv@test\n  machine: laptop\n", encoding="utf-8")
    assert inbox.laptop_mode(str(laptop_home)) is True
    inbox.spawn_worker(str(laptop_home), "dummy")
    assert spawned[-1][3:] == ["push"]


def test_laptop_mode_reads_remote_ssh_from_config_yaml(tmp_path):
    def home(name, text):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config.yaml").write_text(text, encoding="utf-8")
        return str(folder)

    assert inbox.laptop_mode(home("empty", "remote:\n  ssh: \"\"\n")) is False
    assert inbox.laptop_mode(home("commented", "# remote:\n#   ssh: srv@test\n")) is False
    assert inbox.laptop_mode(home("absent", "brief:\n  max_chars: 100\n")) is False
    assert inbox.laptop_mode(home("block", "remote:\n  ssh: srv@test\n  machine: x\n")) is True
    assert inbox.laptop_mode(home("inline", "remote: {ssh: srv@test}\n")) is True


def test_the_laptop_worker_does_nothing_and_creates_no_database(homes, monkeypatch):
    laptop, _server = homes
    _queue(laptop, ["hello"])
    worker = Worker(home=str(laptop), config=_laptop_config())
    try:
        assert worker.run_once() == {"files": 0, "lines": 0, "skipped_agents": [], "errors": 0}
    finally:
        worker.close()
    assert not (laptop / "db").exists()
    assert (laptop / "inbox" / "dummy" / f"{SESSION}.jsonl").exists()


# ------------------------------------------------------------------- label


def test_the_brief_shows_the_machine_of_a_previous_session(tmp_path):
    from weftctx import brief

    home = tmp_path / "home"
    (home / "db").mkdir(parents=True)
    store = ContextStore(str(home / "db" / "plugin.db"))
    store.create_session("codex:old", "cli", agent="codex", cwd="/work/proj",
                         host_meta={"machine": MACHINE})
    store.add_event(session_id="codex:old", segment_id="seg", event_type="user_message",
                    role="user", content="old work", token_estimate=5)
    config = PluginConfig({"adapter_capabilities": ["memory"], "embedding_dim": 2})

    text = brief.build(str(home), "codex", "now", "startup", "/work/proj", config) or ""

    assert "codex@laptop" in text


def test_source_label_shows_the_machine(tmp_path):
    store = ContextStore(str(tmp_path / "label.db"))
    store.create_session("codex:s1", "cli", agent="codex", cwd="/work/proj",
                         host_meta={"machine": MACHINE})
    store.create_session("codex:s2", "cli", agent="codex")

    sources = store.get_session_sources(["codex:s1", "codex:s2"])
    # engine stub with remote_machine pinned empty: the test is about the
    # no-configured-name case; the 0.9.0 built-in default is the production "main"
    tools = ContextTools(None, None, None, None,
                         types.SimpleNamespace(config={"remote_machine": ""}))
    label = tools._source_label("2026-11-18T10:00:00+00:00", sources["codex:s1"])
    assert label.split(" · ")[0] == f"codex@{MACHINE}"
    assert label.endswith("· /work/proj")
    assert tools._source_label("2026-11-18T10:00:00+00:00",
                               sources["codex:s2"]).split(" · ")[0] == "codex"


# ------------------------------------------------------------------ import


def _load_importer():
    spec = importlib.util.spec_from_file_location(
        "weftctx_import_mneme_codex_u11", ROOT / "scripts" / "import_mneme_codex.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _old_db(path):
    conn = sqlite3.connect(str(path))
    conn.executescript("""
        CREATE TABLE events (
            event_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn_id TEXT,
            type TEXT NOT NULL, role TEXT NOT NULL, timestamp TEXT NOT NULL,
            content_text TEXT, event_json TEXT, created_at_ms INTEGER
        );
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY, data TEXT,
            project_isolation_key TEXT, created_at_ms INTEGER
        );
    """)
    session = "33333333-3333-4333-8333-333333333333"
    conn.execute("INSERT INTO sessions VALUES (?, ?, NULL, 1)",
                 (session, json.dumps({"metadata": {"cwd": "/work/old"}})))
    conn.execute(
        "INSERT INTO events VALUES (?, ?, 't1', 'CODEX_HOOK', 'USER', ?, ?, ?, 1)",
        ("e1", session, "2026-01-02T10:00:00+00:00", "Codex hook UserPromptSubmit\nPrompt: hi",
         json.dumps({"metadata": {"codex_hook_event": "UserPromptSubmit"}})))
    conn.commit()
    conn.close()
    return session


def test_import_writes_the_machine_on_every_envelope(tmp_path, monkeypatch):
    importer = _load_importer()
    old = tmp_path / "old" / "mneme.db"
    old.parent.mkdir(parents=True)
    session = _old_db(old)
    home = tmp_path / "home"
    monkeypatch.setattr(importer, "_run_worker",
                        lambda home: {"files": 1, "lines": 2, "skipped_agents": [], "errors": 0})

    assert importer.main([str(old), "--home", str(home), "--machine", MACHINE]) == 0

    queue_file = home / "inbox" / "codex" / f"import-mneme-{session}.jsonl"
    envelopes = [json.loads(line) for line in queue_file.read_text(encoding="utf-8").splitlines()]
    assert len(envelopes) == 2
    assert {item["machine"] for item in envelopes} == {MACHINE}


# ------------------------------------------------------------------ doctor


def _laptop_home(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "remote:\n  ssh: srv@test\n  machine: laptop\n", encoding="utf-8")
    return home


def test_doctor_laptop_no_probe(tmp_path, monkeypatch):
    home = _laptop_home(tmp_path)
    _queue(home, ["hello"])
    monkeypatch.setattr(remote, "run_remote",
                        lambda *args, **kwargs: pytest.fail("--no-probe must not touch the network"))
    out = io.StringIO()

    assert run_doctor(str(home), out=out, probe=False) == 0

    text = out.getvalue()
    assert "Ноутбук: память на сервере srv@test" in text
    assert "База и сервисы — на сервере" in text
    assert "Эмбеддинги" not in text and "Реранкер" not in text
    assert "Связь с сервером не проверялась" in text
    assert "ждут отправки" in text


def test_doctor_laptop_probes_the_server_version(tmp_path, monkeypatch):
    from weftctx.cli import _version

    home = _laptop_home(tmp_path)
    local = _version()
    monkeypatch.setattr(remote, "run_remote",
                        lambda config, args, stdin, timeout: (0, f"weftctx {local}\n".encode(), ""))
    out = io.StringIO()
    assert run_doctor(str(home), out=out, probe=True) == 0
    assert f"Сервер отвечает: weftctx {local}." in out.getvalue()

    monkeypatch.setattr(remote, "run_remote",
                        lambda config, args, stdin, timeout: (0, b"weftctx 0.0.1\n", ""))
    out = io.StringIO()
    assert run_doctor(str(home), out=out, probe=True) == 0
    assert "Версии разные" in out.getvalue()

    monkeypatch.setattr(remote, "run_remote",
                        lambda config, args, stdin, timeout: (255, b"", "ssh: connection refused"))
    out = io.StringIO()
    assert run_doctor(str(home), out=out, probe=True) == 1
    assert "Сервер не отвечает по SSH" in out.getvalue()
