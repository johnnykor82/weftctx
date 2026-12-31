"""Режим ноутбука, шаг Н2: MCP через SSH, справка с сервера, setup и install.

SSH здесь не запускается: `remote.run_remote` и `remote.spawn_remote` подменены
локальными вызовами `weftctx.cli` с домашней папкой сервера. Все данные — в
tmp_path; ни одна настоящая папка не трогается.
"""
import io
import json
import os
import pathlib
import subprocess
import sys

import pytest
import yaml

from weftctx import inbox, install as install_cmd, mcp_server, remote, setup as setup_cmd, strings, transfer
from weftctx import config as config_module
from weftctx.cli import _version
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.store import ContextStore
from weftctx.worker import Worker

ROOT = pathlib.Path(__file__).resolve().parents[2]
AGENT = "codex"
MACHINE = "laptop"
SERVER_MACHINE = "srvbox"
SESSION = "s1"
PROJECT = "/work/proj"
NEW_SESSION = "s-new"
LOCAL = "jk@server"

SERVER_CONFIG_YAML = """\
agents:
  codex:
    read: shared
    session_brief: on
retrieval:
  embedding:
    enabled: false
    endpoint: "http://127.0.0.1:9"
    model: "none"
    api_key: ""
    dim: 2
  reranker:
    enabled: false
    endpoint: "http://127.0.0.1:9"
    model: "none"
    api_key: ""
enrichment:
  enabled: false
  endpoint: "http://127.0.0.1:9"
  model: "none"
  api_key: ""
"""


# ------------------------------------------------------------------ helpers


@pytest.fixture(autouse=True)
def no_spawn(monkeypatch):
    """The server's `receive` would start a real worker; tests only count it."""
    spawned = []
    monkeypatch.setattr(inbox, "spawn_worker", lambda home, agent: spawned.append((home, agent)))
    return spawned


def _env(home):
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env.update(WEFTCTX_HOME=str(home), PYTHONPATH="")
    return env


def _server_home(tmp_path):
    home = tmp_path / "server"
    home.mkdir()
    (home / "config.yaml").write_text(SERVER_CONFIG_YAML, encoding="utf-8")
    return home


def _laptop_home(tmp_path):
    home = tmp_path / "laptop"
    home.mkdir()
    (home / "config.yaml").write_text(
        f"remote:\n  ssh: {LOCAL}\n  machine: {MACHINE}\n", encoding="utf-8")
    return home


def _laptop_config(**extra):
    return PluginConfig({"remote_ssh": LOCAL, "remote_machine": MACHINE,
                         "embedding_dim": 2, "embedding_enabled": False,
                         "llm_enrichment_enabled": False, "reranker_enabled": False,
                         **extra})


def _server_config():
    return PluginConfig({"adapter_capabilities": ["memory"], "embedding_dim": 2,
                         "embedding_enabled": False, "llm_enrichment_enabled": False,
                         "reranker_enabled": False})


def _local_spawn(server):
    """Stand-in for ssh: the server's own `weftctx mcp` as a local child."""
    def spawn(config, args):
        assert list(args[:1]) == ["mcp"], args
        assert list(args[args.index("--machine") + 1:]) == [MACHINE], args
        return subprocess.Popen([sys.executable, "-m", "weftctx.cli", *args],
                                cwd=str(ROOT), env=_env(server),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)
    return spawn


def _relay(requests, server, laptop, spawn=None, config=None):
    """Run the laptop's MCP server on these requests; return the host's frames."""
    payload = b"".join(
        (line if isinstance(line, bytes) else json.dumps(line).encode("utf-8")) + b"\n"
        for line in requests)
    out = io.BytesIO()
    mcp_server.serve_laptop(config or _laptop_config(), AGENT, MACHINE,
                            io.BytesIO(payload), out, home=str(laptop),
                            spawn=spawn or _local_spawn(server))
    return [json.loads(line) for line in out.getvalue().decode("utf-8").splitlines()
            if line.strip()]


def _init(request_id=1):
    return {"jsonrpc": "2.0", "id": request_id, "method": "initialize",
            "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                       "clientInfo": {"name": "test", "version": "1"}}}


def _call(request_id, name, arguments):
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call",
            "params": {"name": name, "arguments": arguments}}


def _text_of(frame):
    return frame["result"]["content"][0]["text"]


def _record_on_server(laptop, server, monkeypatch):
    """A laptop event that really reaches the server's queue and database."""
    inbox.append_event(str(laptop), AGENT, "SessionStart",
                       {"session_id": SESSION, "source": "startup", "cwd": PROJECT},
                       SESSION)
    inbox.append_event(str(laptop), AGENT, "UserPromptSubmit",
                       {"session_id": SESSION, "prompt": "zebra crossing notes",
                        "cwd": PROJECT}, SESSION)

    def receive(config, args, stdin_bytes, timeout):
        assert list(args[:2]) == ["receive", "--machine"], args
        out = io.StringIO()
        code = transfer.receive(str(server), args[2], io.BytesIO(stdin_bytes), out,
                                _server_config())
        return code, out.getvalue().encode("utf-8"), ""

    monkeypatch.setattr(remote, "run_remote", receive)
    assert transfer.push(str(laptop), config=_laptop_config()) == 0

    db_path = os.path.join(str(server), "db", "plugin.db")
    config = _server_config()

    def engine(agent):
        core = WeftCore(db_path, config, agent=agent)
        core.indexer.get_embedding = lambda text: []
        core.indexer.get_embeddings_batch = lambda texts: [[] for _ in texts]
        return core

    worker = Worker(home=str(server), config=config, engine_factory=engine)
    try:
        assert worker.run_once()["errors"] == 0
    finally:
        worker.close()


# ------------------------------------------------------- the server's server


def test_the_laptop_relays_the_server_and_its_search_finds_the_laptops_event(
        tmp_path, monkeypatch):
    server, laptop = _server_home(tmp_path), _laptop_home(tmp_path)
    _record_on_server(laptop, server, monkeypatch)

    frames = _relay([
        _init(),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        _call(3, "context_search",
              {"query": "zebra", "session": "all", "segment": "all"}),
    ], server, laptop)

    assert [frame["id"] for frame in frames] == [1, 2, 3]
    assert frames[0]["result"]["instructions"] == strings.t("mcp.instructions", "en")
    assert len(frames[1]["result"]["tools"]) == 8
    result = frames[2]["result"]
    assert result["isError"] is False
    assert "zebra crossing notes" in _text_of(frames[2])
    # The record was written by the laptop, and the server's own label says so.
    assert f"{AGENT}@{MACHINE}" in _text_of(frames[2])
    # A laptop keeps no memory of its own: no database appears next to the queue.
    assert not (laptop / "db").exists()


def test_a_child_that_fails_at_start_is_answered_with_the_offline_error(tmp_path):
    server, laptop = _server_home(tmp_path), _laptop_home(tmp_path)

    def dead_child(config, args):
        return subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(255)"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)

    frames = _relay([
        _init(1),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        _call(3, "context_search", {"query": "anything"}),
        _call(4, "fetch_event", {"event_id": "e1"}),
    ], server, laptop, spawn=dead_child)

    assert [frame["id"] for frame in frames] == [1, 2, 3, 4]   # no id left hanging
    assert "is unavailable" in frames[0]["result"]["instructions"]
    assert frames[0]["result"]["serverInfo"]["name"] == "weftctx"
    assert len(frames[1]["result"]["tools"]) == 8
    for frame in frames[2:]:
        assert frame["result"]["isError"] is True
        assert _text_of(frame) == strings.t("mcp.tool_unavailable", "en")


def test_a_child_that_dies_mid_session_answers_the_waiting_request(tmp_path):
    server, laptop = _server_home(tmp_path), _laptop_home(tmp_path)

    def dying_child(config, args):
        # Answers the first request, then the link is gone.
        script = ("import json, sys\n"
                  "line = sys.stdin.readline()\n"
                  "if line:\n"
                  "    message = json.loads(line)\n"
                  "    print(json.dumps({'jsonrpc': '2.0', 'id': message.get('id'),\n"
                  "                      'result': {'ok': True}}), flush=True)\n"
                  "sys.exit(255)\n")
        return subprocess.Popen([sys.executable, "-c", script],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)

    frames = _relay([
        _init(1),
        _call(2, "context_search", {"query": "anything"}),
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
    ], server, laptop, spawn=dying_child)

    by_id = {frame["id"]: frame for frame in frames}
    assert sorted(by_id) == [1, 2, 3]
    assert by_id[1]["result"] == {"ok": True}
    assert by_id[2]["result"]["isError"] is True
    assert _text_of(by_id[2]) == strings.t("mcp.tool_unavailable", "en")
    assert len(by_id[3]["result"]["tools"]) == 8


def test_the_server_accepts_and_logs_the_machine_option(tmp_path):
    server = _server_home(tmp_path)
    requests = "".join(json.dumps(line) + "\n" for line in (_init(),))
    result = subprocess.run(
        [sys.executable, "-m", "weftctx.cli", "mcp", "--agent", AGENT,
         "--no-worker", "--machine", MACHINE],
        cwd=str(ROOT), env=_env(server), input=requests, capture_output=True,
        text=True, timeout=20)

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["id"] == 1
    log = (server / "logs" / "mcp.log").read_text(encoding="utf-8")
    assert MACHINE in log


# ------------------------------------------------------------- the brief


def _server_output(server, seen=None):
    """Stand-in for ssh: the server's own `weftctx hook-output`."""
    def run(config, args, stdin_bytes, timeout):
        assert list(args[:1]) == ["hook-output"], args
        if seen is not None:
            seen.append((dict(config), list(args), timeout))
        finished = subprocess.run(
            [sys.executable, "-m", "weftctx.cli", "hook-output", args[1], args[2]],
            cwd=str(ROOT), env=_env(server), input=stdin_bytes,
            capture_output=True, timeout=20)
        return finished.returncode, finished.stdout, finished.stderr.decode("utf-8", "replace")
    return run


def _seed_previous_session(server):
    """One finished session of this agent in this folder, made on the server."""
    (server / "db").mkdir(exist_ok=True)
    store = ContextStore(os.path.join(str(server), "db", "plugin.db"), embedding_dim=2)
    store.create_session(f"{AGENT}:old", "cli", agent=AGENT, cwd=PROJECT,
                         host_meta={"machine": SERVER_MACHINE})
    store.add_event(session_id=f"{AGENT}:old", segment_id="seg", event_type="user_message",
                    role="user", content="old work on the server", token_estimate=5)


def _session_start(session=NEW_SESSION, cwd=PROJECT):
    return json.dumps({"session_id": session, "source": "startup", "cwd": cwd,
                       "hook_event_name": "SessionStart"})


def test_the_session_start_brief_of_a_laptop_comes_from_the_server(tmp_path, monkeypatch,
                                                                   capsys):
    server, laptop = _server_home(tmp_path), _laptop_home(tmp_path)
    _seed_previous_session(server)
    seen = []
    monkeypatch.setattr(remote, "run_remote", _server_output(server, seen))
    capsys.readouterr()             # the store prints its path; the hook output is ours

    assert inbox.hook_main(AGENT, "SessionStart", _session_start(), str(laptop)) == 0

    out = capsys.readouterr().out.strip()
    frames = [json.loads(line) for line in out.splitlines() if line.strip()]
    assert len(frames) == 1
    hook_output = frames[0]["hookSpecificOutput"]
    assert hook_output["hookEventName"] == "SessionStart"
    assert f"{AGENT}@{SERVER_MACHINE}" in hook_output["additionalContext"]
    # The event itself is still queued here, as on the server.
    assert (laptop / "inbox" / AGENT / f"{NEW_SESSION}.jsonl").exists()
    # One SSH round trip, and the host waits no longer than the 4 s limit.
    (config, args, timeout), = seen
    assert args == ["hook-output", AGENT, "SessionStart"]
    assert timeout == 4.0
    assert config["remote_ssh"] == LOCAL


@pytest.mark.parametrize("answer", [
    (255, b"", "ssh: connect to host server port 22: no route to host"),
    (255, b"", "ssh timeout after 4 s"),
])
def test_a_failed_brief_is_one_short_line_and_the_hook_exits_zero(tmp_path, monkeypatch,
                                                                 capsys, answer):
    laptop = _laptop_home(tmp_path)
    monkeypatch.setattr(remote, "run_remote", lambda *args, **kwargs: answer)

    assert inbox.hook_main(AGENT, "SessionStart", _session_start(), str(laptop)) == 0

    frames = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(frames) == 1
    assert (frames[0]["hookSpecificOutput"]["additionalContext"]
            == strings.t("inbox.offline_brief", "en"))
    assert "will reach the server later" in strings.t("inbox.offline_brief", "en")
    assert (laptop / "inbox" / AGENT / f"{NEW_SESSION}.jsonl").exists()
    log = (laptop / "logs" / "hooks.log").read_text(encoding="utf-8")
    assert "server brief failed" in log


def test_the_hook_path_imports_neither_yaml_nor_the_config_module(tmp_path):
    laptop = _laptop_home(tmp_path)
    script = f"""
import json, sys
from weftctx import inbox, remote

seen = []

def run(config, args, stdin_bytes, timeout):
    seen.append((dict(config), list(args), timeout))
    return 255, b"", "ssh: no route"

remote.run_remote = run
payload = json.dumps({{"session_id": "s1", "source": "startup", "cwd": "{PROJECT}"}})
code = inbox.hook_main("{AGENT}", "SessionStart", payload, {str(laptop)!r})
print(json.dumps({{
    "code": code,
    "yaml": "yaml" in sys.modules,
    "config": "weftctx.config" in sys.modules,
    "called": seen,
}}))
"""
    finished = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT),
                              env=_env(laptop), capture_output=True, text=True, timeout=30)

    assert finished.returncode == 0, finished.stderr
    answer = json.loads(finished.stdout.strip().splitlines()[-1])
    assert answer["code"] == 0
    assert answer["yaml"] is False
    assert answer["config"] is False
    (config, args, timeout), = answer["called"]
    assert args == ["hook-output", AGENT, "SessionStart"]
    assert timeout == 4.0


def test_the_pre_tool_use_answer_stays_local_on_a_laptop(tmp_path, monkeypatch, capsys):
    laptop = _laptop_home(tmp_path)
    monkeypatch.setattr(remote, "run_remote",
                        lambda *args, **kwargs: pytest.fail("PreToolUse stays local"))

    payload = json.dumps({"session_id": SESSION, "cwd": PROJECT,
                          "hook_event_name": "PreToolUse", "tool_name": "mcp__weftctx__context_search",
                          "tool_input": {"query": "x"}})
    assert inbox.hook_main("claude_code", "PreToolUse", payload, str(laptop)) == 0

    answer = json.loads(capsys.readouterr().out.strip())
    updated = answer["hookSpecificOutput"]["updatedInput"]
    assert updated["_session"] == SESSION and updated["_cwd"] == PROJECT
    assert not (laptop / "inbox" / "claude_code").exists()


# ----------------------------------------------------------------- setup


def _services_yaml():
    return (
        "retrieval:\n"
        "  embedding:\n"
        "    enabled: true\n"
        "    endpoint: http://embed.test:1\n"
        "    model: embed-model\n"
        "    api_key: key-1234\n"
        "    dim: 8\n"
        "  reranker:\n"
        "    enabled: true\n"
        "    endpoint: http://rerank.test:1\n"
        "    model: rerank\n"
        "    api_key: key-5678\n"
        "enrichment:\n"
        "  enabled: true\n"
        "  endpoint: http://llm.test:1\n"
        "  model: small\n"
        "  api_key: key-9012\n"
    )


def _home_with_services(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(_services_yaml(), encoding="utf-8")
    return home


def _no_questions(prompt):
    raise AssertionError(f"unexpected prompt: {prompt!r}")


def _read_yaml(home):
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


def test_setup_remote_writes_the_link_and_keeps_the_service_keys(tmp_path, monkeypatch):
    home = _home_with_services(tmp_path)
    local = _version()
    seen = []

    def run(config, args, stdin_bytes, timeout):
        seen.append((dict(config), list(args), timeout))
        return 0, f"weftctx {local}\n".encode("utf-8"), ""

    monkeypatch.setattr(setup_cmd.remote, "run_remote", run)
    out = io.StringIO()

    code = setup_cmd.run_setup(str(home), out=out, input_fn=_no_questions,
                               secret_fn=_no_questions, remote_target=LOCAL,
                               machine=MACHINE)

    text = out.getvalue()
    assert code == 0
    assert [(item[0]["remote_ssh"], item[1], item[2]) for item in seen] == [
        (LOCAL, ["--version"], 10.0)]
    document = _read_yaml(home)
    assert document["remote"]["ssh"] == LOCAL
    assert document["remote"]["machine"] == MACHINE
    # The services are the server's; nothing of them was rewritten here.
    assert document["retrieval"]["embedding"]["endpoint"] == "http://embed.test:1"
    assert document["retrieval"]["embedding"]["model"] == "embed-model"
    assert document["retrieval"]["embedding"]["api_key"] == "key-1234"
    assert document["retrieval"]["embedding"]["dim"] == 8
    assert document["retrieval"]["reranker"]["api_key"] == "key-5678"
    assert document["enrichment"]["api_key"] == "key-9012"
    assert f"Режим: ноутбук — память на сервере {LOCAL}" in text
    assert f"✓ Сервер отвечает: weftctx {local}." in text
    assert "качество поиска и справки будет серверным" in text
    assert "Проверка: weftctx doctor" in text


def test_setup_asks_about_the_second_computer_first(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(setup_cmd.remote, "run_remote",
                        lambda *args, **kwargs: (0, b"weftctx 1.0.0\n", ""))
    answers = ["да", LOCAL]

    def input_fn(prompt):
        return answers.pop(0) if answers else ""

    out = io.StringIO()
    code = setup_cmd.run_setup(str(home), out=out, input_fn=input_fn,
                               secret_fn=_no_questions, machine=MACHINE)

    assert code == 0
    assert "Это второй компьютер, память которого живёт на сервере? (да/нет)" in out.getvalue()
    assert f"Адрес сервера для SSH (например, user@server) [{LOCAL}]" not in out.getvalue()
    assert not answers
    assert f"Режим: ноутбук — память на сервере {LOCAL}" in out.getvalue()
    document = _read_yaml(home)
    assert document["remote"]["ssh"] == LOCAL
    assert document["remote"]["machine"] == MACHINE
    assert "retrieval" not in document      # the laptop writes no service keys


def test_setup_answering_no_returns_the_memory_to_this_machine(tmp_path):
    home = _home_with_services(tmp_path)
    (home / "config.yaml").write_text(
        f"remote:\n  ssh: {LOCAL}\n  machine: {MACHINE}\n" + _services_yaml(),
        encoding="utf-8")
    answers = ["нет"]                    # services: Enter keeps every shown value

    def input_fn(prompt):
        return answers.pop(0) if answers else ""

    out = io.StringIO()
    code = setup_cmd.run_setup(str(home), out=out, input_fn=input_fn,
                               secret_fn=lambda prompt: "", probe_fns={
                                   "embedding": lambda *a, **k: setup_cmd.services.
                                   ProbeResult(True, "", 8, 0.1),
                                   "reranker": lambda *a, **k: setup_cmd.services.
                                   ProbeResult(True, "", None, 0.1),
                                   "enrichment": lambda *a, **k: setup_cmd.services.
                                   ProbeResult(True, "", None, 0.1)})

    assert code == 0
    document = _read_yaml(home)
    assert document["remote"]["ssh"] == ""
    assert document["retrieval"]["embedding"]["endpoint"] == "http://embed.test:1"
    assert "Память: на этом компьютере" in out.getvalue()


# --------------------------------------------------------------- install


def test_install_in_laptop_mode_names_the_server_instead_of_the_mode(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("WEFTCTX_HOME", str(home))
    monkeypatch.setattr(config_module, "PLUGIN_DIR", str(home))
    (home / "config.yaml").write_text(
        f"remote:\n  ssh: {LOCAL}\n  machine: {MACHINE}\n", encoding="utf-8")
    folder = tmp_path / "codex"
    folder.mkdir()
    monkeypatch.setattr(install_cmd.shutil, "which",
                        lambda name: {"weftctx": "/usr/local/bin/weftctx",
                                      "claude": None}.get(name))
    out = io.StringIO()

    code = install_cmd.run_install("codex", config_dir=str(folder), yes=True, out=out)

    text = out.getvalue()
    assert code == 0
    assert f"Память на сервере {LOCAL}" in text
    assert "Режим:" not in text
    assert "ОГРАНИЧЕННЫЙ" not in text
    assert text.rstrip().endswith("Проверка: weftctx doctor")
