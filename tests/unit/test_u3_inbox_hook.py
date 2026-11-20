"""Универсальная память, шаг 3: очередь событий хостов и команда `weftctx hook`.
"""
import json
import os
import pathlib
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from weftctx import cli, hosts, inbox
from weftctx.hosts import dummy

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAYLOAD = {"session_id": "sess-1", "text": "hello", "cwd": "/work/dir"}


def _lines(path):
    return pathlib.Path(path).read_text(encoding="utf-8").splitlines()


def _log(tmp_path):
    return (tmp_path / "logs" / "hooks.log").read_text(encoding="utf-8")


def _run_cli(args, home, payload=None, **env_extra):
    env = {k: v for k, v in os.environ.items() if k not in ("WEFTCTX_HOME", "PYTHONPATH")}
    env.update(HOME=str(home), WEFTCTX_HOME=str(home), **env_extra)
    return subprocess.run([sys.executable, "-m", "weftctx.cli", *args], cwd=ROOT, env=env,
                          input=payload, capture_output=True, text=True, timeout=60)


# ------------------------------------------------------------------ queue files


def test_append_event_writes_one_compact_envelope(tmp_path):
    path = inbox.append_event(str(tmp_path), "dummy", "user_message", PAYLOAD, "sess-1")

    assert path == str(tmp_path / "inbox" / "dummy" / "sess-1.jsonl")
    assert pathlib.Path(path).read_bytes().count(b"\n") == 1
    raw = pathlib.Path(path).read_text(encoding="utf-8")
    assert raw.endswith("\n") and ", " not in raw and '": ' not in raw

    envelope = json.loads(raw)
    assert envelope == {"v": 1, "ts": envelope["ts"], "agent": "dummy",
                        "event": "user_message", "payload": PAYLOAD}
    ts = datetime.fromisoformat(envelope["ts"])
    assert ts.tzinfo is not None and ts.utcoffset() == timezone.utc.utcoffset(None)


def test_append_event_keeps_order_and_non_ascii(tmp_path):
    inbox.append_event(str(tmp_path), "dummy", "user_message", {"text": "привет"}, "s")
    inbox.append_event(str(tmp_path), "dummy", "user_message", {"text": "мир"}, "s")
    lines = _lines(tmp_path / "inbox" / "dummy" / "s.jsonl")
    assert [json.loads(line)["payload"]["text"] for line in lines] == ["привет", "мир"]
    assert "привет" in lines[0]


def test_paths_and_safe_name(tmp_path):
    assert inbox.inbox_path("/h", "dummy", "a b/c") == "/h/inbox/dummy/a_b_c.jsonl"
    assert inbox.worker_lock_path("/h", "dummy") == "/h/inbox/dummy/.worker.lock"

    assert inbox.safe_name("sess-1_ok.9") == "sess-1_ok.9"
    assert inbox.safe_name('a/b\\c:d*?"<>|') == "a_b_c_d______"
    assert inbox.safe_name("") == "_nosession"
    assert inbox.safe_name(None) == "_nosession"
    assert len(inbox.safe_name("x" * 500)) == 200


def test_home_comes_from_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("WEFTCTX_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert inbox.home() == os.path.expanduser("~/.weftctx")
    monkeypatch.setenv("WEFTCTX_HOME", str(tmp_path / "custom"))
    assert inbox.home() == str(tmp_path / "custom")


def test_concurrent_appends_do_not_lose_or_tear_lines(tmp_path):
    script = (
        "import sys\n"
        "from weftctx import inbox\n"
        "home, count = sys.argv[1], int(sys.argv[2])\n"
        "for i in range(count):\n"
        "    inbox.append_event(home, 'dummy', 'tool', {'i': i, 'pad': 'x' * 200}, 's')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    workers = [subprocess.Popen([sys.executable, "-c", script, str(tmp_path), "200"],
                                cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True) for _ in range(8)]
    for worker in workers:
        _, stderr = worker.communicate(timeout=120)
        assert worker.returncode == 0, stderr

    lines = _lines(tmp_path / "inbox" / "dummy" / "s.jsonl")
    assert len(lines) == 1600
    indices = [json.loads(line)["payload"]["i"] for line in lines]
    assert sorted(indices) == sorted(list(range(200)) * 8)


# ------------------------------------------------------------------ hook_main


def test_hook_main_queues_valid_payload(tmp_path):
    assert inbox.hook_main("dummy", "user_message", json.dumps(PAYLOAD), str(tmp_path)) == 0
    lines = _lines(tmp_path / "inbox" / "dummy" / "sess-1.jsonl")
    assert len(lines) == 1
    assert json.loads(lines[0])["payload"] == PAYLOAD
    assert not (tmp_path / "logs").exists()


def test_hook_main_logs_bad_input_and_writes_nothing(tmp_path):
    raw = "{not json at all"
    assert inbox.hook_main("dummy", "user_message", raw, str(tmp_path)) == 0
    assert not (tmp_path / "inbox").exists()
    assert raw in _log(tmp_path)

    assert inbox.hook_main("dummy", "user_message", "[1, 2]", str(tmp_path)) == 0
    assert not (tmp_path / "inbox").exists()
    assert "not an object" in _log(tmp_path)


def test_hook_main_logs_unknown_agent(tmp_path):
    assert inbox.hook_main("nope", "user_message", json.dumps(PAYLOAD), str(tmp_path)) == 0
    assert not (tmp_path / "inbox").exists()
    assert "unknown agent" in _log(tmp_path) and "nope" in _log(tmp_path)


def test_hook_main_survives_unwritable_inbox(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    (tmp_path / "inbox").mkdir()
    os.chmod(tmp_path / "inbox", 0o500)
    try:
        assert inbox.hook_main("dummy", "user_message", json.dumps(PAYLOAD), str(tmp_path)) == 0
    finally:
        os.chmod(tmp_path / "inbox", 0o700)
    assert not (tmp_path / "inbox" / "dummy").exists()
    logged = _log(tmp_path)
    assert "user_message" in logged and '"payload"' in logged and "/work/dir" in logged


def test_hook_main_writes_stderr_when_home_is_unwritable(tmp_path, capsys):
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    os.chmod(blocked, 0o500)
    try:
        assert inbox.hook_main("dummy", "user_message", json.dumps(PAYLOAD),
                               str(blocked / "home")) == 0
    finally:
        os.chmod(blocked, 0o700)
    err = capsys.readouterr()
    assert err.out == ""
    assert "dummy/user_message" in err.err and len(err.err.splitlines()) == 1


# ------------------------------------------------------------------ flush triggers


def test_flush_events_spawn_worker(tmp_path, monkeypatch):
    spawned = []
    monkeypatch.setattr(inbox, "spawn_worker", lambda home, agent: spawned.append(agent))

    for event in ("stop", "pre_compact", "session_end"):
        inbox.hook_main("dummy", event, json.dumps(PAYLOAD), str(tmp_path))
        assert spawned == ["dummy"], event
        spawned.clear()

    for event in ("user_message", "tool", "session_start", "plan_update"):
        inbox.hook_main("dummy", event, json.dumps(PAYLOAD), str(tmp_path))
        assert spawned == [], event


def test_flush_does_not_spawn_while_worker_holds_the_lock(tmp_path, monkeypatch):
    spawned = []
    monkeypatch.setattr(inbox, "spawn_worker", lambda home, agent: spawned.append(agent))
    lock_path = pathlib.Path(inbox.worker_lock_path(str(tmp_path), "dummy"))
    lock_path.parent.mkdir(parents=True)
    handle = open(lock_path, "a", encoding="utf-8")
    try:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX)
        assert inbox.worker_running(str(tmp_path), "dummy") is True
        inbox.hook_main("dummy", "stop", json.dumps(PAYLOAD), str(tmp_path))
        assert spawned == []
    finally:
        handle.close()

    assert inbox.worker_running(str(tmp_path), "dummy") is False
    inbox.hook_main("dummy", "stop", json.dumps(PAYLOAD), str(tmp_path))
    assert spawned == ["dummy"]


# ------------------------------------------------------------------ host modules


def test_get_returns_module_only_for_known_agents():
    assert hosts.get("dummy") is dummy
    assert hosts.get("nope") is None
    assert hosts.HOSTS["dummy"] == "weftctx.hosts.dummy"
    assert hosts.HOSTS["claude_code"] == "weftctx.hosts.claude_code"


def test_dummy_session_id():
    assert dummy.session_id({"session_id": "abc"}) == "abc"
    assert dummy.session_id({"session_id": ""}) is None
    assert dummy.session_id({"session_id": 7}) is None
    assert dummy.session_id({}) is None


def test_dummy_to_events_all_kinds():
    to_events = dummy.to_events

    assert to_events("session_start", {}) == [
        {"kind": "session_start", "source": "startup", "host_meta": None}]
    assert to_events("session_start", {"source": "resume", "host_meta": {"model": "m"}}) == [
        {"kind": "session_start", "source": "resume", "host_meta": {"model": "m"}}]

    assert to_events("user_message", {}) == [{"kind": "user_message", "text": ""}]
    assert to_events("user_message", {"text": "hi"}) == [{"kind": "user_message", "text": "hi"}]

    assert to_events("tool", {"tool_use_id": "t1", "name": "Bash",
                              "input": {"cmd": "ls"}, "output": "a\nb"}) == [
        {"kind": "tool", "tool_use_id": "t1", "name": "Bash", "input": {"cmd": "ls"},
         "output": "a\nb", "error": False}]
    assert to_events("tool", {"output": None, "error": 1})[0]["output"] == ""
    assert to_events("tool", {"output": 12, "error": 1})[0]["output"] == "12"
    assert to_events("tool", {"output": "x", "error": 1})[0]["error"] is True

    assert to_events("stop", {"text": "done"}) == [{"kind": "assistant_message", "text": "done"}]
    assert to_events("stop", {"text": ""}) == []
    assert to_events("stop", {}) == []

    assert to_events("pre_compact", {"trigger": "manual"}) == [
        {"kind": "compaction", "phase": "pre", "trigger": "manual"}]
    assert to_events("post_compact", {}) == [
        {"kind": "compaction", "phase": "post", "trigger": None}]

    assert to_events("session_end", {}) == [{"kind": "session_end", "reason": None}]
    assert to_events("session_end", {"reason": "exit"}) == [
        {"kind": "session_end", "reason": "exit"}]

    assert to_events("plan_update", {"plan": {"steps": []}}) == [
        {"kind": "plan_update", "plan": {"steps": []}}]

    assert to_events("mystery", {"text": "hi"}) == []


def test_dummy_to_events_cwd_and_subagent_flags():
    event = dummy.to_events("user_message", {"text": "hi", "cwd": "/w", "subagent": True})[0]
    assert event["cwd"] == "/w" and event["subagent"] is True

    event = dummy.to_events("user_message", {"text": "hi", "cwd": "", "subagent": 0})[0]
    assert "cwd" not in event and "subagent" not in event

    event = dummy.to_events("stop", {"text": "hi", "cwd": 5})[0]
    assert "cwd" not in event


def test_flush_events_are_declared():
    assert dummy.FLUSH_EVENTS == {"stop", "pre_compact", "session_end"}


# ------------------------------------------------------------------ command


def test_cli_hook_subprocess_writes_queue(tmp_path):
    home = tmp_path / "home"
    result = _run_cli(["hook", "dummy", "user_message"], home, payload=json.dumps(PAYLOAD))
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""

    lines = _lines(home / "inbox" / "dummy" / "sess-1.jsonl")
    assert len(lines) == 1
    envelope = json.loads(lines[0])
    assert envelope["v"] == 1 and envelope["agent"] == "dummy"
    assert envelope["event"] == "user_message" and envelope["payload"] == PAYLOAD
    assert not (home / "logs").exists()


def test_cli_hook_subprocess_bad_stdin_still_exits_zero(tmp_path):
    home = tmp_path / "home"
    result = _run_cli(["hook", "dummy", "user_message"], home, payload="{{bad")
    assert result.returncode == 0
    assert result.stdout == ""
    assert not (home / "inbox").exists()
    assert "{{bad" in (home / "logs" / "hooks.log").read_text(encoding="utf-8")


def test_cli_hook_path_imports_no_heavy_modules(tmp_path):
    code = (
        "import io, json, sys\n"
        "import weftctx.cli as cli\n"
        "payload = json.dumps({'session_id': 's1', 'text': 'hi'}).encode('utf-8')\n"
        "sys.stdin = io.TextIOWrapper(io.BytesIO(payload), encoding='utf-8')\n"
        "assert cli.main(['hook', 'dummy', 'user_message']) == 0\n"
        "heavy = [name for name in ('weftctx.config', 'weftctx.core', 'yaml', 'numpy', 'sqlite3')\n"
        "         if name in sys.modules]\n"
        "print(json.dumps(heavy))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("WEFTCTX_HOME", "PYTHONPATH")}
    env.update(HOME=str(tmp_path), WEFTCTX_HOME=str(tmp_path / "home"))
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip()) == []
    assert len(_lines(tmp_path / "home" / "inbox" / "dummy" / "s1.jsonl")) == 1


def test_cli_help_and_version_unchanged(tmp_path):
    help_result = _run_cli([], tmp_path)
    assert help_result.returncode == 0
    assert "usage: weftctx" in help_result.stdout
    assert str(tmp_path) in help_result.stdout

    version_result = _run_cli(["--version"], tmp_path)
    assert version_result.returncode == 0
    assert version_result.stdout.startswith("weftctx ")


def test_main_returns_hook_result(tmp_path, monkeypatch):
    import io

    monkeypatch.setenv("WEFTCTX_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(
        io.BytesIO(json.dumps(PAYLOAD).encode("utf-8")), encoding="utf-8"))
    assert cli.main(["hook", "dummy", "user_message"]) == 0
    assert (tmp_path / "inbox" / "dummy" / "sess-1.jsonl").exists()


@pytest.mark.parametrize("argv", [["hook"], ["hook", "dummy"], ["hook", "dummy", "stop", "extra"], ["hook", "--bogus"]])
def test_bad_hook_command_line_exits_zero_and_logs(tmp_path, argv):
    env = dict(os.environ, HOME=str(tmp_path), WEFTCTX_HOME=str(tmp_path / "wx"), PYTHONPATH=str(ROOT))
    proc = subprocess.run([sys.executable, "-m", "weftctx.cli", *argv], input=b"{}",
                          capture_output=True, env=env, cwd=str(ROOT), timeout=30)
    assert proc.returncode == 0
    assert proc.stdout == b""
    assert "bad hook command line" in (tmp_path / "wx" / "logs" / "hooks.log").read_text()
