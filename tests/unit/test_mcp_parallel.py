"""§21: the memory server runs tool calls in parallel; the laptop relay passes
answers that arrive out of order.

Every server here is in-process with a fake core whose ``tools`` answer after a
short pause or raise: no database, no network, no real host.
"""
import io
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from tests.unit.test_u7_mcp import AGENT, _config
from weftctx import mcp_server
from weftctx.config import DEFAULT_CONFIG
from weftctx.index import EmbeddingIndex
from weftctx.mcp_server import MemoryServer


class _SlowCore:
    """A read core whose tool calls sleep or raise per query."""

    def __init__(self, delays=None, failing=()):
        self.delays = dict(delays or {})
        self.failing = set(failing)
        outer = self

        class _Tools:
            def handle_tool_call(self, name, args, session_id):
                query = args.get("query")
                time.sleep(outer.delays.get(query, 0.0))
                if query in outer.failing:
                    raise RuntimeError(f"boom {query}")
                return json.dumps({"query": query})

        self.tools = _Tools()


class _Recorder(io.BytesIO):
    """stdout that remembers each frame and when it was written."""

    def __init__(self):
        super().__init__()
        self.frames = []
        self._lock = threading.Lock()

    def write(self, data):
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        if text.strip():
            with self._lock:
                self.frames.append((time.monotonic(), json.loads(text)))
        return super().write(data)


def _home(tmp_path):
    home = os.path.join(str(tmp_path), "home")
    os.makedirs(home, exist_ok=True)
    return home


def _server(tmp_path, core, **kwargs):
    kwargs.setdefault("start_worker", False)
    return MemoryServer(AGENT, _home(tmp_path), config=_config(), core_factory=lambda agent: core,
                        **kwargs)


def _frame(request_id, query, name="context_search"):
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call",
            "params": {"name": name, "arguments": {"query": query, "_session": "s1"}}}


def _payload(messages):
    return b"".join(json.dumps(message).encode("utf-8") + b"\n" for message in messages)


def _run(server, messages):
    out = _Recorder()
    server.serve(io.BytesIO(_payload(messages)), out)
    return out.frames


def _ids(frames):
    return [frame["id"] for _, frame in frames]


def _text(frame):
    return frame["result"]["content"][0]["text"]


# --------------------------------------------------------------- parallel calls


def test_two_slow_calls_run_at_the_same_time(tmp_path):
    server = _server(tmp_path, _SlowCore({"a": 0.4, "b": 0.4}), max_parallel=8)

    started = time.monotonic()
    frames = _run(server, [_frame(1, "a"), _frame(2, "b")])
    elapsed = time.monotonic() - started

    assert elapsed < 0.7
    assert sorted(_ids(frames)) == [1, 2]
    assert {json.loads(_text(frame))["query"] for _, frame in frames} == {"a", "b"}


def test_a_fast_call_answers_before_a_slow_one(tmp_path):
    server = _server(tmp_path, _SlowCore({"slow": 0.4}), max_parallel=8)

    frames = _run(server, [_frame(1, "slow"), _frame(2, "fast")])

    assert _ids(frames) == [2, 1]


def test_one_at_a_time_keeps_the_request_order(tmp_path):
    server = _server(tmp_path, _SlowCore({"a": 0.15, "b": 0.15}), max_parallel=1)

    started = time.monotonic()
    frames = _run(server, [_frame(1, "a"), _frame(2, "b")])
    elapsed = time.monotonic() - started

    assert _ids(frames) == [1, 2]
    assert elapsed >= 0.28


def test_a_failing_call_gets_its_own_error_and_does_not_block(tmp_path):
    server = _server(tmp_path, _SlowCore({"bad": 0.4}, failing={"bad"}), max_parallel=8)

    started = time.monotonic()
    frames = _run(server, [_frame(1, "bad"), _frame(2, "fast")])
    elapsed = time.monotonic() - started

    by_id = {frame["id"]: frame for _, frame in frames}
    assert sorted(by_id) == [1, 2]
    assert by_id[1]["error"]["code"] == -32603 and "boom bad" in by_id[1]["error"]["message"]
    assert json.loads(_text(by_id[2]))["query"] == "fast"
    # the fast answer is already there while the failing call is still running
    assert _ids(frames)[0] == 2
    assert elapsed < 0.7


def test_protocol_requests_are_answered_while_a_call_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "_version", lambda: "test")
    server = _server(tmp_path, _SlowCore({"slow": 0.5}), max_parallel=8)

    started = time.monotonic()
    frames = _run(server, [
        _frame(1, "slow"),
        {"jsonrpc": "2.0", "id": 2, "method": "initialize",
         "params": {"protocolVersion": "2025-11-25"}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
    ])

    assert _ids(frames) == [2, 3, 1]
    by_id = {frame["id"]: frame for _, frame in frames}
    assert by_id[2]["result"]["protocolVersion"] == "2025-11-25"
    assert len(by_id[3]["result"]["tools"]) == 8
    assert time.monotonic() - started < 1.5


def test_closing_stdin_waits_for_every_running_answer(tmp_path):
    server = _server(tmp_path, _SlowCore({"slow": 0.4}), max_parallel=8)

    started = time.monotonic()
    frames = _run(server, [_frame(1, "slow"), _frame(2, "fast")])
    elapsed = time.monotonic() - started

    assert sorted(_ids(frames)) == [1, 2]
    assert elapsed >= 0.35


# --------------------------------------------------------------- config


@pytest.mark.parametrize("config, expected", [
    ({}, 10),                             # missing → default (0.9.0: the production limit)
    ({"mcp_max_parallel": 0}, 1),
    ({"mcp_max_parallel": -4}, 1),
    ({"mcp_max_parallel": "x"}, 8),       # garbage → the _parallel_value literal 8
    ({"mcp_max_parallel": 3}, 3),
])
def test_max_parallel_comes_from_the_config(tmp_path, config, expected):
    server = MemoryServer(AGENT, _home(tmp_path), config=config, start_worker=False)

    assert server.max_parallel == expected
    # 0.9.0: the built-in default is the production limit
    assert DEFAULT_CONFIG["mcp_max_parallel"] == 10


def test_the_constructor_argument_wins_over_the_config(tmp_path):
    server = MemoryServer(AGENT, _home(tmp_path), config={"mcp_max_parallel": 1},
                          start_worker=False, max_parallel=3)

    assert server.max_parallel == 3


def test_the_last_query_verdict_is_per_thread(tmp_path):
    indexer = EmbeddingIndex(os.path.join(str(tmp_path), "plugin.db"), _config())
    assert indexer.last_query_semantic is True
    indexer.last_query_semantic = False

    seen = {}

    def other():
        seen["before"] = indexer.last_query_semantic
        indexer.last_query_semantic = True
        seen["own"] = indexer.last_query_semantic

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()

    assert seen == {"before": True, "own": True}
    assert indexer.last_query_semantic is False


# --------------------------------------------------------------- laptop relay


CHILD_ANSWERS_BACKWARDS = (
    "import json, sys\n"
    "lines = [sys.stdin.readline(), sys.stdin.readline()]\n"
    "messages = [json.loads(line) for line in lines if line]\n"
    "for message in reversed(messages):\n"
    "    print(json.dumps({'jsonrpc': '2.0', 'id': message['id'],\n"
    "                      'result': {'ok': message['id']}}), flush=True)\n"
)


def test_the_relay_passes_answers_out_of_order(tmp_path):
    def spawn(config, args):
        return subprocess.Popen([sys.executable, "-c", CHILD_ANSWERS_BACKWARDS],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)

    out = _Recorder()
    relay = mcp_server._Relay({}, AGENT, "machine", io.BytesIO(_payload([_frame(1, "a"),
                                                                       _frame(2, "b")])),
                              out, home=_home(tmp_path), spawn=spawn)

    relay.serve()

    assert _ids(out.frames) == [2, 1]
    assert [frame["result"] for _, frame in out.frames] == [{"ok": 2}, {"ok": 1}]
    assert relay._pending == {}
