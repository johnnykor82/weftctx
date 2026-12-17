"""Ф3: sawtooth invariants INV-1..INV-8 and rebuild triggers (ТЗ §4, §7.1)."""
import json

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore

WINDOW = 20_000  # H = 14 000, L = 11 200, hard max = 17 000 (default ratios)


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _engine(db, clock=None, **overrides):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    if clock is not None:
        eng.sawtooth.clock = clock
    return eng


def _host(db, clock=None, session="saw", **overrides):
    host = DummyHost(_engine(db, clock, **overrides), context_window=WINDOW,
                     system_prompt="HOST SYSTEM PROMPT: be helpful.")
    host.start(session)
    return host


def _shutdown(*hosts):
    for host in hosts:
        for attr in ("_embed_executor", "_enrichment_executor"):
            ex = getattr(host.engine, attr, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)


def _turn(i, words=150):
    return [{"role": "user", "content": f"question {i} " + "lorem " * words},
            {"role": "assistant", "content": f"answer {i} " + "ipsum " * words}]


def _calls(host, clock, start, turns, chat, step=30.0):
    """Grow `chat` by `turns` turns; one model call per user message. Returns sent prompts."""
    sent = []
    for i in range(start, start + turns):
        user, reply = _turn(i)
        chat.append(user)
        clock.t += step
        sent.append(host.call(list(chat)))
        chat.append(reply)
    return sent


def _records(engine):
    with open(engine.observability.trace_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _modes(engine):
    return [r.get("call_mode") for r in _records(engine) if r.get("kind") == "call"]


@pytest.fixture
def host(tmp_path):
    from weftctx_plugin.observability import Observability
    clock = Clock()
    h = _host(tmp_path / "p.db", clock)
    h.engine.observability = Observability(trace_path=str(tmp_path / "trace.jsonl"))
    h.clock = clock
    yield h
    _shutdown(h)


def test_pass_through_until_high_watermark(host):
    chat = []
    sent = _calls(host, host.clock, 0, 5, chat)
    assert sent[-1] == [host.system] + chat[:-1]  # chat already holds the reply to that call
    assert set(_modes(host.engine)) == {"sawtooth_pass"}


def test_inv1_inv4_inv5_append_only_between_rebuilds(host):
    chat = []
    sent = _calls(host, host.clock, 0, 90, chat)
    modes = [m for m in _modes(host.engine) if m != "sawtooth_pass"]
    assert modes[0] == "sawtooth_rebuild" and modes.count("sawtooth_reuse") > 10
    users = [m for m in chat if m["role"] == "user"]
    first = next(i for i, s in enumerate(sent) if s[0] != host.system)
    assembled = sent[first:]
    rebuild_idx = {i for i, m in enumerate(modes) if m == "sawtooth_rebuild"}
    for i in range(1, len(assembled)):
        prev, cur = assembled[i - 1], assembled[i]
        assert cur[-1]["role"] == "user" and cur[-1]["content"].endswith(users[first + i]["content"])  # INV-5
        if i in rebuild_idx:
            continue
        assert cur[:len(prev)] == prev, f"call {i}: not append-only"  # INV-1
        assert cur[0] == prev[0]  # INV-4


def test_turn_header_written_once_and_replayed(host):
    chat = []
    sent = _calls(host, host.clock, 0, 70, chat)
    last = sent[-1]
    headed = [m for m in last if m["role"] == "user" and str(m["content"]).startswith("[WEFTCTX TURN")]
    assert headed, "new user messages after a rebuild carry a turn header"
    # the next call re-sends the headed message byte-for-byte
    nxt = _calls(host, host.clock, 70, 1, chat)[0]
    assert nxt[:len(last)] == last
    assert headed[-1] in nxt


def test_inv2_rebuild_is_deterministic(tmp_path):
    outs = []
    for name in ("a", "b"):
        clock = Clock()
        h = _host(tmp_path / f"{name}.db", clock)
        chat = []
        sent = _calls(h, clock, 0, 60, chat)
        outs.append([s for s in sent if s[0] != h.system][0])  # the first rebuild
        _shutdown(h)
    assert outs[0] == outs[1]


def test_inv7_tool_groups_stay_whole(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "t.db", clock)
    chat = []
    prompts = []
    for i in range(70):
        chat.append({"role": "user", "content": f"step {i} " + "lorem " * 60})
        clock.t += 30
        prompts.append(h.call(list(chat)))
        chat.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"i": i})}}]})
        chat.append({"role": "tool", "tool_call_id": f"c{i}", "name": "terminal", "content": "out " * 120})
        clock.t += 5
        prompts.append(h.call(list(chat)))
        chat.append({"role": "assistant", "content": f"done {i}"})
    for prompt in prompts:
        calls = set()
        for m in prompt:
            calls |= {tc["id"] for tc in m.get("tool_calls") or []}
            if m["role"] == "tool":
                assert m["tool_call_id"] in calls
    _shutdown(h)


def test_inv8_restart_continues_cycle_without_rebuild(tmp_path):
    from weftctx_plugin.observability import Observability
    clock = Clock()
    db = tmp_path / "r.db"
    h1 = _host(db, clock)
    chat = []
    # 59 turns size the conversation just below the high watermark with the
    # current [MEMORY ACCESS] hint (0.8.1: the hint grew, the old 60 crossed H).
    sent = _calls(h1, clock, 0, 59, chat)
    cycle = h1.engine.sawtooth.cycle["cycle_id"]
    _shutdown(h1)
    h2 = _host(db, clock)  # restart: same DB, resume of an existing session, hot cache
    h2.engine.observability = Observability(trace_path=str(tmp_path / "r.jsonl"))
    more = _calls(h2, clock, 59, 1, chat, step=60.0)
    assert h2.engine.sawtooth.cycle["cycle_id"] == cycle
    assert more[0][:len(sent[-1])] == sent[-1]
    assert _modes(h2.engine) == ["sawtooth_reuse"]
    _shutdown(h2)


def test_resume_with_cold_cache_rebuilds(tmp_path):
    from weftctx_plugin.observability import Observability
    clock = Clock()
    db = tmp_path / "c.db"
    knobs = {"assembly_cache_cold_after_seconds": 3600, "assembly_idle_min_savings_ratio": 0.0}
    h1 = _host(db, clock, **knobs)
    chat = []
    _calls(h1, clock, 0, 80, chat)
    _shutdown(h1)
    clock.t += 7200
    h2 = _host(db, clock, **knobs)
    h2.engine.observability = Observability(trace_path=str(tmp_path / "c.jsonl"))
    _calls(h2, clock, 80, 1, chat)
    recs = [r for r in _records(h2.engine) if r.get("kind") == "call"]
    assert recs[-1]["call_mode"] == "sawtooth_rebuild" and recs[-1]["reason"] == "resume_cold"
    _shutdown(h2)


def test_idle_rebuild_only_with_savings(host):
    host.engine.config._config["assembly_cache_cold_after_seconds"] = 600
    chat, i = [], 0
    while True:  # grow until a rebuild has just happened (prompt is back at ~L)
        _calls(host, host.clock, i, 1, chat)
        i += 1
        if _modes(host.engine)[-1] == "sawtooth_rebuild":
            break
    host.clock.t += 3600
    _calls(host, host.clock, i, 1, chat)  # cold cache, but nothing worth shrinking
    assert _modes(host.engine)[-1] == "sawtooth_reuse"
    marks = host.engine.sawtooth.watermarks()
    threshold = marks["low"] + int(marks["high"] * 0.1)  # default idle_min_savings_ratio
    i += 1
    while [r for r in _records(host.engine) if r.get("kind") == "call"][-1]["effective_tokens"] <= threshold + 400:
        _calls(host, host.clock, i, 1, chat)  # grow past L + savings, still below H
        i += 1
        assert _modes(host.engine)[-1] == "sawtooth_reuse"
    host.clock.t += 3600
    _calls(host, host.clock, i, 1, chat)
    recs = [r for r in _records(host.engine) if r.get("kind") == "call"]
    assert recs[-1]["reason"] == "idle"


def test_host_drift_forces_rebuild(host):
    chat = []
    _calls(host, host.clock, 0, 70, chat)
    edited = [dict(m) for m in chat]
    sent_keys = host.engine.sawtooth.cycle["progress"]["sent_keys"]
    # rewrite a message that is already in the frozen window
    idx = len(edited) - 6
    edited[idx]["content"] = "REWRITTEN BY HOST " + edited[idx]["content"]
    edited.append({"role": "user", "content": "next"})
    host.clock.t += 30
    host.call(edited)
    rec = [r for r in _records(host.engine) if r.get("kind") == "call"][-1]
    assert rec["call_mode"] == "sawtooth_rebuild" and rec["reason"] == "host_drift"
    assert sent_keys


def test_overflow_truncates_only_newest_message(host):
    chat = []
    # 59 turns: the conversation stays below H with the current hint, so the
    # oversized newest message is truncated instead of forcing a rebuild.
    sent = _calls(host, host.clock, 0, 59, chat)
    prev = sent[-1]
    chat.append({"role": "assistant", "content": "", "tool_calls": [
        {"id": "big", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]})
    chat.append({"role": "tool", "tool_call_id": "big", "name": "terminal", "content": "data " * 12_000})
    host.clock.t += 5
    out = host.call(list(chat))
    assert out[:len(prev)] == prev  # frozen prefix and earlier tail untouched
    assert out[-1]["role"] == "tool" and "WEFTCTX: сообщение обрезано" in out[-1]["content"]


def test_invalid_watermarks_fall_back_to_legacy(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "x.db", clock, assembly_low_watermark_tokens=20_000)  # L > H
    chat = []
    sent = _calls(h, clock, 0, 60, chat)
    assert sent[-1][0]["role"] == "system" and "[EXECUTION STATE]" in sent[-1][0]["content"]  # legacy layout
    _shutdown(h)
