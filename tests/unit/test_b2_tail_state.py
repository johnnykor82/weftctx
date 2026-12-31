"""SPEC-WEFTCTX-05 B-2: tail-state layout — P1 state historical, append-only tail,
boundary fail-safe (no trusted UID -> keep current user/pairs), prefix invalidation.

Boundary = trusted admitted/durable occurrence turn UID (NOT tool step / last role / equal
text); retry/resume -> byte-identical header; legitimate edit/branch/forget invalidates and
never rewrites a committed override. OLD layout (flag off) stays byte-identical (golden).
"""
import json

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.observability import Observability

WINDOW = 20_000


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


def _reasons(engine):
    return [r.get("reason") for r in _records(engine) if r.get("kind") == "call"]


def _body(sent):
    parts = []
    for prompt in sent:
        for m in prompt:
            c = m.get("content")
            if isinstance(c, str):
                parts.append(c)
            elif isinstance(c, list):
                parts.append(json.dumps(c, ensure_ascii=False))
    return "\n".join(parts)


def test_p1_state_historical_under_tail_state(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "a.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "a.jsonl"))
    chat = []
    sent = _calls(h, clock, 0, 60, chat)
    first = [s for s in sent if s and s[0] != h.system][0]
    assert "historical snapshot at rebuild" in _body([first])
    _shutdown(h)


def test_p1_state_plain_under_old_layout_golden(tmp_path):
    # flag OFF -> pre-B byte-identical P1 label (no historical marker)
    clock = Clock()
    h = _host(tmp_path / "b.db", clock)
    h.engine.observability = Observability(trace_path=str(tmp_path / "b.jsonl"))
    chat = []
    sent = _calls(h, clock, 0, 60, chat)
    first = [s for s in sent if s and s[0] != h.system][0]
    body = _body([first])
    assert "[EXECUTION STATE]" in body and "historical snapshot" not in body
    _shutdown(h)


def test_append_only_between_rebuilds_under_tail_state(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "c.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "c.jsonl"))
    chat = []
    sent = _calls(h, clock, 0, 90, chat)
    modes = [m for m in _modes(h.engine) if m != "sawtooth_pass"]
    assembled = [s for s in sent if s and s[0] != h.system]
    rebuild_idx = {i for i, m in enumerate(modes) if m == "sawtooth_rebuild"}
    for i in range(1, len(assembled)):
        prev, cur = assembled[i - 1], assembled[i]
        if i in rebuild_idx:
            continue
        assert cur[:len(prev)] == prev, f"call {i}: not append-only under tail_state"
    _shutdown(h)


def test_fail_safe_no_trusted_uid_keeps_current_user(tmp_path):
    # old/generic host (no message_uid): under tail_state the boundary fails safe —
    # the current user message is NEVER dropped; tool/user pairs stay intact.
    clock = Clock()
    h = _host(tmp_path / "d.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "d.jsonl"))
    chat = []
    sent = _calls(h, clock, 0, 60, chat)
    last = sent[-1]
    # the newest user content is present in the assembled output (not lost)
    users = [m for m in chat if m["role"] == "user"]
    assert any(users[-1]["content"] in _body([last]) for _ in [0])
    # no synthetic user/system role invented between tool pairs (roles stay valid)
    roles = {m.get("role") for m in last}
    assert roles <= {"system", "user", "assistant", "tool"}
    _shutdown(h)


def test_prefix_mutation_forces_host_drift(tmp_path):
    # a legitimate edit to an already-sent message changes the cycle prefix ->
    # validate_cycle_prefix invalidates -> host_drift rebuild (fail closed, no silent reuse)
    clock = Clock()
    h = _host(tmp_path / "e.db", clock)
    h.engine.observability = Observability(trace_path=str(tmp_path / "e.jsonl"))
    chat = []
    _calls(h, clock, 0, 60, chat)
    # mutate the LAST user message (it is in the sent prefix / recent seed)
    users = [m for m in chat if m["role"] == "user"]
    target = users[-1]
    target["content"] = target["content"] + " EDITED"
    clock.t += 30.0
    h.call(list(chat))
    assert "host_drift" in _reasons(h.engine), "prefix mutation must force host_drift"
    _shutdown(h)


def test_retry_same_turn_byte_identical_header_under_tail_state(tmp_path):
    # retry/resume of the same committed turn -> the turn header override is reused
    # byte-identically (write-once); the header is not re-rendered from drifted state.
    clock = Clock()
    h = _host(tmp_path / "f.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "f.jsonl"))
    chat = []
    _calls(h, clock, 0, 60, chat)
    r1 = h.call(list(chat))
    r2 = h.call(list(chat))  # retry the identical request (same committed turn)
    # byte-identical: the write-once turn header override is reused, no re-render drift
    assert r1 == r2
    _shutdown(h)