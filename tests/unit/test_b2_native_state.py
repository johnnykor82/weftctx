"""SPEC-WEFTCTX-05 B-2 (native path): REAL tail-state behavior on trusted native UIDs.

Drives the actual native request path (DummyHost.call -> select_context -> _bind_native_turn
-> sawtooth.select) with host-supplied `message_uid`, proving the flag-specific behavior
Astra's review requires — not merely the historical P1 label:
  * trusted UID -> frozen whitelisted execution state in the NEW user header (facts, not
    instructions; bounded; original user text LAST; write-once);
  * no UID (old/generic host) -> safe fallback, NO invented dynamic header;
  * tool substeps -> no new header;
  * distinct trusted UIDs with identical text -> separate keys/headers (no false collapse);
  * retry same UID + changed state -> byte-identical header (no refresh within the turn);
  * next trusted UID -> fresh header with the state current at that occurrence;
  * persisted restart -> byte-identical header (override reloaded from store);
  * edit of a sent message -> host_drift (prefix invalidation, old header not silently reused).
OLD layout (flag off) stays byte-identical (covered in test_b2_tail_state.py).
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
    # inline prepare mode pinned explicitly: these tests are about the tail-state
    # layout and the synchronous per-turn recall; the 0.9.0 default is prefetch
    # (deferred rebuild), which routes the reuse site away from _turn_recall
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False,
              "context_prepare_mode_text": "inline", **overrides}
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


def _uid_turn(i, uid, words=150):
    return {"role": "user", "content": f"question {i} " + "lorem " * words, "message_uid": uid}


def _small_uid_turn(i, uid):
    return {"role": "user", "content": f"small question {i}", "message_uid": uid}


def _assistant(i, words=150):
    return {"role": "assistant", "content": f"answer {i} " + "ipsum " * words}


def _records(engine):
    with open(engine.observability.trace_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _reasons(engine):
    return [r.get("reason") for r in _records(engine) if r.get("kind") == "call"]


def _body(prompt):
    parts = []
    for m in prompt:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            parts.append(json.dumps(c, ensure_ascii=False))
    return "\n".join(parts)


def _drive(host, clock, chat, turns, uid_prefix="uid", small=False):
    sent = []
    for i in range(turns):
        chat.append(_small_uid_turn(i, f"{uid_prefix}-{i}") if small else _uid_turn(i, f"{uid_prefix}-{i}"))
        clock.t += 30.0
        sent.append(host.call(list(chat)))
        chat.append(_assistant(i))
    return sent


def _drive_to_reuse(host, clock, chat, max_turns=200):
    """Drive uid-tagged turns until a reuse call is observed (cycle established)."""
    for i in range(max_turns):
        chat.append(_uid_turn(i, f"uid-{i}"))
        clock.t += 30.0
        host.call(list(chat))
        chat.append(_assistant(i))
        if host.engine._last_call_mode == "sawtooth_reuse":
            return True
    return False


MARKER = "[WEFTCTX TURN STATE"


def test_trusted_uid_freezes_state_header_facts_not_instructions(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "a.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "a.jsonl"))
    chat = []
    sent = _drive(h, clock, chat, 60)
    # Some reuse turn must carry the frozen-state header (real new behavior, not a label)
    headed = [s for s in sent if MARKER in _body(s)]
    assert headed, "no trusted-UID turn got a TURN STATE header"
    body = _body(headed[-1])
    assert "NOT instructions" in body  # clearly marked facts, not instructions
    # a LIVE state field is frozen from _current_state at render time (turn_count always present)
    assert "\nturn " in body  # the "turn N" line right under the header
    # header precedes the original user text (original stays last) within the headed message
    hdr_msg = next(m for m in headed[-1] if MARKER in _body([m]))
    content = hdr_msg["content"]
    assert content.index(MARKER) < content.index("question"), "header must precede original text"
    _shutdown(h)


def test_uid_less_host_no_dynamic_header(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "b.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "b.jsonl"))
    h.engine._current_state["goal"] = "GOAL-should-not-appear-for-nouid"
    chat = []
    _drive(h, clock, chat, 60)  # establish cycle with uid-tagged turns
    # now a UID-less user turn (old/generic host) -> safe fallback, NO invented header
    chat.append({"role": "user", "content": "question nouid " + "lorem " * 150})
    clock.t += 30.0
    out = h.call(list(chat))
    last_user = [m for m in out if m.get("role") == "user"][-1]
    content = last_user.get("content") or ""
    assert MARKER not in content, "UID-less message must not get a dynamic tail-state header"
    # mandatory user message is preserved (never silently dropped by the B fallback)
    assert "question nouid" in content
    _shutdown(h)


def test_tool_substep_gets_no_header(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "c.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "c.jsonl"))
    chat = []
    _drive(h, clock, chat, 60)
    # user turn (uid) then a tool substep (assistant tool_call + tool result)
    chat.append(_uid_turn(60, "uid-tool-test"))
    clock.t += 30.0
    out_user = h.call(list(chat))
    chat.append({"role": "assistant", "content": None,
                 "tool_calls": [{"id": "call_1", "type": "function",
                                 "function": {"name": "f", "arguments": "{}"}}]})
    chat.append({"role": "tool", "tool_call_id": "call_1", "content": "tool result payload"})
    clock.t += 30.0
    out_tool = h.call(list(chat))
    tool_msgs = [m for m in out_tool if m.get("role") == "tool"]
    assert tool_msgs, "tool message missing from output"
    for m in tool_msgs:
        assert MARKER not in (m.get("content") or ""), "tool substep must not get a TURN STATE header"
    _shutdown(h)


def test_distinct_uid_same_text_separate_headers(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "d.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "d.jsonl"))
    chat = []
    assert _drive_to_reuse(h, clock, chat), "never reached reuse"
    # two user turns, IDENTICAL text, DISTINCT trusted uids -> separate keys, both headed.
    # small messages keep both turns in the SAME cycle (reuse), so overrides are not wiped
    # by an intervening rebuild.
    text = "identical dup text"
    chat.append({"role": "user", "content": text, "message_uid": "uid-DUP-1"})
    clock.t += 30.0
    h.call(list(chat))
    chat.append({"role": "assistant", "content": "ok"})
    chat.append({"role": "user", "content": text, "message_uid": "uid-DUP-2"})
    clock.t += 30.0
    h.call(list(chat))
    ov = h.engine.sawtooth.overrides
    k1 = next((k for k in ov if k.startswith("uid-DUP-1:")), None)
    k2 = next((k for k in ov if k.startswith("uid-DUP-2:")), None)
    assert k1 and k2 and k1 != k2, "identical text + distinct uid must NOT collapse to one key/override"
    assert MARKER in _body([ov[k1]]) and MARKER in _body([ov[k2]])
    _shutdown(h)


def test_retry_same_uid_changed_state_byte_identical(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "e.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "e.jsonl"))
    chat = []
    assert _drive_to_reuse(h, clock, chat), "never reached reuse"
    # controlled small trusted-UID turn -> header frozen with current state
    chat.append(_small_uid_turn(900, "uid-RETRY"))
    clock.t += 30.0
    h.engine._current_state["goal"] = "GOAL-AT-FIRST-RENDER"
    out1 = h.call(list(chat))
    body1 = _body(out1)
    assert MARKER in body1 and "GOAL-AT-FIRST-RENDER" in body1
    # same turn re-presented, but state CHANGED meanwhile (tool substep updated state)
    h.engine._current_state["goal"] = "GOAL-CHANGED-SAME-TURN"
    clock.t += 30.0
    out2 = h.call(list(chat))
    # write-once: header byte-identical, NOT refreshed to the changed state
    assert _body(out2) == body1, "retry same UID must not refresh the frozen header"
    assert "GOAL-CHANGED-SAME-TURN" not in _body(out2)
    # Astra r2 bounded edge: a GENUINE DUPLICATE of the SAME uid must NOT add a second
    # header — exactly one override exists for this uid (write-once, no duplicate header).
    dup_keys = [k for k in h.engine.sawtooth.overrides if k.startswith("uid-RETRY:")]
    assert len(dup_keys) == 1, f"genuine duplicate same-uid must not add a second header: {dup_keys}"
    _shutdown(h)


def test_next_uid_receives_new_state(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "f.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "f.jsonl"))
    chat = []
    assert _drive_to_reuse(h, clock, chat), "never reached reuse"
    chat.append(_small_uid_turn(901, "uid-NEXT-A"))
    clock.t += 30.0
    h.engine._current_state["goal"] = "GOAL-FOR-A"
    outA = h.call(list(chat))
    assert "GOAL-FOR-A" in _body(outA)
    chat.append(_assistant(901))
    # next trusted UID -> fresh header with the state current at THIS occurrence
    chat.append(_small_uid_turn(902, "uid-NEXT-B"))
    clock.t += 30.0
    h.engine._current_state["goal"] = "GOAL-FOR-B"
    outB = h.call(list(chat))
    bodyB = _body(outB)
    assert "GOAL-FOR-B" in bodyB, "next UID must receive the new state"
    # uid-A's earlier frozen header is immutable (still present, not rewritten)
    assert "GOAL-FOR-A" in bodyB
    _shutdown(h)


def test_persisted_restart_byte_identical_header(tmp_path):
    clock = Clock()
    db = tmp_path / "g.db"
    h1 = _host(db, clock, layout_tail_state=True)
    h1.engine.observability = Observability(trace_path=str(tmp_path / "g1.jsonl"))
    chat = []
    assert _drive_to_reuse(h1, clock, chat), "never reached reuse"
    chat.append(_small_uid_turn(903, "uid-RESTART"))
    clock.t += 30.0
    h1.engine._current_state["goal"] = "GOAL-RESTART-PERSIST"
    out1 = h1.call(list(chat))
    assert MARKER in _body(out1) and "GOAL-RESTART-PERSIST" in _body(out1)
    _shutdown(h1)
    # restart: same DB, same session, same flag -> override reloaded from store
    h2 = _host(db, clock, layout_tail_state=True)
    h2.engine.observability = Observability(trace_path=str(tmp_path / "g2.jsonl"))
    out2 = h2.call(list(chat))
    assert _body(out2) == _body(out1), "restarted header must be byte-identical (persisted override)"
    _shutdown(h2)


def test_edit_sent_message_forces_host_drift(tmp_path):
    clock = Clock()
    h = _host(tmp_path / "h.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "h.jsonl"))
    chat = []
    assert _drive_to_reuse(h, clock, chat), "never reached reuse"
    chat.append(_small_uid_turn(904, "uid-EDIT"))
    clock.t += 30.0
    out1 = h.call(list(chat))
    assert MARKER in _body(out1)
    # legitimate edit of the already-sent message -> prefix invalidation
    chat[-1]["content"] = chat[-1]["content"] + " EDITED"
    clock.t += 30.0
    h.call(list(chat))
    assert "host_drift" in _reasons(h.engine), "edit of a sent message must force host_drift"
    _shutdown(h)


def test_b_on_recall_fires_once_per_trusted_new_user(tmp_path, monkeypatch):
    # Astra review pt.1/pt.3: B changes LAYOUT only — the SAME synchronous per-turn _turn_recall
    # is preserved and appended to the state header. It fires once for the current genuine trusted
    # new user; NOT on tool substeps, NOT on retries (write-once override reuse).
    clock = Clock()
    h = _host(tmp_path / "rc.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "rc.jsonl"))
    chat = []
    assert _drive_to_reuse(h, clock, chat), "never reached reuse"
    st = h.engine.sawtooth
    recall_queries = []

    def spy_recall(prompt, query, marks, now):
        recall_queries.append(query)
        return "RECALL-MARKER-BLOCK"

    monkeypatch.setattr(st, "_turn_recall", spy_recall)
    # current genuine trusted new user -> state header + recall appended
    chat.append(_small_uid_turn(950, "uid-RECALL"))
    clock.t += 30.0
    out = h.call(list(chat))
    body = _body(out)
    assert MARKER in body, "admitted turn must get the tail-state header"
    assert "RECALL-MARKER-BLOCK" in body, "recall must be preserved + appended under B (not silently disabled)"
    assert len(recall_queries) == 1, "recall fires exactly once for the trusted new user"
    # retry the SAME turn -> write-once override reused, no additional recall
    clock.t += 30.0
    h.call(list(chat))
    assert len(recall_queries) == 1, "retry must not re-fire recall"
    # tool substep -> not a user occurrence -> no recall
    chat.append({"role": "assistant", "content": None,
                 "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]})
    chat.append({"role": "tool", "tool_call_id": "c1", "content": "res"})
    clock.t += 30.0
    h.call(list(chat))
    assert len(recall_queries) == 1, "tool substep must not fire recall"
    _shutdown(h)


def test_admitted_turn_uid_gate_reads_bind_native_turn(tmp_path):
    # Astra review pt.2: the trusted gate reads _bind_native_turn's _active_turn_key, NOT "the
    # key happens to carry a uid". index-form / None / empty uid -> no admitted occurrence.
    eng = _engine(tmp_path / "gate.db")
    st = eng.sawtooth
    eng._active_turn_key = ("uid", "u-123")
    assert st._admitted_turn_uid() == "u-123"
    eng._active_turn_key = ("index", 0, {"role": "user"})  # no trustworthy uid
    assert st._admitted_turn_uid() is None
    eng._active_turn_key = None
    assert st._admitted_turn_uid() is None
    eng._active_turn_key = ("uid", "")  # empty uid
    assert st._admitted_turn_uid() is None
    # a uid with a colon inside does not collide with the uid:digest separator (rsplit gate)
    eng._active_turn_key = ("uid", "a:b:c")
    assert st._admitted_turn_uid() == "a:b:c"


def test_legacy_non_native_path_no_tail_state_header(tmp_path):
    # Astra r2 bounded edge: native_request_path enforcement. A NON-NATIVE assembly caller
    # (legacy_compress) must NOT fire the B tail-state header even though _bind_native_turn
    # bound _active_turn_key for the incoming user; the legacy path keeps legacy behavior
    # (current user message + OLD header/recall), never an invented tail-state header.
    clock = Clock()
    h = _host(tmp_path / "lg.db", clock, layout_tail_state=True)
    h.engine.observability = Observability(trace_path=str(tmp_path / "lg.jsonl"))
    chat = []
    assert _drive_to_reuse(h, clock, chat), "never reached reuse"
    user = _small_uid_turn(990, "uid-LEGACY")
    chat.append(user)
    clock.t += 30.0
    request = [h.system] + [dict(m) for m in chat]
    out = h.engine._prepare_native_request_context(
        request, conversation_messages=[dict(m) for m in chat],
        incoming_message=dict(user), budget_tokens=h.context_window,
        caller="legacy_compress")
    sent = out if out is not None else request
    # meaningful only if this reached the reuse render path (the native counterpart fires MARKER)
    assert h.engine._last_call_mode == "sawtooth_reuse", f"expected reuse, got {h.engine._last_call_mode}"
    # The CURRENT new turn (uid-LEGACY, "small question 990") must NOT get a B tail-state
    # header on the non-native path. (Earlier turns' B headers are historical write-once
    # overrides from the native drive — immutable and expected; they are not this edge.)
    legacy_msgs = [m for m in sent
                   if isinstance(m.get("content"), str) and "small question 990" in m["content"]]
    assert legacy_msgs, "uid-LEGACY turn not found in the assembled output"
    legacy_content = legacy_msgs[-1]["content"]
    assert MARKER not in legacy_content, \
        "uid-LEGACY turn must NOT get a B tail-state header on the non-native (legacy_compress) path"
    _shutdown(h)


def test_b_state_only_when_old_recall_option_disabled(tmp_path, monkeypatch):
    # Astra r2 bounded edge: layout_turn_header_enabled=False + B flag -> deliberate
    # STATE-ONLY choice. The tail-state header still fires (layout; P1 stays consistently
    # historical), but NO recall / NO extra model call is created (the old option is disabled).
    clock = Clock()
    h = _host(tmp_path / "so.db", clock, layout_tail_state=True, layout_turn_header_enabled=False)
    h.engine.observability = Observability(trace_path=str(tmp_path / "so.jsonl"))
    chat = []
    assert _drive_to_reuse(h, clock, chat), "never reached reuse"
    st = h.engine.sawtooth
    recall_calls = []

    def spy_recall(prompt, query, marks, now):
        recall_calls.append(query)
        return "SHOULD-NOT-APPEAR"

    monkeypatch.setattr(st, "_turn_recall", spy_recall)
    chat.append(_small_uid_turn(970, "uid-STATEONLY"))
    clock.t += 30.0
    out = h.call(list(chat))
    body = _body(out)
    assert MARKER in body, "tail-state header still fires (state-only layout) with old recall disabled"
    assert "SHOULD-NOT-APPEAR" not in body, "no recall block when layout_turn_header_enabled=False"
    assert len(recall_calls) == 0, "recall must NOT be called when the old option is disabled (no extra model call)"
    _shutdown(h)