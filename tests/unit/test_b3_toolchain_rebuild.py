"""SPEC-WEFTCTX-05 B-3 (reworked per Astra review): a REAL rebuild MID tool-chain under
TAIL_STATE_V1 (B explicitly ON). ONE trusted user occurrence + many sequential tool
call/result groups within the SAME turn; a model call after each COMPLETE tool group. The
test proves a watermark(H)/overflow rebuild fires while the last role is `tool` (same user
UID, NO new user message), and that the rebuild output:
  * invents NO roles — tool groups stay contiguous (no user/system inside a call/result group);
  * keeps a FULL BIJECTION — every assistant tool_call id <-> its tool result, same group;
  * preserves the mandatory latest user AND the ACTUAL state sentinel (goal/step/last_tool)
    in the historical P1 (TAIL_STATE_V1) / preserved turn header;
  * agrees with the B-4 pure cycle-prefix validator.
Plus an OLD-layout comparator (same invariants, flag off) and the topic boundary fact: topic
rebuild only fires at a NEW user boundary (code requires tail[-1].role == "user"), so it is
verified at the legal next user, NOT forced mid-tool. Deterministic synthetic; NO model calls.
"""
import json

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.observability import Observability
from weftctx_plugin.weftctx import sawtooth
from weftctx_plugin.weftctx.core import WeftCore

# explicit watermarks -> deterministic H/overflow crossing (0 < L < H <= hard <= window)
WM = {"assembly_context_window_tokens": 6000, "assembly_high_watermark_tokens": 2500,
      "assembly_low_watermark_tokens": 1500, "assembly_hard_max_tokens": 5000}
SENT = {"goal": "SENTINEL-GOAL-B3", "current_step": "SENTINEL-STEP-B3", "last_tool": "SENTINEL-TOOL-B3"}


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _engine(db, clock=None, tail_state=True, **overrides):
    # inline prepare mode pinned explicitly: these tests isolate the rebuild
    # decisions (topic/watermark); the 0.9.0 default prefetch adds a deferred
    # rebuild path (deferred_apply) that changes the recorded reason
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False, "assembly_min_steps_between_rebuilds": 1,
              "layout_tail_state": tail_state,
              "context_prepare_mode_text": "inline", **WM, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    if clock is not None:
        eng.sawtooth.clock = clock
    return eng


def _shutdown(eng):
    for attr in ("_embed_executor", "_enrichment_executor"):
        ex = getattr(eng, attr, None)
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


def _records(eng):
    with open(eng.observability.trace_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _last_call(eng):
    calls = [r for r in _records(eng) if r.get("kind") == "call"]
    return calls[-1] if calls else {}


def _set_sentinels(eng):
    for k, v in SENT.items():
        eng._current_state[k] = v


def _prefill_to_cycle(eng, clock, host, n=30):
    """Drive LARGE uid user->assistant turns until an assembly CYCLE exists (sawtooth is
    pass-through while effective < H, so the conversation must cross H to create a cycle)."""
    chat = []
    for i in range(n):
        chat.append({"role": "user", "content": f"prefill {i} " + "lorem " * 150,
                     "message_uid": f"pf-{i}"})
        clock.t += 30.0
        host.call(list(chat))
        chat.append({"role": "assistant", "content": f"done {i} " + "ipsum " * 100})
        clock.t += 30.0
        host.call(list(chat))
        if eng.sawtooth.cycle is not None:
            return chat
    raise AssertionError("prefill never created an assembly cycle")


def _tool_group(i, words=45):
    """One assistant tool_call + its tool result (a complete group). The tool NAME is the
    last_tool sentinel: the engine sets _current_state['last_tool'] = tool_call event's
    tool_name during ingestion (core.py ~2219), so naming the chain's tool with the sentinel
    makes the rendered last_tool a controlled value that reflects the LIVE chain."""
    call_id = f"call_{i}"
    tool_name = SENT["last_tool"]
    assistant = {"role": "assistant", "content": "", "message_uid": f"tc-{i}",
                 "tool_calls": [{"id": call_id, "type": "function",
                                 "function": {"name": tool_name,
                                              "arguments": json.dumps({"i": i})}}]}
    result = {"role": "tool", "tool_call_id": call_id, "name": tool_name,
              "message_uid": f"tr-{i}", "content": "output " + "x " * words}
    return assistant, result


def _assert_group_invariants(prompt):
    """No invented role inside a group + full call<->result bijection (same group)."""
    # full bijection: set of assistant tool_call ids == set of tool result tool_call_ids
    call_ids = [tc["id"] for m in prompt if m.get("role") == "assistant"
                for tc in m.get("tool_calls") or []]
    result_ids = [m["tool_call_id"] for m in prompt if m.get("role") == "tool"]
    assert set(call_ids) == set(result_ids), \
        f"call/result bijection broken: calls={sorted(set(call_ids))} results={sorted(set(result_ids))}"
    assert len(call_ids) == len(result_ids), "duplicate call or result id"
    # no user/system role interrupts an assistant tool_call and its result (group contiguous)
    for i, m in enumerate(prompt):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            ids = {tc["id"] for tc in m["tool_calls"]}
            for j in range(i + 1, len(prompt)):
                mj = prompt[j]
                if mj.get("role") == "tool" and mj.get("tool_call_id") in ids:
                    break
                assert mj.get("role") not in ("user", "system"), \
                    "invented user/system role breaks a tool call/result group"


def _run_tool_chain(eng, clock, host, chat, groups=40):
    """ONE trusted user occurrence + `groups` sequential tool groups; call after each group.
    Returns (rebuild_record, rebuild_prompt, history_at_rebuild) for the FIRST mid-chain
    watermark/overflow rebuild (last role == tool, same user UID, no new user)."""
    user = {"role": "user", "content": "long tool chain task " + "lorem " * 30,
            "message_uid": "uid-CHAIN"}
    chat.append(user)
    clock.t += 30.0
    _set_sentinels(eng)
    host.call(list(chat))  # first call of the turn (user occurrence admitted)
    user_uid = "uid-CHAIN"
    for g in range(groups):
        a, r = _tool_group(g)
        chat.append(a)
        chat.append(r)
        clock.t += 5.0
        _set_sentinels(eng)  # fresh state right before this call
        before_mode = eng._last_call_mode
        prompt = host.call(list(chat))
        rec = _last_call(eng)
        # mid-chain rebuild: fired on THIS call, last role is tool, no new user since uid-CHAIN
        if (rec.get("call_mode") == "sawtooth_rebuild"
                and rec.get("reason") in ("watermark", "overflow")
                and chat[-1].get("role") == "tool"):
            return rec, prompt, list(chat), user_uid
    raise AssertionError(f"no mid-chain watermark/overflow rebuild in {groups} groups "
                         f"(last mode={eng._last_call_mode})")


def test_b3_mid_tool_chain_watermark_rebuild_tail_state(tmp_path):
    clock = Clock()
    eng = _engine(tmp_path / "b3.db", clock, tail_state=True)
    host = DummyHost(eng, context_window=6000, system_prompt="HOST SYSTEM PROMPT: be helpful.")
    host.start("saw-b3")
    eng.observability = Observability(trace_path=str(tmp_path / "b3.jsonl"))
    chat = _prefill_to_cycle(eng, clock, host)
    rec, prompt, hist_at_rebuild, user_uid = _run_tool_chain(eng, clock, host, chat)

    # 1) the rebuild is REAL and MID tool-chain: reason watermark/overflow, last role=tool,
    #    same user UID present, NO new user message added after uid-CHAIN
    assert rec["reason"] in ("watermark", "overflow")
    assert hist_at_rebuild[-1]["role"] == "tool"
    users_after_chain = [m for m in hist_at_rebuild if m.get("role") == "user"
                         and m.get("message_uid") not in (user_uid,) and not str(m.get("message_uid", "")).startswith("pf-")]
    assert not users_after_chain, "a NEW user message appeared mid-chain"
    assert any(m.get("message_uid") == user_uid for m in hist_at_rebuild)

    # 2) no invented roles + full call<->result bijection in the rebuild output
    _assert_group_invariants(prompt)

    # 3) mandatory latest user preserved + ACTUAL state sentinel in historical P1 / header
    body = "\n".join(str(m.get("content")) for m in prompt if isinstance(m.get("content"), str))
    assert "long tool chain task" in body, "mandatory latest user not preserved"
    for k, v in SENT.items():
        assert v in body, f"actual state sentinel {k}={v} missing from rebuild output (P1/header)"

    # 4) B-4 pure validator agrees with the actual cycle after rebuild
    st = eng.sawtooth
    snap, prog = st.cycle["snapshot"], st.cycle["progress"]
    keys = [sawtooth.message_key(m, m.get("message_uid")) for m in hist_at_rebuild]
    valid, start, first_diff = sawtooth.validate_cycle_prefix(snap["anchor_key"], prog["sent_keys"], keys)
    assert valid, f"cycle prefix invalid after rebuild (start={start}, first_diff={first_diff})"
    _shutdown(eng)


def test_b3_mid_tool_chain_rebuild_old_layout_comparator(tmp_path):
    # OLD layout (flag OFF): the SAME mid-chain rebuild invariants hold (B changes layout,
    # not rebuild correctness). State sentinel lives in the frozen P1 (no historical marking).
    clock = Clock()
    eng = _engine(tmp_path / "b3old.db", clock, tail_state=False)
    host = DummyHost(eng, context_window=6000, system_prompt="HOST SYSTEM PROMPT: be helpful.")
    host.start("saw-b3old")
    eng.observability = Observability(trace_path=str(tmp_path / "b3old.jsonl"))
    chat = _prefill_to_cycle(eng, clock, host)
    rec, prompt, hist_at_rebuild, user_uid = _run_tool_chain(eng, clock, host, chat)
    assert rec["reason"] in ("watermark", "overflow")
    assert hist_at_rebuild[-1]["role"] == "tool"
    _assert_group_invariants(prompt)
    body = "\n".join(str(m.get("content")) for m in prompt if isinstance(m.get("content"), str))
    assert "long tool chain task" in body
    for k, v in SENT.items():
        assert v in body, f"OLD layout: state sentinel {k} missing"
    _shutdown(eng)


def test_b3_topic_rebuild_actual_at_legal_user_boundary(tmp_path):
    # Astra r2 (exact review): PROVE an ACTUAL topic rebuild (reason=="topic") at the legal
    # NEW user boundary. The real classifier needs embeddings (None in this synthetic harness
    # -> switched() is always False), so we SPY/MOCK topic.switched=True to isolate the
    # DECISION from content detection. Mid-tool, topic must NEVER fire even while the
    # classifier says "switched" — real control flow: sawtooth.select() requires
    # tail[-1].role=="user" (line ~362), so no artificial illegal branch is forced.
    clock = Clock()
    eng = _engine(tmp_path / "b3t.db", clock, tail_state=True,
                  topic_early_rebuild="threshold", topic_aware_seed=True,
                  assembly_min_steps_between_rebuilds=0, topic_switch_min_tokens=10)
    host = DummyHost(eng, context_window=6000, system_prompt="HOST SYSTEM PROMPT: be helpful.")
    host.start("saw-b3t")
    eng.observability = Observability(trace_path=str(tmp_path / "b3t.jsonl"))
    chat = _prefill_to_cycle(eng, clock, host)
    # isolate the classifier: spy/mock switched -> True for the whole post-prefill phase
    spy = []

    def _switched_spy(messages, keys):
        spy.append(1)
        return True

    eng.sawtooth.topic.switched = _switched_spy
    # (a) a user occurrence then a tool chain: topic may legitimately fire AT the user
    #     boundary, but must NEVER fire mid-tool (last role tool) even though switched=True
    chat.append({"role": "user", "content": "chain task " + "lorem " * 30, "message_uid": "uid-TC"})
    clock.t += 30.0
    host.call(list(chat))
    for g in range(12):
        a, r = _tool_group(g, words=60)
        chat.append(a)
        chat.append(r)
        clock.t += 5.0
        host.call(list(chat))
        rec = _last_call(eng)
        assert not (rec.get("reason") == "topic" and chat[-1].get("role") == "tool"), \
            "topic rebuild must NOT fire mid-tool even with switched=True (code requires a user boundary)"
    # (b) the next LEGAL new user boundary -> an ACTUAL topic rebuild fires (reason=="topic")
    chat.append({"role": "assistant", "content": "chain done " + "ipsum " * 20})
    chat.append({"role": "user", "content": "COMPLETELY DIFFERENT TOPIC: quantum chromodynamics "
                 + "lorem " * 60, "message_uid": "uid-TOPIC"})
    clock.t += 30.0
    prompt = host.call(list(chat))
    rec = _last_call(eng)
    assert rec.get("reason") == "topic", \
        f"expected an ACTUAL topic rebuild at the user boundary, got reason={rec.get('reason')!r}"
    assert spy, "topic classifier (switched) was not consulted at the user boundary"
    # state/pair invariants on the actual topic rebuild output
    _assert_group_invariants(prompt)
    body = "\n".join(str(m.get("content")) for m in prompt if isinstance(m.get("content"), str))
    assert "COMPLETELY DIFFERENT TOPIC" in body, "mandatory latest user not preserved in topic rebuild"
    assert SENT["last_tool"] in body, "state sentinel last_tool missing from topic rebuild output"
    _shutdown(eng)


def test_b3_overflow_hard_cap_distinct_from_watermark(tmp_path):
    # Astra r2: a DETERMINISTIC EXACT overflow case, DISTINCT from true H (watermark).
    # Watermark is blocked by a high min-steps (min_steps_ok False), so the ONLY rebuild that
    # can fire is the hard-cap fail-safe: effective > hard while the current mandatory single
    # tool group still FITS -> reason=="overflow" EXACTLY (not grouped with watermark).
    # Documented distinction: if the MANDATORY content itself exceeded hard, _rebuild would
    # raise PromptBudgetExceeded (sawtooth.py:692-696, caught at core.py:1260 -> adapter
    # fallback) instead of silently dropping / oversizing. Here the mandatory group FITS, so
    # it is a legitimate overflow rebuild, not a budget-exceeded fail-safe.
    clock = Clock()
    eng = _engine(tmp_path / "b3o.db", clock, tail_state=True,
                  assembly_min_steps_between_rebuilds=100000,
                  assembly_context_window_tokens=6000, assembly_high_watermark_tokens=2500,
                  assembly_low_watermark_tokens=1500, assembly_hard_max_tokens=3000)
    host = DummyHost(eng, context_window=6000, system_prompt="HOST SYSTEM PROMPT: be helpful.")
    host.start("saw-b3o")
    eng.observability = Observability(trace_path=str(tmp_path / "b3o.jsonl"))
    chat = _prefill_to_cycle(eng, clock, host)
    chat.append({"role": "user", "content": "overflow task " + "lorem " * 30, "message_uid": "uid-OVF"})
    clock.t += 30.0
    host.call(list(chat))
    found = None
    for g in range(80):
        a, r = _tool_group(g, words=45)  # small group: the mandatory single group FITS hard
        chat.append(a)
        chat.append(r)
        clock.t += 5.0
        prompt = host.call(list(chat))
        rec = _last_call(eng)
        if rec.get("call_mode") == "sawtooth_rebuild" and rec.get("reason") == "overflow":
            found = (rec, prompt, list(chat))
            break
    assert found is not None, "no deterministic overflow rebuild (effective never exceeded hard)"
    rec, prompt, hist = found
    assert rec["reason"] == "overflow"          # EXACT (watermark blocked by min-steps)
    assert hist[-1]["role"] == "tool"           # mid-chain (last role tool, same user turn)
    _assert_group_invariants(prompt)            # no silent drop: pairs intact
    body = "\n".join(str(m.get("content")) for m in prompt if isinstance(m.get("content"), str))
    assert "overflow task" in body, "mandatory latest user not preserved in overflow rebuild"
    _shutdown(eng)