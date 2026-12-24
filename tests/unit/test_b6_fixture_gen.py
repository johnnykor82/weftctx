"""SPEC-WEFTCTX-05 B-6 fixture generator (reworked per Astra r2 review).

Captures ACTUAL select() assembled sequences for the real-Qwen4-tokenizer LCP stage
(stage 2, .a0-stand/b6_stage2.py). The reviewed native sequence (NOT assistant-only
appends):
  * first genuine trusted-UID user AFTER the cycle -> TAIL_STATE_V1 state header renders
    (write-once, whitelisted state facts; original user text LAST);
  * SAME user turn: assistant tool_call + tool result groups (full bijection), with
    goal/step MUTATED between calls -> the U1 header stays BYTE-IDENTICAL (no refresh
    mid-chain); mutated mid-chain state must not render anywhere (append-only layout);
  * next DISTINCT admitted-UID user with updated state -> fresh header containing the
    NEW sentinel; the old U1 header unchanged;
  * system prompt + tools constant across the whole sequence.
An OLD-layout comparator (layout.tail_state=False) replays the SAME transcript/clock/
state changes. A LEGIT watermark/overflow rebuild scenario provides the reuse-vs-
rebuild contrast. TRUE per-output trace (call_mode/reason/cycle_id/calls_in_cycle/
effective_tokens) is captured; the test ASSERTS reuse for the sequence calls and a
legitimate reason for the rebuild call — not merely message-level LCP.
Q3 SYNTHETIC content only; fixtures stay in private scratch (pytest basetemp); no
model calls; deterministic. Bijection + group contiguity asserted per output.
"""
import json
import os

from test_b3_toolchain_rebuild import (WM, Clock, _assert_group_invariants, _engine,
                                       _last_call, _prefill_to_cycle, _shutdown,
                                       _tool_group)
from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.observability import Observability

SYSTEM = "HOST SYSTEM PROMPT: be helpful."
# synthetic tool definition (Q3) — exercises the template's tools rendering path
TOOLS = [{"type": "function", "function": {"name": "f", "description": "d",
         "parameters": {"type": "object", "properties": {"x": {"type": "string"}},
                        "required": ["x"]}}}]

# state sentinels: S0 at the first UID boundary, S1 mutated mid-chain (must NOT render),
# S2 at the next distinct UID boundary (fresh header)
S0 = {"goal": "B6-STATE-S0-GOAL", "current_step": "B6-STATE-S0-STEP",
      "last_tool": "B6-STATE-S0-TOOL"}
S1 = {"goal": "B6-STATE-S1-GOAL", "current_step": "B6-STATE-S1-STEP",
      "last_tool": "B6-STATE-S1-TOOL"}
S2 = {"goal": "B6-STATE-S2-GOAL", "current_step": "B6-STATE-S2-STEP",
      "last_tool": "B6-STATE-S2-TOOL"}
U1_UID, U2_UID = "uid-B6-U1", "uid-B6-U2"


def _set_state(eng, s):
    for k, v in s.items():
        eng._current_state[k] = v


def _msg_with_uid(prompt, uid):
    for m in prompt:
        if m.get("message_uid") == uid:
            return m
    return None


def _body(prompt):
    return "\n".join(str(m.get("content")) for m in prompt
                     if isinstance(m.get("content"), str))


def _cap(eng, out):
    rec = _last_call(eng)
    return {"messages": out,
            "trace": {k: rec.get(k) for k in ("call_mode", "reason", "cycle_id",
                                              "calls_in_cycle", "effective_tokens")}}


def _run_uid_sequence(tmp_path, name, tail_state):
    """ONE deterministic transcript: cycle -> U1(S0) -> 3 tool groups (state S1 mutated
    between calls) -> U2(S2). Same clock/content/state changes for NEW and OLD."""
    clock = Clock()
    eng = _engine(tmp_path / f"{name}.db", clock, tail_state=tail_state,
                  assembly_min_steps_between_rebuilds=100000, **WM)
    host = DummyHost(eng, context_window=6000, system_prompt=SYSTEM)
    host.start(f"saw-b6-{name}")
    eng.observability = Observability(trace_path=str(tmp_path / f"{name}.jsonl"))
    chat = _prefill_to_cycle(eng, clock, host)
    outputs = []

    # --- first genuine trusted-UID user after the cycle: state header renders (S0) ---
    _set_state(eng, S0)
    chat.append({"role": "user", "content": "B6 FIRST TASK " + "lorem " * 20,
                 "message_uid": U1_UID})
    clock.t += 30.0
    out1 = host.call(list(chat))
    outputs.append(_cap(eng, out1))
    header_u1 = (_msg_with_uid(out1, U1_UID) or {}).get("content", "")

    # --- SAME turn: tool call/result groups; goal/step MUTATED to S1 between calls ---
    identical, s1_leaked = True, False
    for g in range(3):
        a, r = _tool_group(g, words=25)
        chat.append(a)
        chat.append(r)
        clock.t += 5.0
        _set_state(eng, S1)  # live state mutates mid-chain
        out = host.call(list(chat))
        outputs.append(_cap(eng, out))
        m = _msg_with_uid(out, U1_UID)
        if m is None or m.get("content") != header_u1:
            identical = False  # header refreshed mid-chain => write-once violated
        if S1["goal"] in _body(out) or S1["current_step"] in _body(out):
            s1_leaked = True  # mid-chain state must not render until the next UID boundary
        _assert_group_invariants(out)

    # --- next DISTINCT admitted-UID user with updated state: fresh header (S2) ---
    _set_state(eng, S2)
    chat.append({"role": "user", "content": "B6 SECOND TASK " + "lorem " * 20,
                 "message_uid": U2_UID})
    clock.t += 30.0
    out_final = host.call(list(chat))
    outputs.append(_cap(eng, out_final))
    m1 = _msg_with_uid(out_final, U1_UID)
    m2 = _msg_with_uid(out_final, U2_UID)
    header_u2 = (m2 or {}).get("content", "")
    # Controlled sentinels = goal/last_tool (the engine does NOT derive them). The engine
    # DERIVES current_step from the incoming user message (new admitted turn), so the
    # header's step line is checked via the engine-recognized user text instead — it still
    # proves the header carries the state current AT THAT occurrence (write-once per UID).
    checks = {
        "header_u1_byte_identical_across_chain": identical,
        "header_u1_unchanged_at_u2": m1 is not None and m1.get("content") == header_u1,
        "s0_goal_in_u1_header": S0["goal"] in header_u1,
        "u1_text_in_u1_header": "B6 FIRST TASK" in header_u1,
        "s2_goal_in_u2_header": S2["goal"] in header_u2,
        "u2_text_in_u2_header": "B6 SECOND TASK" in header_u2,
        "s1_never_rendered_midchain": not s1_leaked,
        "mandatory_users_present": "B6 FIRST TASK" in _body(out_final)
                                   and "B6 SECOND TASK" in _body(out_final),
    }
    if tail_state:
        # TAIL_STATE_V1 whitelist header also carries last_tool
        checks["s0_last_tool_in_u1_header"] = S0["last_tool"] in header_u1
    _shutdown(eng)
    return outputs, checks


def test_b6_fixture_gen(tmp_path):
    fx = {"system": SYSTEM, "tools": TOOLS,
          "meta": {"q3_synthetic": True, "sentinels": {"S0": S0, "S1": S1, "S2": S2},
                   "u1_uid": U1_UID, "u2_uid": U2_UID},
          "scenarios": {}}

    # --- NEW (TAIL_STATE_V1) native UID sequence ---
    new_outputs, new_checks = _run_uid_sequence(tmp_path, "b6new", tail_state=True)
    fx["scenarios"]["native_uid_sequence_tail_state"] = {
        "outputs": new_outputs, "checks": new_checks}
    modes = [o["trace"]["call_mode"] for o in new_outputs]
    assert modes == ["sawtooth_reuse"] * len(new_outputs), \
        f"sequence must be pure REUSE (no rebuild), got {modes}"
    assert all(new_checks.values()), f"tail-state checks failed: {new_checks}"

    # --- OLD comparator: SAME transcript / clock / state changes, flag off ---
    old_outputs, old_checks = _run_uid_sequence(tmp_path, "b6old", tail_state=False)
    fx["scenarios"]["native_uid_sequence_old"] = {
        "outputs": old_outputs, "checks": old_checks}
    old_modes = [o["trace"]["call_mode"] for o in old_outputs]
    assert old_modes == ["sawtooth_reuse"] * len(old_outputs), \
        f"OLD sequence must be pure REUSE, got {old_modes}"
    # OLD write-once: the U1 message must also stay byte-identical across the chain
    assert old_checks["header_u1_byte_identical_across_chain"], \
        "OLD layout: U1 message changed mid-chain (write-once violated)"
    assert old_checks["mandatory_users_present"], "OLD layout: mandatory user text lost"

    # --- LEGIT rebuild contrast: watermark/overflow fires mid tool-chain (min_steps=1) ---
    clock2 = Clock()
    eng2 = _engine(tmp_path / "b6rb.db", clock2, tail_state=True,
                   assembly_min_steps_between_rebuilds=1, **WM)
    host2 = DummyHost(eng2, context_window=6000, system_prompt=SYSTEM)
    host2.start("saw-b6-rb")
    eng2.observability = Observability(trace_path=str(tmp_path / "b6rb.jsonl"))
    chat2 = _prefill_to_cycle(eng2, clock2, host2)
    _set_state(eng2, S0)
    chat2.append({"role": "user", "content": "B6 REBUILD TASK " + "lorem " * 20,
                  "message_uid": "uid-B6-RB"})
    clock2.t += 30.0
    rb_outputs, rebuild_index, rec = [], None, None
    # admit the user occurrence (reuse) — captured as index 0 so a mid-chain rebuild
    # always has a captured reuse "before"
    rb_outputs.append(_cap(eng2, host2.call(list(chat2))))
    for g in range(60):
        a, r = _tool_group(g, words=45)
        chat2.append(a)
        chat2.append(r)
        clock2.t += 5.0
        _set_state(eng2, S1)
        rb_outputs.append(_cap(eng2, host2.call(list(chat2))))
        _assert_group_invariants(rb_outputs[-1]["messages"])
        rec = _last_call(eng2)
        if (rec.get("call_mode") == "sawtooth_rebuild"
                and rec.get("reason") in ("watermark", "overflow")):
            rebuild_index = len(rb_outputs) - 1
            break
    assert rebuild_index is not None and rebuild_index >= 1, \
        "no legitimate mid-chain rebuild captured"
    before, after = rb_outputs[rebuild_index - 1], rb_outputs[rebuild_index]
    assert before["trace"]["call_mode"] == "sawtooth_reuse"
    assert after["trace"]["call_mode"] == "sawtooth_rebuild"
    assert after["trace"]["reason"] in ("watermark", "overflow")
    fx["scenarios"]["legit_rebuild_tail_state"] = {
        "outputs": rb_outputs, "rebuild_index": rebuild_index,
        "checks": {"before_reuse": True, "after_legit_rebuild": True,
                   "reason": after["trace"]["reason"]}}
    _shutdown(eng2)

    path = tmp_path / "b6_fixtures.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fx, f, ensure_ascii=False)
    os.chmod(path, 0o600)  # private scratch hygiene
    print(f"B6 fixtures: n_new={len(new_outputs)} n_old={len(old_outputs)} "
          f"n_rb={len(rb_outputs)} rebuild_index={rebuild_index} "
          f"reason={after['trace']['reason']} checks_new={all(new_checks.values())}")