"""SPEC-WEFTCTX-05 C-8 (detail): config mode inline|shadow|prefetch + rollback.

Integration acceptance gates (REQ-05-28/31/29; AC-05-28a/b/c, AC-05-29a,
AC-05-31a/b) on top of the ALREADY ACCEPTED C5/C6a/C7 foundation — these tests
add the missing end-to-end rows, they do NOT re-assert the foundation units:

1. AC-05-28b — full rollback: prefetch (+ B layout on) -> inline + legacy
   layout on a safe cycle transition = exactly ONE legitimate
   layout_format_migration rebuild, synchronous retrieval restored, old-cycle
   sent_keys/seed_keys/overrides immutable, previously sent prompts not
   retroactively changed.
2. AC-05-28c — static hint once: enabling the memory-access hint changes the
   prefix exactly ONCE (the enabling turn); every later turn carries the SAME
   static hint block once (no per-turn churn).
3. AC-05-31b — disable future-effect: off after prefetch with a live pending
   packet + pending heavy job: the job is cooperatively cancelled
   (coordinator.request_cancel), the pending packet never attaches (no consult
   under off, generation CAS never advances), the already-committed durable
   override/history stay intact, manual retrieval/forget safety preserved.
4. AC-05-28a/58a — golden combo: explicit mode_text=inline (+ voice keys at
   legacy defaults) with the B layout ON is byte-identical to the G2 baseline
   1be1b97 tail_on run (fixture NOT rebuilt).
5. REQ-05-58c/AC-05-31a — prefetch attach applies VALID refs only: a missing
   ref drops out (PARTIAL), only the resolved ref is materialized/committed/
   rendered; candidate refs create no canonical row of their own.

Native entry points (DummyHost -> select_context -> sawtooth.select), NOT pure
helper tests. Offline synthetic only: heavy inference stays disabled, the
coordinator here uses the same injected MOCK authorities as test_c3 (an
offline proxy for the C10 wiring, no live claim).
"""
import json
import sqlite3

import pytest

# Foundation harnesses (accepted suites): reuse their helpers, never reimplement.
from test_c3_coordinator import (
    MockCompletionVerifier,
    MockDispatchAuthority,
    MockReadinessAuthority,
    _scope,
)
from test_c5_config import FIXTURE, _assert_capture_same, run_golden_scenario
from test_c7_apply import (
    PROF,
    _admit_committed,
    _big_user,
    _bind_next,
    _gen_rows,
    _host,
    _prefetch_traces,
    _records,
    _seed_event,
    _shutdown,
    _spy_gather,
    _tc,
)
from weftctx_plugin.weftctx.prepare_attach import AttachStatus, prepare

from weftctx.coordinator import HeavyCoordinator
from weftctx.sawtooth import SAWTOOTH_HINT, LayoutFormat

SID = "saw"
WINDOW = 20_000


@pytest.fixture
def cleanup():
    hosts = []

    def add(*hs):
        hosts.extend(hs)

    yield add
    _shutdown(*hosts)


class _Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _turn(chat, host, clock, i, words=20):
    """One user turn + assistant reply; returns the sent prompt."""
    chat.append(_big_user(i, words=words))
    clock.t += 30.0
    sent = host.call(list(chat))
    chat.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * 20})
    return sent


def _system_msgs(sent):
    return [m for m in sent if isinstance(m, dict) and m.get("role") == "system"]


# --- raw store probes (cycle identity must survive engine restarts) ------------------

def _cycle_row(db, cid):
    c = sqlite3.connect(str(db))
    try:
        row = c.execute("SELECT progress_json, snapshot_json FROM assembly_state "
                        "WHERE session_id=? AND cycle_id=?", (SID, cid)).fetchone()
    finally:
        c.close()
    prog = json.loads(row[0]) if row and row[0] else {}
    snap = json.loads(row[1]) if row and row[1] else {}
    return (tuple(prog.get("sent_keys") or []), tuple(snap.get("seed_keys") or []),
            int(snap.get("layout_format") or 0))


def _override_fingerprint(db, cid):
    """{message_key: sha256(canonical(message))} for a cycle — key+hash identity."""
    import hashlib
    c = sqlite3.connect(str(db))
    try:
        rows = c.execute("SELECT message_key, message_json FROM message_overrides "
                         "WHERE session_id=? AND cycle_id=?", (SID, cid)).fetchall()
    finally:
        c.close()
    return {k: hashlib.sha256(json.dumps(json.loads(m), sort_keys=True,
                                         ensure_ascii=False).encode()).hexdigest()[:20]
            for k, m in rows}


# --- 1. AC-05-28b: full rollback prefetch -> inline + legacy layout -------------------

def test_c8_rollback_prefetch_to_inline_legacy_layout_one_migration(cleanup, tmp_path):
    """Prefetch (+ B layout ON) rolls back to inline + legacy layout on a safe
    cycle transition (restart): EXACTLY ONE legitimate layout_format_migration
    rebuild, synchronous retrieval restored, old-cycle identity (sent_keys/
    seed_keys/overrides) immutable, previously sent prompts not rewritten."""
    db = tmp_path / "c8_rb.db"
    clock = _Clock()
    host = _host(db, clock, context_prepare_mode_text="prefetch",
                 layout_tail_state=True)
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy_a = _spy_gather(host.engine)
    chat = []
    sent_a = [_turn(chat, host, clock, 0, words=800), _turn(chat, host, clock, 1)]
    # prefetch phase: no synchronous heavy gather anywhere
    assert spy_a == []
    row_a = host.engine.store.load_latest_assembly_cycle(SID)
    cid_a = row_a["cycle_id"]
    assert row_a["snapshot"]["layout_format"] == int(LayoutFormat.TAIL_STATE_V1)
    keys_a = _cycle_row(db, cid_a)
    ovr_a = _override_fingerprint(db, cid_a)
    snapshot_a = [json.dumps(p, ensure_ascii=False, sort_keys=True) for p in sent_a]
    _shutdown(host)

    # rollback: inline + legacy layout, same DB/session -> safe cycle transition
    host2 = _host(db, clock, context_prepare_mode_text="inline",
                  layout_tail_state=False)
    cleanup(host2)
    host2.engine._trusted_turn_context = _tc()
    spy_b = _spy_gather(host2.engine)
    sent_b = _turn(chat, host2, clock, 2)

    # exactly ONE legitimate migration rebuild on the transition (OLD layout now)
    recs = [r for r in _records(host2.engine) if r.get("kind") == "call"]
    mig = [r for r in recs if r.get("call_mode") == "sawtooth_rebuild"
           and r.get("reason") == "layout_format_migration"]
    assert len(mig) == 1, f"expected exactly one layout_format_migration, got {len(mig)}"
    assert mig[0].get("detail", {}).get("from") == int(LayoutFormat.TAIL_STATE_V1)
    assert mig[0].get("detail", {}).get("to") == int(LayoutFormat.OLD)
    # synchronous retrieval restored (exact legacy behavior)
    assert len(spy_b) >= 1
    # new cycle on the legacy layout; old cycle history preserved, not rewritten
    row_b = host2.engine.store.load_latest_assembly_cycle(SID)
    cid_b = row_b["cycle_id"]
    assert cid_b > cid_a
    assert row_b["snapshot"]["layout_format"] == int(LayoutFormat.OLD)
    keys_b, ovr_b = _cycle_row(db, cid_a), _override_fingerprint(db, cid_a)
    assert keys_b == keys_a, "old-cycle sent_keys/seed_keys must be immutable"
    assert ovr_b == ovr_a, "old-cycle override identity must be immutable"
    assert keys_b[2] == int(LayoutFormat.TAIL_STATE_V1)  # epoch marker stays in history
    # previously sent prompts are NOT retroactively changed
    assert [json.dumps(p, ensure_ascii=False, sort_keys=True) for p in sent_a] == snapshot_a
    assert sent_b  # the rollback transition produced a real prompt


# --- 2. AC-05-28c: static hint changes the prefix once, not every turn -----------------

def test_c8_static_hint_enabled_changes_prefix_once(cleanup, tmp_path):
    """With memory_access_hint_enabled=False the hint is absent; enabling it
    changes the system prefix ONCE (at the next legitimate rebuild) — every
    later turn carries the SAME static hint block exactly once (no per-turn
    churn, no duplication). The sawtooth assembly injects SAWTOOTH_HINT into
    the system message at _rebuild (sawtooth.py:861); the reuse turns then
    keep the identical frozen block. Activation is observable only through
    the assembled prefix (fixed here as evidence)."""
    clock = _Clock()
    host = _host(tmp_path / "c8_hint.db", clock, memory_access_hint_enabled=False)
    cleanup(host)
    chat = []
    # turn 0: rebuild with the hint DISABLED -> prefix without the hint block
    sent_off = [_turn(chat, host, clock, 0, words=800), _turn(chat, host, clock, 1)]
    for prompt in sent_off:
        assert all("[MEMORY ACCESS]" not in m.get("content", "")
                   for m in _system_msgs(prompt))

    # activation: the config flip is the ONE event that may change the prefix
    host.engine.config._config["memory_access_hint_enabled"] = True
    assert host.engine.config.get("memory_access_hint_enabled") is True
    # the next legitimate rebuild carries the hint; the following reuse turn
    # keeps the SAME static block (2500 words force the rebuild overflow)
    sent_on = [_turn(chat, host, clock, 2, words=2500), _turn(chat, host, clock, 3)]

    hints = []
    for prompt in sent_on:
        sys_msgs = _system_msgs(prompt)
        assert len(sys_msgs) == 1
        content = sys_msgs[0]["content"]
        # the static hint block appears exactly once per assembled prefix
        assert content.count("[MEMORY ACCESS]") == 1
        assert SAWTOOTH_HINT in content
        hints.append(content[content.index("[MEMORY ACCESS]"):])
    # the hint is STATIC across turns: identical block, no per-turn drift
    assert hints[0] == hints[1]


# --- 3. AC-05-31b: disable future-effect with pending job + pending packet -------------

def test_c8_disable_after_prefetch_pending_discarded_overrides_kept(cleanup, tmp_path):
    """Off AFTER a prefetch attach (rollback future-effect / cache only):
    the pending heavy job is cooperatively cancelled (request_cancel), the
    pending packet is discarded (never consulted, generation CAS never
    advances), the already-committed durable override + history are INTACT
    (not cleaned for 'traces'), sent prompts are not retroactively changed,
    and manual retrieval (forget-safety-adjacent memory path) keeps working."""
    clock = _Clock()
    host = _host(tmp_path / "c8_disable.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    _seed_event(store, SID, "ev1", "MEMORY-MARKER-EV1 durable content")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1", "score": 0.9}],
                     "hint", limit=5)
    live, res = _bind_next(host, gate, packet)          # bound, consult NOT yet run
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet               # pending packet on the engine

    # a pending heavy job through the REAL coordinator (mock authorities =
    # offline proxy, exactly like the C3 suite; no live/heavy claim).
    # registered_scope requires the canonical root to EXIST beforehand.
    (tmp_path / "coord").mkdir()
    coord = HeavyCoordinator(_scope(tmp_path / "coord"),
                             readiness=MockReadinessAuthority(),
                             verifier=MockCompletionVerifier(),
                             dispatch=MockDispatchAuthority())
    job = coord.admit("text", profile_id=PROF)
    assert job.allowed

    chat = []
    sent_on = _turn(chat, host, clock, 0, words=800)    # rebuild consult -> confirmed commit
    traces_on = _prefetch_traces(host.engine)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in traces_on)
    joined_on = json.dumps(sent_on, ensure_ascii=False)
    assert "MEMORY-MARKER-EV1" in joined_on             # rendered after the commit
    rows_before = _gen_rows(store)
    assert [r[0] for r in rows_before] == [res.generation]
    snapshot_on = json.dumps(sent_on, ensure_ascii=False, sort_keys=True)

    # ---- DISABLE: future-effect only (cache-only rollback) ----
    host.engine.config._config["context_prepare_mode_text"] = "off"
    # pending job cancelled cooperatively (flag; no preemption, no global kill)
    assert coord.request_cancel(job.job_id) is True
    assert coord.request_cancel(job.job_id) is False    # idempotent
    assert coord.cancel_requested(job.job_id) is True
    # a NEW packet prepared meanwhile is pending but must never attach
    src2 = _tc(uid="u_next", ordinal=live.admission_ordinal + 1,
               pred=live.durable_uid, prefix_keys=live.prefix_keys + ("k2",))
    packet2 = prepare(src2, [{"event_id": "ev1", "message_key": "mk1b"}], "hint", limit=5)
    host.engine._prepared_packet = packet2
    host.engine._trusted_turn_context = _tc(uid="u_off", ordinal=src2.admission_ordinal + 1)
    spy = _spy_gather(host.engine)
    sent_off = _turn(chat, host, clock, 1)

    # no synchronous heavy gather and NO consult at all under off (suppression,
    # not a fallback): the pending packet is discarded, nothing attaches
    assert spy == []
    traces_off = _prefetch_traces(host.engine)
    assert len(traces_off) == len(traces_on)
    assert all(t.get("canonical_attached") is False for t in traces_off
               if t not in traces_on)
    # generation CAS never advances: exactly the one pre-disable commit, unchanged
    assert _gen_rows(store) == rows_before
    # sent durable override/history intact: the committed event and its
    # materialization are NOT cleaned; manual retrieval keeps answering
    assert store.fetch_events_by_ids(["ev1"])["ev1"]["content"].startswith("MEMORY-MARKER")
    assert isinstance(host.engine.tools.handle_tool_call(
        "recall_recent", {"turns": 1}, SID), str)
    # previously sent prompts NOT retroactively changed
    assert json.dumps(sent_on, ensure_ascii=False, sort_keys=True) == snapshot_on
    # the pending packet2 was NEVER attached: its ref never enters any prompt.
    # (The pre-commit override CONTENT may keep rendering — that is the durable
    # materialization AC-05-31b preserves, not a new attach.)
    joined_off = json.dumps(sent_off, ensure_ascii=False)
    assert "mk1b" not in joined_off


# --- 4. AC-05-28a/58a: golden inline byte-for-byte, B-on combo -------------------------

def test_c8_golden_explicit_inline_b_on_matches_baseline(tmp_path):
    """Explicit legacy config (mode_text=inline, voice keys at legacy defaults)
    with the B layout ON is byte-identical to the G2 baseline 1be1b97 tail_on
    run — the accepted C5 golden method, extended to the inline+B-on combo.
    The fixture is NOT rebuilt; an honest diff means the gate does not hold."""
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert data["baseline_commit"].startswith("1be1b97"), data["baseline_commit"]
    result = run_golden_scenario(
        tmp_path / "inline_b_on", tail_state=True,
        extra_values={"context_prepare_mode_text": "inline",
                      "context_prepare_mode_voice": "off",
                      "context_prepare_voice_enabled": False})
    _assert_capture_same(data["runs"]["tail_on"], result, "golden explicit inline B-on")


# --- 5. REQ-05-58c/AC-05-31a: prefetch attach applies valid refs only ------------------

def test_c8_prefetch_attach_valid_refs_only(cleanup, tmp_path):
    """Explicit C-8 evidence row: with a ready packet holding one VALID and one
    MISSING (revoked/deleted) ref, the confirmed attach materializes/commits/
    renders ONLY the resolved valid ref; the invalid ref drops out silently and
    candidate refs create NO canonical row of their own (refs-only, ephemeral
    render; REQ-05-58c "prefetch attach только валидных refs")."""
    clock = _Clock()
    host = _host(tmp_path / "c8_refs.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    _seed_event(store, SID, "ev1", "MEMORY-MARKER-EV1 valid ref")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1", "score": 0.9},
                           {"event_id": "ev-gone", "message_key": "mk2"}],
                     "hint", limit=5)
    # at admission bind both refs are well-formed ids -> FULL; the store-level
    # resolution (C7 apply) is what drops the invalid ref
    live, res = _bind_next(host, gate, packet, status=AttachStatus.FULL)
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    chat = []
    sent = _turn(chat, host, clock, 0, words=800)
    traces = _prefetch_traces(host.engine)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in traces)
    # exactly one durable commit; ONLY the valid ref is materialized
    rows = _gen_rows(store)
    assert len(rows) == 1 and rows[0][0] == res.generation
    override = json.loads(rows[0][4])
    assert [r["event_id"] for r in override["refs"]] == ["ev1"]
    # refs-only: the candidate created no canonical event row of its own;
    # the missing ref was never in the store and stays out
    assert len(store.fetch_events_by_ids(["ev1"])) == 1
    assert store.fetch_events_by_ids(["ev-gone"]) == {}
    joined = json.dumps(sent, ensure_ascii=False)
    assert "MEMORY-MARKER-EV1" in joined          # valid ref rendered
    assert "ev-gone" not in joined and "mk2" not in joined