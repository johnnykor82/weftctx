"""SPEC-WEFTCTX-05 C7: durable admission / freeze / bound / generation CAS tests.

Store-backed admission (native entry points for the admission parts): the store is
the authoritative atomic CAS (freeze+bind in ONE BEGIN IMMEDIATE transaction),
``StoreBackedGate`` keeps the pure decision gate in sync, and state survives a
store reopen (restart). Covers AC-05-33a (batched ref read, ONE query),
AC-05-33b (missing id -> partial, never an error), AC-05-33c (fail closed on
revision), AC-05-33d (generation/revision atomic with materialization; retry/
resume re-check), AC-05-24b (prepare/attach race: a stale generation never
applies), and the late-attach freeze moment (AC-05-54a: the opportunity is
frozen at the INITIAL admission).
"""
import dataclasses
import json
import sqlite3
import time

import pytest

from weftctx.admission import (
    OPPORTUNITY_ATTACHED, OPPORTUNITY_FROZEN, StoreBackedGate, TurnOutcome,
    attach_at_admission,
)
from weftctx.prepare_attach import (
    REVISION_UNKNOWN, AttachStatus, PolicyConfig, SourceMode, TurnContext,
    next_generation_id, prepare,
)
from weftctx.store import ContextStore

SID = "c7-session"
PROF, SCOPE = "prof-1", "gui"


# --- helpers ---------------------------------------------------------------------------

def _store(tmp_path, name="c7.db"):
    return ContextStore(str(tmp_path / name), embedding_dim=8)


def _gate(store):
    return StoreBackedGate.restore(store, profile_id=PROF, host_scope=SCOPE, session_id=SID)


def _ctx(uid, ordinal, predecessor_uid, turn_id=None, **over):
    base = dict(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                durable_uid=uid, predecessor_uid=predecessor_uid,
                admission_ordinal=ordinal, source_mode=SourceMode.EXPLICIT_TEXT,
                cycle_id=7, anchor_key="anchor-1", prefix_keys=("k1", "k2"),
                model="qwen4", route="xhigh", acl_revision=3, forget_revision=2,
                watermark_high=1000, watermark_low=500, hard_max=2000,
                turn_id=turn_id or f"turn-{ordinal}")
    base.update(over)
    return TurnContext(**base)


def _config():
    return PolicyConfig(mode_text="prefetch")


def _packet(src, events=None):
    if events is None:
        events = [{"event_id": f"ev{i}", "message_key": f"mk{i}"} for i in range(3)]
    return prepare(src, events, "hint", limit=10, now=0.0)


def _committed_head(store, gate):
    """Admit + COMMITTED ordinal 1 (uid u0) so a packet has a real head."""
    assert gate.admit(uid="u0", ordinal=1, predecessor_uid=None, turn_id="turn-1",
                      source_mode=SourceMode.EXPLICIT_TEXT).admitted
    assert gate.complete(1, TurnOutcome.COMMITTED)
    return gate.committed_head()


def _successor(tc):
    """A live TurnContext that is the immediate successor of ``tc`` (claim-valid)."""
    return _ctx(uid="u_next", ordinal=tc.admission_ordinal + 1,
                predecessor_uid=tc.durable_uid,
                turn_id=f"turn-{tc.admission_ordinal + 1}",
                prefix_keys=tc.prefix_keys + ("k3",))


def _gen_rows(store):
    conn = sqlite3.connect(store.db_path)
    try:
        return conn.execute("SELECT generation_id, override_json FROM admission_generations").fetchall()
    finally:
        conn.close()


# --- AC-05-33a: batched ref read -- ONE query, never N per-id --------------------------

def test_ac33a_fetch_events_by_ids_single_batched_query(tmp_path, monkeypatch):
    store = _store(tmp_path)
    for i in range(40):
        store.add_event("s", "seg_s_1", "user_message", "user", f"content {i}",
                        event_id=f"e{i}")
    statements = []
    orig = ContextStore._get_connection

    def patched(self, load_vec=False):
        conn = orig(self, load_vec)
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(ContextStore, "_get_connection", patched)
    statements.clear()
    got = store.fetch_events_by_ids([f"e{i}" for i in range(40)] + ["ghost"])
    monkeypatch.undo()
    # 40 ids + 1 ghost resolve with EXACTLY ONE statement (a single IN-query),
    # never 41 per-id SELECTs; the missing id is absent, not an error (33b)
    assert len(got) == 40 and "ghost" not in got
    assert got["e7"]["content"] == "content 7"
    assert len(statements) == 1
    assert statements[0].strip().upper().startswith("SELECT") and " IN (" in statements[0]
    # empty input touches no query at all
    assert store.fetch_events_by_ids([]) == {}


# --- atomic freeze+bind / admission CAS -------------------------------------------------

def test_admit_turn_atomic_freeze_and_bind(tmp_path):
    store = _store(tmp_path)
    bound = {"status": "full", "reason": "ok", "generation": "g1", "bound_uid": "u1",
             "attached_refs": ["ev0"], "source_fingerprint": "fp", "exact_fingerprint": "xfp",
             "authority": {"acl_revision": 3, "forget_revision": 2, "model": "m", "route": "r",
                           "anchor_key": "a", "cycle_id": 1, "prefix_keys": [],
                           "policy_reason": "mode_prefetch"}}
    ok, reason = store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                  ordinal=1, uid="u1", predecessor_uid=None, turn_id="t1",
                                  source_mode="explicit_text", opportunity=OPPORTUNITY_ATTACHED,
                                  bound=bound)
    assert (ok, reason) == (True, "admitted")
    snap = store.load_admission_state(profile_id=PROF, host_scope=SCOPE, session_id=SID)
    # freeze (opportunity) and bind (the decision) are ONE row from ONE transaction:
    # a restart can never observe the admit without its bound
    assert snap["records"][0]["opportunity"] == OPPORTUNITY_ATTACHED
    assert snap["records"][0]["bound"]["generation"] == "g1"
    # a retry never re-freezes: the bound decision is immutable
    ok2, reason2 = store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                    ordinal=1, uid="u1", predecessor_uid=None, turn_id="t1",
                                    source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN,
                                    bound=None)
    assert (ok2, reason2) == (False, "already_admitted")
    snap2 = store.load_admission_state(profile_id=PROF, host_scope=SCOPE, session_id=SID)
    assert snap2["records"][0]["bound"]["generation"] == "g1"


def test_admission_cas_fail_closed(tmp_path):
    store = _store(tmp_path)
    _committed_head(store, _gate(store))
    # seeded gate: the next admission must be the strict +1 successor
    ok, reason = store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                  ordinal=5, uid="u5", predecessor_uid="u0", turn_id="t5",
                                  source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN)
    assert (ok, reason) == (False, "ordinal_not_successor")
    # wrong predecessor
    ok, reason = store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                  ordinal=2, uid="u2", predecessor_uid="uX", turn_id="t2",
                                  source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN)
    assert (ok, reason) == (False, "wrong_predecessor")
    # a different UID at the same ordinal, and a UID reuse at another ordinal
    assert store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                            ordinal=2, uid="u2", predecessor_uid="u0", turn_id="t2",
                            source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN) == (True, "admitted")
    assert store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                            ordinal=2, uid="uOther", predecessor_uid="u0", turn_id="t2",
                            source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN) == (False, "ordinal_uid_conflict")
    assert store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                            ordinal=3, uid="u2", predecessor_uid="u2", turn_id="t3",
                            source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN) == (False, "uid_reused_different_ordinal")
    # retry metadata drift is denied; a clean retry is idempotent
    assert store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                            ordinal=3, uid="u3", predecessor_uid="u2", turn_id="tX",
                            source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN) == (True, "admitted")
    assert store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                            ordinal=3, uid="u3", predecessor_uid="u2", turn_id="drift",
                            source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN) == (False, "retry_metadata_mismatch")
    # the durable monotonic counter survives every rejected admission
    snap = store.load_admission_state(profile_id=PROF, host_scope=SCOPE, session_id=SID)
    assert snap["last_ordinal"] == 3


def test_complete_terminal_immutable_and_head(tmp_path):
    store = _store(tmp_path)
    gate = _gate(store)
    _committed_head(store, gate)
    assert store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                            ordinal=2, uid="u_next", predecessor_uid="u0", turn_id="t2",
                            source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN) == (True, "admitted")
    # a failed outcome occupies the ordinal without advancing the head
    assert gate.complete(2, TurnOutcome.CANCELLED)
    assert gate.committed_head() == (1, "u0")
    # terminal: same idempotent, conflicting denied, and the head never regresses
    assert gate.complete(2, TurnOutcome.CANCELLED)
    assert not gate.complete(2, TurnOutcome.COMMITTED)
    assert gate.committed_head() == (1, "u0")
    assert not gate.complete(99, TurnOutcome.COMMITTED)   # unknown ordinal


def test_mark_prepared_only_committed_head_once(tmp_path):
    store = _store(tmp_path)
    gate = _gate(store)
    _committed_head(store, gate)
    assert store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                            ordinal=2, uid="u_next", predecessor_uid="u0", turn_id="t2",
                            source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN) == (True, "admitted")
    assert not gate.mark_prepared(2, "fp")            # not the committed head -> no job
    assert gate.mark_prepared(1, "fp", uid="u0")     # the head, once
    assert not gate.mark_prepared(1, "fp", uid="u0")  # a second prepare is denied
    assert not gate.mark_prepared(1, "fp", uid="wrong")


# --- AC-05-33d / AC-05-24b: the generation CAS ------------------------------------------

def test_confirm_generation_fail_closed_matrix(tmp_path):
    store = _store(tmp_path)
    gate = _gate(store)
    _committed_head(store, gate)
    src = _ctx(uid="u0", ordinal=1, predecessor_uid=None)
    packet = _packet(src)
    live = _successor(src)
    res = attach_at_admission(gate, packet, live, _config(), [], 200, time.monotonic())
    assert res.status is AttachStatus.FULL and res.generation
    gen = res.generation
    ov = {"generation_id": gen, "refs": [{"event_id": "ev0"}]}

    def confirm(**over):
        kw = dict(profile_id=PROF, host_scope=SCOPE, session_id=SID, ordinal=2,
                  generation_id=gen, bound_uid="u_next", cycle_id=7, status="full",
                  override=ov, acl_revision=3, forget_revision=2)
        kw.update(over)
        return store.confirm_generation(**kw)

    # a stale generation (a DIFFERENT turn's CAS token) never applies (AC-05-24b)
    stale = next_generation_id(SID, "turn-2-drift", 7)
    assert confirm(generation_id=stale) == (False, "stale_generation")
    # an invalid revision fails closed BEFORE anything else commits
    assert confirm(acl_revision=REVISION_UNKNOWN) == (False, "revision_invalid")
    # a rights change after the bind is atomic with the materialization
    assert confirm(acl_revision=4) == (False, "revision_changed")
    # the confirmed commit; the retry of the SAME generation is idempotent --
    # no duplicate row (AC-05-33d retry/resume re-check)
    assert confirm() == (True, "committed")
    assert confirm() == (True, "already_committed")
    assert len(_gen_rows(store)) == 1
    # a DIFFERENT payload under the same generation is a conflict, never a rewrite
    assert confirm(override={"generation_id": gen, "refs": []}) == (False, "generation_conflict")
    # profiles/scopes/sessions never cross
    assert store.confirm_generation(profile_id="other", host_scope=SCOPE, session_id=SID,
                                    ordinal=2, generation_id=gen, bound_uid="u_next", cycle_id=7,
                                    status="full", override=ov, acl_revision=3,
                                    forget_revision=2) == (False, "not_admitted")
    loaded = store.load_generation(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                   generation_id=gen)
    assert loaded["override"] == ov and loaded["acl_revision"] == 3


def test_confirm_generation_not_admitted_and_frozen(tmp_path):
    store = _store(tmp_path)
    gate = _gate(store)
    _committed_head(store, gate)
    ov = {"generation_id": "gX", "refs": []}
    # no admission record for the ordinal -> a late attach has nothing to commit against
    assert store.confirm_generation(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                    ordinal=2, generation_id="gX", bound_uid="u", cycle_id=7,
                                    status="full", override=ov, acl_revision=3,
                                    forget_revision=2) == (False, "not_admitted")
    # the opportunity was FROZEN at the initial admission (absent packet) -> no commit
    assert store.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                            ordinal=2, uid="u_next", predecessor_uid="u0", turn_id="t2",
                            source_mode="explicit_text", opportunity=OPPORTUNITY_FROZEN) == (True, "admitted")
    assert store.confirm_generation(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                    ordinal=2, generation_id="gX", bound_uid="u", cycle_id=7,
                                    status="full", override=ov, acl_revision=3,
                                    forget_revision=2) == (False, "opportunity_frozen")
    assert _gen_rows(store) == []


def test_prepare_attach_race_two_gates_stale_generation_rejected(tmp_path):
    """AC-05-24b: the prepare/attach race. Two gate instances over the SAME store
    (process-restart / interleaving shape): the admission that lands first binds
    its generation; the competing admission at the same ordinal is rejected, and
    a commit carrying a STALE generation is refused -- only the bound generation
    ever materializes."""
    store = _store(tmp_path)
    gate_a = _gate(store)
    _committed_head(store, gate_a)
    src = _ctx(uid="u0", ordinal=1, predecessor_uid=None)
    packet = _packet(src)
    live_a = _successor(src)                                   # turn-2, binds gen(t2)
    res_a = attach_at_admission(gate_a, packet, live_a, _config(), [], 200, time.monotonic())
    assert res_a.status is AttachStatus.FULL
    # the competing gate (restored from the durable state) races the same ordinal
    gate_b = _gate(store)
    dec = gate_b.admit(uid="u_competitor", ordinal=2, predecessor_uid="u0",
                       turn_id="turn-2", source_mode=SourceMode.EXPLICIT_TEXT)
    assert not dec.admitted and dec.reason == "ordinal_uid_conflict"
    # a stale generation (a different turn id -> a different CAS token) never applies
    stale = next_generation_id(SID, "some-other-turn", 7)
    assert store.confirm_generation(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                    ordinal=2, generation_id=stale, bound_uid="u_competitor",
                                    cycle_id=7, status="full", override={"x": 1},
                                    acl_revision=3, forget_revision=2) == (False, "stale_generation")
    # the bound generation commits; its retry is idempotent
    ok, reason = store.confirm_generation(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                          ordinal=2, generation_id=res_a.generation,
                                          bound_uid="u_next", cycle_id=7, status="full",
                                          override={"generation_id": res_a.generation},
                                          acl_revision=3, forget_revision=2)
    assert (ok, reason) == (True, "committed")
    rows = _gen_rows(store)
    assert [r[0] for r in rows] == [res_a.generation]


# --- late attach: the freeze moment IS the admission (AC-05-54a) -------------------------

def test_late_attach_after_readiness_forbidden(tmp_path):
    """The opportunity is frozen at the INITIAL admission: a packet that becomes
    ready AFTER the admission is late -> tail-only, and even a hand-built commit
    against the frozen ordinal is refused (opportunity_frozen)."""
    store = _store(tmp_path)
    gate = _gate(store)
    _committed_head(store, gate)
    src = _ctx(uid="u0", ordinal=1, predecessor_uid=None)
    live = _successor(src)
    # the INITIAL admission happens with the packet ABSENT -> frozen
    res = attach_at_admission(gate, None, live, _config(), [], 200, time.monotonic())
    assert res.status is AttachStatus.TAIL_ONLY and res.reason == "admission_absent_packet_tail_only"
    # the packet is now ready -- but the ordinal is already admitted: LATE -> tail-only
    packet = _packet(src)
    late = attach_at_admission(gate, packet, live, _config(), [], 200, time.monotonic())
    assert late.status is AttachStatus.TAIL_ONLY and late.reason == "admission_frozen_late_tail_only"
    # a commit against the frozen opportunity fails closed -- no late canonical
    gen = next_generation_id(SID, live.turn_id, 7)
    assert store.confirm_generation(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                    ordinal=2, generation_id=gen, bound_uid="u_next", cycle_id=7,
                                    status="full", override={"generation_id": gen},
                                    acl_revision=3, forget_revision=2) == (False, "opportunity_frozen")
    assert _gen_rows(store) == []


# --- restart persistence (the restart-race the pure gate cannot guarantee) ---------------

def test_restart_persistence_admit_complete_prepare_attach(tmp_path):
    """admit -> complete -> mark_prepared -> REOPEN the store -> the state
    survives: the restored gate is seeded (strict +1 CAS), the committed head
    and the prepared marker are durable, and the admission-time attach + its
    retry revalidate against the PERSISTED bound decision."""
    db = str(tmp_path / "restart.db")
    store1 = ContextStore(db, embedding_dim=8)
    gate1 = StoreBackedGate.restore(store1, profile_id=PROF, host_scope=SCOPE, session_id=SID)
    _committed_head(store1, gate1)
    assert gate1.mark_prepared(1, "fp-u0", uid="u0")
    src = _ctx(uid="u0", ordinal=1, predecessor_uid=None)
    packet = _packet(src)
    live = _successor(src)
    res1 = attach_at_admission(gate1, packet, live, _config(), [], 200, time.monotonic())
    assert res1.status is AttachStatus.FULL
    # --- restart: a NEW store instance over the same database ---
    store2 = ContextStore(db, embedding_dim=8)
    gate2 = StoreBackedGate.restore(store2, profile_id=PROF, host_scope=SCOPE, session_id=SID)
    assert gate2.committed_head() == (1, "u0")           # the durable head survived
    assert gate2.record(1) is not None and gate2.record(1).uid == "u0"
    assert gate2.record(2).bound.generation == res1.generation   # the frozen bind survived
    # the seeded counter: the starting ordinal is NEVER assumed -- +1 only
    ok, reason = store2.admit_turn(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                   ordinal=9, uid="u9", predecessor_uid="u_next",
                                   turn_id="t9", source_mode="explicit_text",
                                   opportunity=OPPORTUNITY_FROZEN)
    assert (ok, reason) == (False, "ordinal_not_successor")
    # the retry of the admitted turn revalidates against the persisted bind and
    # returns the SAME controlled result (idempotent, no new dispatch)
    res2 = attach_at_admission(gate2, packet, live, _config(), [], 200, time.monotonic())
    assert res2.status is AttachStatus.FULL and res2.generation == res1.generation
    # the durable confirmed commit survives the restart too (resume re-check)
    assert store2.confirm_generation(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                     ordinal=2, generation_id=res1.generation,
                                     bound_uid="u_next", cycle_id=7, status="full",
                                     override={"generation_id": res1.generation},
                                     acl_revision=3, forget_revision=2) == (True, "committed")
    assert store2.load_generation(profile_id=PROF, host_scope=SCOPE, session_id=SID,
                                  generation_id=res1.generation) is not None


def test_restart_retry_rights_change_fail_closed(tmp_path):
    """A retry after a rights change drops fail-closed even across a restart:
    the persisted authority snapshot is re-checked against the live context."""
    db = str(tmp_path / "rights.db")
    store1 = ContextStore(db, embedding_dim=8)
    gate1 = StoreBackedGate.restore(store1, profile_id=PROF, host_scope=SCOPE, session_id=SID)
    _committed_head(store1, gate1)
    src = _ctx(uid="u0", ordinal=1, predecessor_uid=None)
    packet = _packet(src)
    live = _successor(src)
    assert attach_at_admission(gate1, packet, live, _config(), [], 200, time.monotonic()).status is AttachStatus.FULL
    store2 = ContextStore(db, embedding_dim=8)
    gate2 = StoreBackedGate.restore(store2, profile_id=PROF, host_scope=SCOPE, session_id=SID)
    revoked = dataclasses.replace(live, acl_revision=4)   # an ACL change after the bind
    res = attach_at_admission(gate2, packet, revoked, _config(), [], 200, time.monotonic())
    assert res.status is AttachStatus.NONE and res.reason == "retry_rights_changed_fail_closed"


# --- AC-05-33b at the store level: missing ids drop out, never an error ------------------

def test_ac33b_missing_ids_drop_out_without_error(tmp_path):
    store = _store(tmp_path)
    store.add_event("s", "seg_s_1", "user_message", "user", "alpha", event_id="ev0")
    store.add_event("s", "seg_s_1", "user_message", "user", "gamma", event_id="ev2")
    got = store.fetch_events_by_ids(["ev0", "ev1", "ev2", "ev3"])
    assert set(got) == {"ev0", "ev2"}          # revoked/deleted ids are simply absent

# --- SPEC-WEFTCTX-11 REQ-11-01/04a (issue #7): database init is silent on stdout --------

def test_db_init_prints_nothing_on_stdout(tmp_path, capsys):
    """A fresh base and a reopen of the existing one both stay silent: the
    store must not write to stdout (the protocol channel of CLI tools)."""
    path = str(tmp_path / "silent.db")
    ContextStore(path, embedding_dim=8)      # fresh database
    ContextStore(path, embedding_dim=8)      # reopen of the existing one
    assert capsys.readouterr().out == ""
