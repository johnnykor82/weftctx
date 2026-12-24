"""SPEC-WEFTCTX-05 C2: durable admission gate lifecycle tests (pure, store-free).

Rewritten for the new admission.py contract (safety review r1 edges). Covers:
A. admit -- 1:1 ordinal/UID CAS (fresh base at ANY ordinal, seeded +1 successor),
   predecessor validation, retry-metadata stability, ordinal/UID conflicts;
B. complete -- terminal immutable outcome, only COMMITTED advances the head,
   idempotent repeat, conflicting outcome denied, head non-regression;
C. mark_prepared -- ONLY the confirmed committed head (matching UID), once;
D. attach_at_admission -- opportunity freeze at the INITIAL admission, packet
   fingerprint binding, controlled same result on retry, replacement/absent
   rejection, initial fail consumes the opportunity, source == actual committed head;
E. restart roundtrip, corrupt snapshot fail-closed, bounded state with preserved
   monotonic counter and UID-reuse index;
F. retry-path bounded authority revalidation (Astra #12 follow-up): rights/route/
   model/anchor/prefix/policy/metadata/fingerprint/terminal/timeout -> fail-closed
   DENY; initial fail always reused (never FULL); positive control idempotent.
"""
import copy

import pytest

from weftctx.admission import (
    ADVANCING_OUTCOMES, OPPORTUNITY_ATTACHED, OPPORTUNITY_FROZEN,
    AdmissionGate, TurnOutcome, attach_at_admission,
)
from weftctx.prepare_attach import (
    REVISION_UNKNOWN, AttachStatus, PolicyConfig, PreparedPacket, SourceMode, TurnContext,
    _packet_fingerprint, next_generation_id, prepare,
)

SID = "c2-session"


# --- helpers ---------------------------------------------------------------------------

def _gate(**over):
    base = dict(profile_id="prof-1", host_scope="gui", session_id=SID)
    base.update(over)
    return AdmissionGate(**base)


def _ctx(uid, ordinal, predecessor_uid, turn_id=None, **over):
    base = dict(profile_id="prof-1", host_scope="gui", session_id=SID,
                durable_uid=uid, predecessor_uid=predecessor_uid,
                admission_ordinal=ordinal, source_mode=SourceMode.EXPLICIT_TEXT,
                cycle_id=7, anchor_key="anchor-1", prefix_keys=("k1", "k2"),
                model="qwen4", route="xhigh", acl_revision=3, forget_revision=2,
                watermark_high=1000, watermark_low=500, hard_max=2000,
                turn_id=turn_id or f"turn-{ordinal}")
    base.update(over)
    return TurnContext(**base)


def _config(**over):
    base = dict(voice_enabled=False, mode_text="prefetch", mode_voice="off")
    base.update(over)
    return PolicyConfig(**base)


def _events(n=3):
    return [{"event_id": f"ev{i}", "message_key": f"mk{i}"} for i in range(n)]


def _packet(src, events=None):
    if events is None:
        events = _events()
    return prepare(src, events, "hint", limit=10, now=0.0)


def _partial_packet(src=None):
    """Ready packet with one missing ref -> PARTIAL attach."""
    return _packet(src or _src5(), events=[
        {"event_id": "ev0", "message_key": "mk0"},
        {"message_key": "mkX"},          # missing -> PARTIAL
        {"event_id": "ev2", "message_key": "mk2"}])


def _admit(gate, uid, ordinal, predecessor_uid=None, **over):
    turn_id = over.pop("turn_id", f"turn-{ordinal}")
    source_mode = over.pop("source_mode", SourceMode.EXPLICIT_TEXT)
    return gate.admit(uid=uid, ordinal=ordinal, predecessor_uid=predecessor_uid,
                      turn_id=turn_id, source_mode=source_mode, **over)


def _attach(gate, packet, live, config=None, budget=200, op_start=0.0, op_now=0.001):
    return attach_at_admission(gate, packet, live, config or _config(), [],
                               budget, op_start, op_now)


def _committed_gate_n():
    """Gate with committed head (5, uid-N): turn N admitted + COMMITTED."""
    gate = _gate()
    assert _admit(gate, "uid-N", 5).admitted
    assert gate.complete(5, TurnOutcome.COMMITTED)
    assert gate.committed_head() == (5, "uid-N")
    return gate


def _live6():
    """Successor live turn N+1 (ordinal 6, distinct UID, predecessor uid-N)."""
    return _ctx("uid-N1", 6, "uid-N")


def _src5():
    """Source ctx of the committed N (ordinal 5, uid-N) a ready packet is prepared against."""
    return _ctx("uid-N", 5, "uid-P")


# --- A. admit: 1:1 ordinal/UID + metadata stability -------------------------------------

def test_fresh_gate_accepts_first_observed_ordinal_not_assumed_zero():
    gate = _gate()
    d = _admit(gate, "uid-A", 5)                      # ANY ordinal, not 0
    assert d.admitted and d.reason == "admitted"
    assert gate.last_ordinal == 5
    assert gate.is_admitted(5) and gate.record(5) is d.record
    d = _admit(gate, "uid-B", 4)                      # below the base -> stale
    assert not d.admitted and d.reason == "ordinal_not_successor"
    d = _admit(gate, "uid-B", 7)                      # gap -> not a successor
    assert not d.admitted and d.reason == "ordinal_not_successor"
    d = _admit(gate, "uid-B", 6, predecessor_uid="uid-A")
    assert d.admitted


def test_seeded_gate_requires_strict_successor():
    gate = _gate(last_ordinal=10)
    d = _admit(gate, "uid-A", 9)                      # N-1
    assert not d.admitted and d.reason == "ordinal_not_successor"
    d = _admit(gate, "uid-A", 12)                     # N+2 (gap)
    assert not d.admitted and d.reason == "ordinal_not_successor"
    d = _admit(gate, "uid-A", 11)                     # N+1 -> ok
    assert d.admitted


def test_absolute_offset_seeded_gate():
    gate = _gate(last_ordinal=1000)                   # absolute host offset, never 0-based
    d = _admit(gate, "uid-A", 1001)
    assert d.admitted
    assert gate.last_ordinal == 1001


def test_uid_reused_on_new_ordinal_rejected():
    gate = _gate()
    assert _admit(gate, "uid-A", 5).admitted
    d = _admit(gate, "uid-A", 6, predecessor_uid="uid-A")
    assert not d.admitted and d.reason == "uid_reused_different_ordinal"
    assert not gate.is_admitted(6)


def test_wrong_predecessor_rejected_then_correct_admitted():
    gate = _gate()
    assert _admit(gate, "uid-A", 5).admitted
    d = _admit(gate, "uid-B", 6, predecessor_uid="uid-OTHER")
    assert not d.admitted and d.reason == "wrong_predecessor"
    assert not gate.is_admitted(6)
    d = _admit(gate, "uid-B", 6, predecessor_uid="uid-A")
    assert d.admitted


def test_retry_same_ordinal_uid_same_metadata_is_idempotent():
    gate = _gate()
    d1 = _admit(gate, "uid-A", 5)
    assert d1.admitted
    before = d1.record.to_dict()
    d2 = _admit(gate, "uid-A", 5)                     # retry, metadata identical
    assert not d2.admitted and d2.reason == "already_admitted"
    assert d2.record.to_dict() == before              # record NOT changed, no re-freeze


@pytest.mark.parametrize("over", [
    {"turn_id": "turn-drift"},
    {"source_mode": SourceMode.VOICE},
    {"predecessor_uid": "pred-X"},
])
def test_retry_metadata_drift_rejected(over):
    gate = _gate()
    assert _admit(gate, "uid-A", 5, predecessor_uid="pred-0").admitted
    before = gate.record(5).to_dict()
    kw = {"predecessor_uid": "pred-0"}
    kw.update(over)
    d = _admit(gate, "uid-A", 5, **kw)
    assert not d.admitted and d.reason == "retry_metadata_mismatch"
    assert gate.record(5).to_dict() == before         # drift never mutates the record


def test_same_ordinal_different_uid_conflict():
    gate = _gate()
    assert _admit(gate, "uid-A", 5).admitted
    d = _admit(gate, "uid-B", 5)
    assert not d.admitted and d.reason == "ordinal_uid_conflict"
    assert gate.record(5).uid == "uid-A"


# --- B. complete: terminal immutable + head non-regression -------------------------------

def test_only_committed_advances_head_others_occupy_ordinal():
    assert ADVANCING_OUTCOMES == frozenset({TurnOutcome.COMMITTED})
    gate = _gate()
    for o in range(1, 6):
        pred = f"uid-{o - 1}" if o > 1 else None
        assert _admit(gate, f"uid-{o}", o, predecessor_uid=pred).admitted
    outcomes = {1: TurnOutcome.COMMITTED, 2: TurnOutcome.FAILED,
                3: TurnOutcome.INTERRUPTED, 4: TurnOutcome.CANCELLED,
                5: TurnOutcome.UNKNOWN}
    for o, oc in outcomes.items():
        assert gate.complete(o, oc)                   # every outcome occupies its ordinal
    assert gate.committed_head() == (1, "uid-1")      # only COMMITTED advanced the head
    for o in range(1, 6):
        assert gate.is_admitted(o) and gate.record(o).outcome is outcomes[o]


def test_complete_repeat_same_idempotent_conflict_denied():
    gate = _gate()
    assert _admit(gate, "uid-A", 1).admitted
    assert _admit(gate, "uid-B", 2, predecessor_uid="uid-A").admitted
    assert gate.complete(1, TurnOutcome.FAILED)
    assert gate.complete(1, TurnOutcome.FAILED)         # same outcome -> idempotent True
    assert not gate.complete(1, TurnOutcome.COMMITTED)  # failed->committed cannot fake a job
    assert gate.committed_head() is None                # head not moved by the fake
    assert gate.complete(2, TurnOutcome.COMMITTED)
    assert gate.committed_head() == (2, "uid-B")
    assert not gate.complete(2, TurnOutcome.FAILED)     # committed->failed cannot erase
    assert gate.committed_head() == (2, "uid-B")


def test_late_complete_never_regresses_head():
    gate = _gate()
    for o in range(1, 6):
        pred = f"uid-{o - 1}" if o > 1 else None
        assert _admit(gate, f"uid-{o}", o, predecessor_uid=pred).admitted
    assert gate.complete(5, TurnOutcome.COMMITTED)
    assert gate.committed_head() == (5, "uid-5")
    assert gate.complete(3, TurnOutcome.COMMITTED)      # old late completion
    assert gate.committed_head() == (5, "uid-5")        # head stays at 5 (non-regression)
    assert not gate.complete(99, TurnOutcome.COMMITTED)  # unknown ordinal -> False


# --- C. mark_prepared: only the confirmed committed head, once ---------------------------

def test_mark_prepared_committed_head_once():
    gate = _committed_gate_n()
    assert gate.mark_prepared(5, "fp-5") is True
    assert gate.mark_prepared(5, "fp-5") is False           # once only
    assert gate.mark_prepared(5, "fp-5", uid="uid-N") is False


def test_mark_prepared_no_job_for_noncommitted_failed_cancelled_interrupted_unknown():
    gate = _gate()
    for o in range(1, 5):
        pred = f"uid-{o - 1}" if o > 1 else None
        assert _admit(gate, f"uid-{o}", o, predecessor_uid=pred).admitted
    assert gate.complete(1, TurnOutcome.FAILED)
    assert gate.complete(2, TurnOutcome.CANCELLED)
    assert gate.complete(3, TurnOutcome.INTERRUPTED)
    assert gate.complete(4, TurnOutcome.UNKNOWN)
    assert gate.committed_head() is None
    for o in (1, 2, 3, 4, 99):
        assert gate.mark_prepared(o, "fp") is False         # no committed head -> no job
    # after a real commit only the head (with matching UID) gets a job
    # (ordinals 1-4 are terminal already; commit a fresh ordinal 5)
    assert _admit(gate, "uid-5", 5, predecessor_uid="uid-4").admitted
    assert gate.complete(5, TurnOutcome.COMMITTED)
    assert gate.committed_head() == (5, "uid-5")
    assert gate.mark_prepared(1, "fp") is False             # noncommitted ordinal -> no job
    assert gate.mark_prepared(4, "fp") is False             # unknown-outcome ordinal -> no job
    assert gate.mark_prepared(5, "fp", uid="uid-OTHER") is False   # UID mismatch -> no job
    assert gate.mark_prepared(5, "fp", uid="uid-5") is True
    # stale ordinal once the head moved forward
    assert _admit(gate, "uid-6", 6, predecessor_uid="uid-5").admitted
    assert gate.complete(6, TurnOutcome.COMMITTED)
    assert gate.committed_head() == (6, "uid-6")
    assert gate.mark_prepared(5, "fp2") is False            # stale ordinal -> no job


# --- D. attach_at_admission: freeze + binding --------------------------------------------

@pytest.mark.parametrize("over", [
    {"profile_id": "prof-2"},
    {"host_scope": "cli"},
    {"session_id": "other-session"},
])
def test_cross_profile_session_scope_rejected(over):
    gate = _committed_gate_n()
    live = _ctx("uid-X", 6, "uid-N", **over)
    res = _attach(gate, None, live)
    assert res.status is AttachStatus.NONE and res.reason == "cross_profile_session_scope"
    assert not gate.is_admitted(6)                  # wiring error: no admission happened


def test_happy_path_ready_packet_binds_and_attaches():
    gate = _committed_gate_n()
    live = _live6()
    pkt = _packet(_src5())
    res = _attach(gate, pkt, live)
    assert res.status is AttachStatus.FULL and res.reason == "ok"
    assert res.bound_uid == "uid-N1"
    assert res.attached_refs == ("ev0", "ev1", "ev2")
    assert gate.opportunity(6) == OPPORTUNITY_ATTACHED
    rec = gate.record(6)
    assert rec.bound is not None
    assert rec.bound.source_fingerprint == _packet_fingerprint(pkt)
    assert rec.bound.bound_uid == "uid-N1"
    assert rec.bound.generation == next_generation_id(SID, live.turn_id, 7)
    assert rec.bound.attached_refs == ("ev0", "ev1", "ev2")


def test_partial_packet_binds_validated_subset():
    gate = _committed_gate_n()
    pkt = _packet(_src5(), events=[{"event_id": "ev0", "message_key": "mk0"},
                                   {"message_key": "mkX"},          # missing -> PARTIAL
                                   {"event_id": "ev2", "message_key": "mk2"}])
    res = _attach(gate, pkt, _live6())
    assert res.status is AttachStatus.PARTIAL
    assert res.attached_refs == ("ev0", "ev2")
    assert gate.record(6).bound.attached_refs == ("ev0", "ev2")


def test_absent_packet_frozen_then_late_packet_never_attached():
    gate = _committed_gate_n()
    live = _live6()
    r1 = _attach(gate, None, live)                  # packet=None is supported (no fake packet)
    assert r1.status is AttachStatus.TAIL_ONLY
    assert r1.reason == "admission_absent_packet_tail_only"
    assert gate.opportunity(6) == OPPORTUNITY_FROZEN
    assert gate.record(6).bound is None
    # a LATE ready packet at the same ordinal/UID -> tail-only, never attached
    r2 = _attach(gate, _packet(_src5()), live)
    assert r2.status is AttachStatus.TAIL_ONLY
    assert r2.reason == "admission_frozen_late_tail_only"
    assert gate.record(6).bound is None


@pytest.mark.parametrize("kind", ["heavy_not_done", "empty_refs"])
def test_not_ready_packet_frozen_late_packet_tail_only(kind):
    gate = _committed_gate_n()
    live = _live6()
    src = _src5()
    if kind == "heavy_not_done":
        pkt = _packet(src, events=[])               # heavy_done False
    else:
        base = _packet(src, events=[])
        pkt = PreparedPacket(source=base.source, refs=(), heavy_done=True, created_at=0.0)
    r1 = _attach(gate, pkt, live)
    assert r1.status is AttachStatus.TAIL_ONLY
    assert r1.reason == "prepare_not_ready_frozen_tail_only"
    assert gate.opportunity(6) == OPPORTUNITY_FROZEN
    assert gate.record(6).bound is None
    # a late READY packet -> tail-only, never attached
    r2 = _attach(gate, _packet(src), live)
    assert r2.status is AttachStatus.TAIL_ONLY
    assert r2.reason == "admission_frozen_late_tail_only"


@pytest.mark.parametrize("kind", ["head_none", "stale_ordinal", "wrong_uid"])
def test_ready_packet_source_must_match_actual_committed_head(kind):
    if kind == "head_none":
        gate = _gate()
        assert _admit(gate, "uid-N", 5).admitted    # admitted but NOT committed -> head None
        src = _ctx("uid-N", 5, "uid-P")
    else:
        gate = _committed_gate_n()
        src = _ctx("uid-N", 4, "uid-P") if kind == "stale_ordinal" else _ctx("uid-OTHER", 5, "uid-P")
    res = _attach(gate, _packet(src), _live6())
    assert res.status is AttachStatus.NONE
    assert res.reason == "source_not_committed_head"
    assert gate.opportunity(6) == OPPORTUNITY_FROZEN   # frozen; the opportunity is consumed
    assert gate.record(6).bound is None


def test_bound_packet_retry_same_result_replacement_and_absent_rejected():
    gate = _committed_gate_n()
    live = _live6()
    pkt = _packet(_src5())
    r1 = _attach(gate, pkt, live)
    assert r1.status is AttachStatus.FULL
    # SAME packet -> the SAME controlled result (idempotent, no replay)
    r2 = _attach(gate, pkt, live)
    assert (r2.status, r2.reason, r2.attached_refs, r2.generation, r2.bound_uid) == \
           (r1.status, r1.reason, r1.attached_refs, r1.generation, r1.bound_uid)
    assert r2.override is None
    # DIFFERENT packet -> replacement rejected
    other = _packet(_src5(), events=[{"event_id": "evX", "message_key": "mkX"}])
    r3 = _attach(gate, other, live)
    assert r3.status is AttachStatus.NONE and r3.reason == "packet_replaced_or_stale"
    # absent packet at a bound ordinal -> rejected
    r4 = _attach(gate, None, live)
    assert r4.status is AttachStatus.NONE and r4.reason == "packet_absent_but_bound"
    # the binding never changes
    assert gate.record(6).bound.source_fingerprint == _packet_fingerprint(pkt)


def test_initial_fail_consumes_opportunity():
    gate = _committed_gate_n()
    live = _live6()
    pkt = _packet(_src5())
    cfg = _config(mode_text="inline")               # policy off -> deterministic NONE in try_attach
    r1 = _attach(gate, pkt, live, cfg)
    assert r1.status is AttachStatus.NONE and r1.reason == "mode_inline"
    rec = gate.record(6)
    assert rec.opportunity == OPPORTUNITY_ATTACHED   # the decision is frozen WITH the fail bound
    assert rec.bound is not None and rec.bound.status == "none"
    # retry same packet -> the SAME fail, never re-run, never a new attachment
    r2 = _attach(gate, pkt, live, cfg)
    assert (r2.status, r2.reason, r2.generation) == (AttachStatus.NONE, "mode_inline", r1.generation)
    # a replacement is rejected: the failed decision is terminal for this ordinal
    other = _packet(_src5(), events=[{"event_id": "evX", "message_key": "mkX"}])
    r3 = _attach(gate, other, live, cfg)
    assert r3.status is AttachStatus.NONE and r3.reason == "packet_replaced_or_stale"


def test_retry_metadata_drift_and_uid_conflict_at_attach():
    gate = _committed_gate_n()
    live = _live6()
    r1 = _attach(gate, None, live)                  # frozen at the initial admission
    assert r1.reason == "admission_absent_packet_tail_only"
    # metadata drift (different turn_id) under a retry
    r2 = _attach(gate, None, _ctx("uid-N1", 6, "uid-N", turn_id="turn-drift"))
    assert r2.status is AttachStatus.NONE and r2.reason == "retry_metadata_mismatch"
    # different uid at the same ordinal
    r3 = _attach(gate, None, _ctx("uid-OTHER", 6, "uid-N"))
    assert r3.status is AttachStatus.NONE and r3.reason == "ordinal_uid_conflict"


# --- E. restart / serializable + bounded state --------------------------------------------

def test_roundtrip_preserves_full_state_and_rules():
    gate = _committed_gate_n()
    live = _live6()
    pkt = _packet(_src5())
    res = _attach(gate, pkt, live)                  # binds at ordinal 6
    assert res.status is AttachStatus.FULL
    assert gate.mark_prepared(5, "fp-head5") is True
    assert gate.complete(6, TurnOutcome.COMMITTED)  # head -> (6, uid-N1)
    assert _admit(gate, "uid-N2", 7, predecessor_uid="uid-N1").admitted
    snap = gate.to_dict()

    gate2 = AdmissionGate.from_dict(copy.deepcopy(snap))
    # full state restored: head, counter, records with bound/outcome, prepared, seen_uids
    assert gate2.committed_head() == (6, "uid-N1")
    assert gate2.last_ordinal == 7
    rec6 = gate2.record(6)
    assert rec6 is not None and rec6.outcome is TurnOutcome.COMMITTED
    assert rec6.bound is not None
    assert rec6.bound.source_fingerprint == _packet_fingerprint(pkt)
    assert rec6.bound.generation == res.generation
    assert rec6.bound.bound_uid == "uid-N1"
    assert rec6.bound.attached_refs == ("ev0", "ev1", "ev2")
    assert gate2.opportunity(6) == OPPORTUNITY_ATTACHED
    assert gate2.to_dict()["prepared"] == {"5": "fp-head5"}
    assert set(gate2.to_dict()["seen_uids"]) == {"uid-N", "uid-N1", "uid-N2"}
    # rules still enforced after restore
    d = _admit(gate2, "uid-N1", 8, predecessor_uid="uid-N2")   # UID reuse rejected
    assert not d.admitted and d.reason == "uid_reused_different_ordinal"
    assert gate2.mark_prepared(5, "fp-again") is False          # prepared-once preserved
    r2 = _attach(gate2, pkt, live)       # retry at an ordinal with a terminal COMMITTED outcome
    assert r2.status is AttachStatus.NONE  # -> DENY (no attachable FULL); redelivery is receipt-only
    assert r2.reason == "retry_terminal_outcome_denied"


def test_corrupt_snapshot_fails_closed():
    base = _committed_gate_n().to_dict()

    def corrupt(mutate):
        d = copy.deepcopy(base)
        mutate(d)
        with pytest.raises(ValueError):
            AdmissionGate.from_dict(d)

    corrupt(lambda d: d.pop("profile_id"))
    corrupt(lambda d: d.pop("host_scope"))
    corrupt(lambda d: d.pop("session_id"))
    corrupt(lambda d: d.update(records="not-a-list"))
    corrupt(lambda d: d.update(prepared=[]))
    corrupt(lambda d: d.update(seen_uids="not-a-dict"))
    corrupt(lambda d: d["records"][0].pop("ordinal"))           # missing record key
    corrupt(lambda d: d["records"][0].update(source_mode="bogus"))   # bad enum
    corrupt(lambda d: d["records"][0].update(outcome="bogus"))       # bad enum
    corrupt(lambda d: d["records"][0].update(
        bound={"status": "bogus", "reason": "x", "source_fingerprint": "f"}))  # bad bound status
    corrupt(lambda d: d["records"][0].update(bound={"reason": "x"}))           # missing bound key


def test_bounded_state_prunes_but_preserves_counter_and_uids():
    gate = _gate(max_records=3)
    for o in range(1, 6):
        pred = f"uid-{o - 1}" if o > 1 else None
        assert _admit(gate, f"uid-{o}", o, predecessor_uid=pred).admitted
    assert gate.last_ordinal == 5                       # monotonic counter preserved
    assert [o for o in (1, 2, 3, 4, 5) if gate.is_admitted(o)] == [3, 4, 5]  # oldest pruned
    assert gate.record(1) is None
    # re-admit of a pruned ordinal -> stale (rejected by the +1 CAS)
    d = _admit(gate, "uid-X", 2)
    assert not d.admitted and d.reason == "ordinal_not_successor"
    # a pruned UID is still in seen_uids -> never silently reusable
    d = _admit(gate, "uid-2", 6, predecessor_uid="uid-5")
    assert not d.admitted and d.reason == "uid_reused_different_ordinal"


# --- F. attach_at_admission retry: bounded authority revalidation (Astra #12 follow-up) ----
# A saved BoundAttach is a saved candidate decision, NOT a re-render right: a retry of a
# successful (FULL/PARTIAL) bind revalidates the live authority and drops fail-closed on ANY
# change; an initial fail is always reused as-is; the fingerprint is correlation, not
# credential (rights are re-checked separately).

def _bind_success(gate, initial_status):
    """Initial FULL (or PARTIAL) bind at ordinal 6; returns (live, packet, result)."""
    live = _live6()
    pkt = _packet(_src5()) if initial_status == "full" else _partial_packet()
    r1 = _attach(gate, pkt, live)
    expected = AttachStatus.FULL if initial_status == "full" else AttachStatus.PARTIAL
    assert r1.status is expected and r1.reason == "ok"
    return live, pkt, r1


@pytest.mark.parametrize("initial_status", ["full", "partial"])
@pytest.mark.parametrize("over,expected_reason", [
    ({"acl_revision": 4}, "retry_rights_changed_fail_closed"),        # advance
    ({"acl_revision": 2}, "retry_rights_changed_fail_closed"),        # revert
    ({"forget_revision": 3}, "retry_rights_changed_fail_closed"),
    ({"acl_revision": REVISION_UNKNOWN}, "retry_rights_invalid_fail_closed"),
    ({"forget_revision": REVISION_UNKNOWN}, "retry_rights_invalid_fail_closed"),
])
def test_retry_after_rights_change_denied(initial_status, over, expected_reason):
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, initial_status)
    # retry with the SAME UID but changed live rights (advance / revert / unknown)
    retry_live = _ctx("uid-N1", 6, "uid-N", **over)
    assert retry_live.durable_uid == gate.record(6).uid          # same UID (not a conflict)
    r2 = _attach(gate, pkt, retry_live)
    assert r2.status is AttachStatus.NONE                        # never an attachable FULL
    assert r2.reason == expected_reason


@pytest.mark.parametrize("initial_status", ["full", "partial"])
@pytest.mark.parametrize("outcome", [TurnOutcome.CANCELLED, TurnOutcome.FAILED,
                                     TurnOutcome.INTERRUPTED, TurnOutcome.UNKNOWN])
def test_retry_after_intervenant_terminal_outcome_denied(initial_status, outcome):
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, initial_status)
    assert gate.complete(6, outcome)              # intervenient terminal completion/cancel
    snap_after_terminal = gate.to_dict()
    r2 = _attach(gate, pkt, live)
    assert r2.status is AttachStatus.NONE         # DENY, no new dispatch
    assert r2.reason == "retry_terminal_outcome_denied"
    assert gate.to_dict() == snap_after_terminal  # the retry itself changes nothing


def test_retry_after_own_committed_denied():
    # ANY terminal outcome -- including the turn's OWN durable COMMITTED success -- denies a
    # retry: no attachable FULL, no new render/dispatch. Redelivery of the old result is a
    # separate receipt/read-only path (ANSWER-1 priority #2), not an attach_at_admission result.
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, "full")
    assert gate.complete(6, TurnOutcome.COMMITTED)
    assert gate.committed_head() == (6, "uid-N1")
    snap_after_terminal = gate.to_dict()
    r2 = _attach(gate, pkt, live)
    assert r2.status is AttachStatus.NONE         # DENY, never an attachable FULL
    assert r2.reason == "retry_terminal_outcome_denied"
    assert r2.generation is None and r2.attached_refs == ()   # no refs, no CAS generation
    assert gate.committed_head() == (6, "uid-N1")  # head not regressed
    assert gate.to_dict() == snap_after_terminal   # the retry itself changes nothing


def test_initial_tail_only_fail_retry_never_full():
    gate = _committed_gate_n()
    live = _live6()
    # all refs missing -> try_attach TAIL_ONLY all_refs_missing_tail_only (bound as a fail)
    pkt = _packet(_src5(), events=[{"message_key": "mkX"}, {"message_key": "mkY"}])
    r1 = _attach(gate, pkt, live)
    assert r1.status is AttachStatus.TAIL_ONLY and r1.reason == "all_refs_missing_tail_only"
    rec = gate.record(6)
    assert rec.opportunity == OPPORTUNITY_ATTACHED       # the decision is frozen WITH the fail
    assert rec.bound is not None and rec.bound.status == "tail_only"
    assert rec.bound.authority is None                   # a fail binds no revalidation authority
    # retry -> the SAME fail reused, never FULL, no new opportunity
    r2 = _attach(gate, pkt, live)
    assert r2.status is AttachStatus.TAIL_ONLY           # never FULL
    assert (r2.reason, r2.attached_refs) == (r1.reason, r1.attached_refs)
    # even with changed rights the fail is reused as-is (initial fail is ALWAYS the same fail)
    r3 = _attach(gate, pkt, _ctx("uid-N1", 6, "uid-N", acl_revision=9))
    assert r3.status is AttachStatus.TAIL_ONLY and r3.reason == r1.reason
    assert gate.opportunity(6) == OPPORTUNITY_ATTACHED   # no new opportunity
    assert gate.last_ordinal == 6                        # no new admission/dispatch


@pytest.mark.parametrize("over", [
    {"model": "qwen5"},                       # model changed
    {"route": "low"},                         # route changed
    {"anchor_key": "anchor-2"},               # anchor changed
    {"cycle_id": 8},                          # cycle changed
    {"prefix_keys": ("k1", "k2", "k3")},      # prefix extended
    {"prefix_keys": ("k9", "k2")},            # prefix rewritten
])
def test_retry_after_authority_change_denied(over):
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, "full")
    r2 = _attach(gate, pkt, _ctx("uid-N1", 6, "uid-N", **over))
    assert r2.status is AttachStatus.NONE
    assert r2.reason == "retry_authority_changed"


def test_retry_after_policy_change_denied():
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, "full")
    # policy flipped off between the initial bind and the retry
    r2 = _attach(gate, pkt, live, _config(mode_text="inline"))
    assert r2.status is AttachStatus.NONE
    assert r2.reason == "retry_policy_changed"


@pytest.mark.parametrize("over", [
    {"turn_id": "turn-drift"},                     # metadata drift
    {"source_mode": SourceMode.VOICE},             # source mode change
    {"predecessor_uid": "pred-X"},                 # predecessor drift
])
def test_retry_metadata_or_source_drift_on_success_bound_denied(over):
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, "full")
    kw = {"predecessor_uid": "uid-N"}
    kw.update(over)
    r2 = _attach(gate, pkt, _ctx("uid-N1", 6, **kw))
    assert r2.status is AttachStatus.NONE
    assert r2.reason == "retry_metadata_mismatch"


def test_retry_different_uid_on_success_bound_denied():
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, "full")
    r2 = _attach(gate, pkt, _ctx("uid-OTHER", 6, "uid-N"))
    assert r2.status is AttachStatus.NONE and r2.reason == "ordinal_uid_conflict"


def test_retry_exact_fingerprint_differs_denied():
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, "full")
    # same event IDs but a different canonical ref identity (message_key): the exact
    # fingerprint covers ref identity, NOT only event IDs
    same_ids_other_key = _packet(_src5(), events=[
        {"event_id": "ev0", "message_key": "mk0-CHANGED"},
        {"event_id": "ev1", "message_key": "mk1"},
        {"event_id": "ev2", "message_key": "mk2"}])
    assert _packet_fingerprint(same_ids_other_key) == _packet_fingerprint(pkt)  # C1 fp equal
    r2 = _attach(gate, same_ids_other_key, live)
    assert r2.status is AttachStatus.NONE and r2.reason == "packet_replaced_or_stale"
    # same event IDs + keys but different ref meta (retrieval revision/score)
    same_key_other_meta = _packet(_src5(), events=[
        {"event_id": "ev0", "message_key": "mk0", "score": "0.9"},
        {"event_id": "ev1", "message_key": "mk1"},
        {"event_id": "ev2", "message_key": "mk2"}])
    r3 = _attach(gate, same_key_other_meta, live)
    assert r3.status is AttachStatus.NONE and r3.reason == "packet_replaced_or_stale"
    # packet prepared against a source with a different ACL revision: the exact fingerprint
    # covers canonical source REVISION (the C1 fingerprint does not)
    other_rev_packet = _packet(_ctx("uid-N", 5, "uid-P", acl_revision=9))
    assert _packet_fingerprint(other_rev_packet) == _packet_fingerprint(pkt)    # C1 fp equal
    r4 = _attach(gate, other_rev_packet, live)
    assert r4.status is AttachStatus.NONE and r4.reason == "packet_replaced_or_stale"


@pytest.mark.parametrize("budget,op_now", [
    (200, 1.0),        # 1000ms elapsed > 200ms budget -> timeout
    (0, 0.001),        # non-positive budget -> fail closed
])
def test_retry_timeout_denied(budget, op_now):
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, "full")
    r2 = _attach(gate, pkt, live, budget=budget, op_now=op_now)
    assert r2.status is AttachStatus.NONE
    assert r2.reason == "retry_deadline_exceeded"


@pytest.mark.parametrize("initial_status", ["full", "partial"])
def test_retry_positive_control_idempotent_no_side_effects(initial_status):
    # unchanged authority + same fingerprint + no terminal + no timeout ->
    # the SAME controlled result; head not regressed; no new dispatch side effects
    gate = _committed_gate_n()
    live, pkt, r1 = _bind_success(gate, initial_status)
    head_before = gate.committed_head()
    snap_before = gate.to_dict()
    r2 = _attach(gate, pkt, live)
    assert (r2.status, r2.reason, r2.attached_refs, r2.generation, r2.bound_uid) == \
           (r1.status, r1.reason, r1.attached_refs, r1.generation, r1.bound_uid)
    assert r2.override is None
    assert gate.committed_head() == head_before        # no head regression
    assert gate.to_dict() == snap_before               # no mutation: no new dispatch


def test_corrupt_bound_authority_fails_closed():
    gate = _committed_gate_n()
    res = _attach(gate, _packet(_src5()), _live6())    # FULL bound with authority
    assert res.status is AttachStatus.FULL
    base = gate.to_dict()

    def bound(d):
        return d["records"][-1]["bound"]               # ordinal 6 = the last record

    def corrupt(mutate):
        d = copy.deepcopy(base)
        mutate(d)
        with pytest.raises(ValueError):
            AdmissionGate.from_dict(d)

    corrupt(lambda d: bound(d).pop("authority"))            # FULL bound without authority
    corrupt(lambda d: bound(d).pop("exact_fingerprint"))    # missing exact fingerprint
    corrupt(lambda d: bound(d)["authority"].pop("acl_revision"))
    corrupt(lambda d: bound(d)["authority"].update(acl_revision=-1))    # invalid revision
    corrupt(lambda d: bound(d)["authority"].update(acl_revision=True))   # bool is not a rev
    corrupt(lambda d: bound(d)["authority"].update(prefix_keys="k1"))    # bad prefix type