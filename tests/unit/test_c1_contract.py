"""SPEC-WEFTCTX-05 C1: shared prepare->try_attach contract tests (pure, store-free).

Redesigned per Astra r1 review. Covers the B1 successor claim (N commit -> wait -> N+1
distinct-UID attach; N+2 stale; early-not-ready never late; intervening consumed), the B2
operation-duration deadline (packet age is NOT the deadline; budget cap B5), the B3 live
TurnContext authority (cross profile/session/scope/source, anchor/prefix/cycle/model/route,
ACL/forget revert/unknown fail-closed, policy from LIVE source_mode), the B4 plain-Enum
AttachStatus + validated-subset materialization + hint-hash meta, and gate-note-1 policy.
"""
import hashlib
import time
from dataclasses import FrozenInstanceError

import pytest

from weftctx.prepare_attach import (
    MAX_ATTACH_BUDGET_MS, REVISION_UNKNOWN,
    SourceMode, AssemblyMode, TurnContext, SourceSnapshot, CandidateRef, PreparedPacket,
    AttachStatus, ClaimResult, AttachResult, PolicyConfig, PolicyDecision,
    resolve_policy, next_generation_id, build_candidate_refs,
    claim_packet, materialize_override, prepare, try_attach,
)

SID = "c1-session"


def _src_ctx(**over):
    """Previous committed admission N (ordinal 5, uid-N)."""
    base = dict(profile_id="prof-1", host_scope="gui", session_id=SID,
                durable_uid="uid-N", predecessor_uid="uid-P", admission_ordinal=5,
                source_mode=SourceMode.EXPLICIT_TEXT, cycle_id=7, anchor_key="anchor-1",
                prefix_keys=("k1", "k2"), model="qwen4", route="xhigh",
                acl_revision=3, forget_revision=2, watermark_high=1000, watermark_low=500,
                hard_max=2000, turn_id="turn-N")
    base.update(over)
    return TurnContext(**base)


def _live_ctx(**over):
    """Newly admitted successor N+1 (ordinal 6, distinct uid, predecessor uid-N)."""
    base = dict(profile_id="prof-1", host_scope="gui", session_id=SID,
                durable_uid="uid-N1", predecessor_uid="uid-N", admission_ordinal=6,
                source_mode=SourceMode.EXPLICIT_TEXT, cycle_id=7, anchor_key="anchor-1",
                prefix_keys=("k1", "k2", "k3"), model="qwen4", route="xhigh",
                acl_revision=3, forget_revision=2, watermark_high=1000, watermark_low=500,
                hard_max=2000, turn_id="turn-N1")
    base.update(over)
    return TurnContext(**base)


def _config(**over):
    base = dict(mode_text="prefetch")
    base.update(over)
    return PolicyConfig(**base)


def _events(n=3):
    return [{"event_id": f"ev{i}", "message_key": f"mk{i}", "score": "0.9",
             "content": "SECRET_CONTENT_NOT_IN_REFS"} for i in range(n)]


def _packet(src=None, events=None, created=None):
    src = src or _src_ctx()
    if events is None:
        events = _events()
    if created is None:
        created = time.monotonic()
    return prepare(src, events, "hint", limit=10, now=created)


def _attach(pkt, live, config=None, budget=200, op_start=0.0, op_now=0.001):
    return try_attach(pkt, live, config or _config(), [], budget, op_start, op_now)


# --- parsing ---------------------------------------------------------------------------

def test_source_mode_parse():
    assert SourceMode.parse("explicit_text") is SourceMode.EXPLICIT_TEXT
    assert SourceMode.parse("  VOICE  ") is SourceMode.VOICE
    assert SourceMode.parse("garbage") is SourceMode.UNKNOWN
    assert SourceMode.parse(None) is SourceMode.UNKNOWN


def test_assembly_mode_parse():
    assert AssemblyMode.parse("prefetch") is AssemblyMode.PREFETCH
    assert AssemblyMode.parse("garbage") is None
    assert AssemblyMode.parse(None) is None


# --- TurnContext -----------------------------------------------------------------------

def test_turn_context_is_immutable():
    tc = _src_ctx()
    with pytest.raises(FrozenInstanceError):
        tc.durable_uid = "x"      # type: ignore[misc]


def test_turn_context_identity_changes_on_model_route():
    base = _src_ctx()
    assert base.identity() == _src_ctx().identity()
    assert base.identity() != _src_ctx(model="other").identity()
    assert base.identity() != _src_ctx(route="low").identity()


# --- B1: successor claim ---------------------------------------------------------------

def test_claim_success_binds_actual_uid_and_generation():
    pkt = _packet()
    live = _live_ctx()
    claim = claim_packet(pkt, live)
    assert claim.ok is True
    assert claim.bound_uid == "uid-N1"                       # actual new UID, not guessed
    assert claim.bound_generation == next_generation_id(SID, "turn-N1", 7)


def test_claim_ordinal_gap_is_not_immediate_successor():
    pkt = _packet()
    live = _live_ctx(admission_ordinal=7, predecessor_uid="uid-N1")   # N+2 (gap from 5)
    assert claim_packet(pkt, live).reason == "not_immediate_successor"


def test_claim_predecessor_mismatch_consumed():
    pkt = _packet()
    live = _live_ctx(predecessor_uid="uid-OTHER")            # intervening turn consumed it
    assert claim_packet(pkt, live).reason == "predecessor_mismatch"


@pytest.mark.parametrize("over,reason", [
    ({"profile_id": "prof-2"}, "cross_profile_session_scope"),
    ({"session_id": "other-sess"}, "cross_profile_session_scope"),
    ({"host_scope": "cli"}, "cross_profile_session_scope"),
    ({"source_mode": SourceMode.VOICE}, "source_mode_changed"),
    ({"prefix_keys": ("k1", "k9")}, "watermark_prefix_invalid"),   # rebuild/rewrite
    ({"anchor_key": "anchor-2"}, "anchor_changed"),
    ({"cycle_id": 8}, "cycle_changed"),
    ({"model": "other"}, "model_route_changed"),
    ({"route": "low"}, "model_route_changed"),
])
def test_claim_negatives_fail_closed(over, reason):
    pkt = _packet()
    assert claim_packet(pkt, _live_ctx(**over)).reason == reason


def test_realistic_n_commit_wait_n1_distinct_uid_attach():
    # N committed (ordinal 5, uid-N); prepare against N. User pauses; N+1 admitted with a
    # DISTINCT uid (ordinal 6, predecessor uid-N). The ready packet claims + attaches.
    src = _src_ctx()
    pkt = _packet(src=src)
    live = _live_ctx()
    assert live.durable_uid != src.durable_uid                # distinct UID, not guessed
    res = _attach(pkt, live)
    assert res.status is AttachStatus.FULL
    assert res.bound_uid == "uid-N1"
    assert res.generation == next_generation_id(SID, "turn-N1", 7)
    assert res.attached_refs == ("ev0", "ev1", "ev2")


def test_retry_same_uid_is_idempotent():
    pkt = _packet()
    live = _live_ctx()
    r1 = _attach(pkt, live)
    r2 = _attach(pkt, live)                                    # retry same admitted turn
    assert r1.status is r2.status is AttachStatus.FULL
    assert r1.generation == r2.generation                      # same CAS token, no replay


def test_n2_is_stale_never_late():
    pkt = _packet()
    live_n2 = _live_ctx(admission_ordinal=7, predecessor_uid="uid-N1")
    res = _attach(pkt, live_n2)
    assert res.status is AttachStatus.NONE
    assert res.reason == "not_immediate_successor"


def test_early_n1_not_ready_never_late():
    # packet heavy not done at N+1 admission -> degrade to tail-only, never wait / never late
    pkt = _packet(events=[])
    assert pkt.heavy_done is False
    res = _attach(pkt, _live_ctx())
    assert res.status is AttachStatus.TAIL_ONLY
    assert res.reason == "prepare_not_ready_tail_only"


# --- B2: deadline measures the OPERATION, not packet age -------------------------------

def test_packet_age_is_not_the_deadline():
    # packet prepared an HOUR ago still attaches within the bound (operation is instant)
    old = time.monotonic() - 3600
    pkt = _packet(created=old)
    res = _attach(pkt, _live_ctx(), op_start=100.0, op_now=100.001)   # 1ms operation
    assert res.status is AttachStatus.FULL


def test_expired_operation_tail_only_even_if_packet_fresh():
    pkt = _packet(created=time.monotonic())                    # fresh packet
    res = _attach(pkt, _live_ctx(), budget=100, op_start=0.0, op_now=1.0)  # 1000ms operation
    assert res.status is AttachStatus.TAIL_ONLY
    assert res.reason == "deadline_exceeded_tail_only"


# --- B5: budget capped (no forged expansion) -------------------------------------------

def test_forged_large_budget_is_clamped():
    assert MAX_ATTACH_BUDGET_MS == 200
    # forged 10s budget cannot allow a 250ms operation
    res = _attach(_packet(), _live_ctx(), budget=10_000, op_start=0.0, op_now=0.25)
    assert res.status is AttachStatus.TAIL_ONLY
    # a small operation still passes under the clamp
    assert _attach(_packet(), _live_ctx(), budget=10_000, op_start=0.0, op_now=0.05).status is AttachStatus.FULL


def test_zero_budget_tail_only():
    assert _attach(_packet(), _live_ctx(), budget=0).status is AttachStatus.TAIL_ONLY


# --- B3: policy resolves from the LIVE source_mode (gate note 1) -----------------------

def test_policy_chat_voice_mode_true_forces_prefetch():
    # WEFTCTX-06 REQ-06-04.2 / AC-06-04: chat_voice_mode=True -> FORCED PREFETCH
    # regardless of the text configuration (mode_text=inline) ...
    pol = resolve_policy(SourceMode.EXPLICIT_TEXT, _config(mode_text="inline"), True)
    assert pol.mode is AssemblyMode.PREFETCH and pol.optional_allowed is True
    assert pol.reason == "chat_voice_forced_prefetch"
    # ... and regardless of the source mode (VOICE / UNKNOWN too)
    assert resolve_policy(SourceMode.VOICE, _config(mode_text="inline"), True).mode is AssemblyMode.PREFETCH
    assert resolve_policy(SourceMode.UNKNOWN, _config(mode_text="inline"), True).mode is AssemblyMode.PREFETCH


def test_policy_voice_without_chat_voice_mode_follows_mode_text():
    # config-first (owner decision 2026-12-27 16:27 MSK): source_mode=VOICE WITHOUT
    # chat_voice_mode=True follows mode_text like any other turn -- no separate
    # legacy-inline voice branch remains
    for cvm in (False, None):
        pol = resolve_policy(SourceMode.VOICE, _config(mode_text="prefetch"), cvm)
        assert pol.mode is AssemblyMode.PREFETCH and pol.optional_allowed is True
        pol = resolve_policy(SourceMode.VOICE, _config(mode_text="inline"), cvm)
        assert pol.mode is AssemblyMode.INLINE and pol.optional_allowed is False


def test_policy_text_and_unknown():
    assert resolve_policy(SourceMode.EXPLICIT_TEXT, _config(mode_text="prefetch")).optional_allowed
    assert not resolve_policy(SourceMode.EXPLICIT_TEXT, _config(mode_text="inline")).optional_allowed
    # config-first (owner decision 2026-12-27 16:27 MSK): UNKNOWN (and every other
    # source) resolves mode_text for cvm=False AND cvm=None (legacy host) alike ...
    pol = resolve_policy(SourceMode.UNKNOWN, _config(mode_text="prefetch"), False)
    assert pol.mode is AssemblyMode.PREFETCH and pol.optional_allowed is True
    assert pol.reason == "mode_prefetch"
    pol = resolve_policy(SourceMode.UNKNOWN, _config(mode_text="prefetch"), None)
    assert pol.mode is AssemblyMode.PREFETCH and pol.reason == "mode_prefetch"
    assert not resolve_policy(SourceMode.UNKNOWN, _config(mode_text="inline"), False).optional_allowed
    assert not resolve_policy(SourceMode.UNKNOWN, _config(mode_text="inline"), None).optional_allowed
    # chat_voice_mode=False keeps the exact text-configured behaviour
    assert resolve_policy(SourceMode.EXPLICIT_TEXT, _config(mode_text="prefetch"), False).optional_allowed
    assert not resolve_policy(SourceMode.EXPLICIT_TEXT, _config(mode_text="inline"), False).optional_allowed


def test_try_attach_policy_is_config_first():
    # config-first (owner decision 2026-12-27 16:27 MSK): the LIVE policy no longer
    # depends on source_mode -- VOICE live without chat_voice_mode follows mode_text
    # (here prefetch -> optional allowed, attach proceeds) ...
    src = _src_ctx(source_mode=SourceMode.VOICE)
    pkt = _packet(src=src)
    live = _live_ctx(source_mode=SourceMode.VOICE)
    res = _attach(pkt, live, config=_config())
    assert res.status is not AttachStatus.NONE and "voice_disabled" not in res.reason
    # ... inline config -> NONE with the policy reason (no optional attach)
    res = _attach(pkt, live, config=_config(mode_text="inline"))
    assert res.status is AttachStatus.NONE and res.reason == "mode_inline"


def test_try_attach_chat_voice_mode_forces_prefetch_despite_inline_text():
    # AC-06-04: live chat_voice_mode=True + mode_text=inline -> the LIVE policy
    # gate passes with PREFETCH (attach proceeds instead of NONE voice_disabled)
    pkt = _packet()
    live = _live_ctx(chat_voice_mode=True)
    res = _attach(pkt, live, config=_config(mode_text="inline"))
    assert res.status is AttachStatus.FULL


def test_shadow_never_canonical():
    res = _attach(_packet(), _live_ctx(), config=_config(mode_text="shadow"))
    assert res.status is AttachStatus.NONE and res.reason == "shadow_noncanonical_no_attach"


# --- B3: ACL/forget revisions fail closed ----------------------------------------------

@pytest.mark.parametrize("over,reason", [
    ({"acl_revision": 2}, "acl_forget_revision_changed_fail_closed"),        # revert
    ({"acl_revision": 4}, "acl_forget_revision_changed_fail_closed"),        # advance
    ({"forget_revision": 1}, "acl_forget_revision_changed_fail_closed"),
    ({"forget_revision": 3}, "acl_forget_revision_changed_fail_closed"),
    ({"acl_revision": REVISION_UNKNOWN}, "acl_forget_revision_invalid_fail_closed"),
    ({"forget_revision": REVISION_UNKNOWN}, "acl_forget_revision_invalid_fail_closed"),
    ({"acl_revision": None}, "acl_forget_revision_invalid_fail_closed"),      # None / type err
    ({"forget_revision": "3"}, "acl_forget_revision_invalid_fail_closed"),
])
def test_acl_forget_fail_closed(over, reason):
    # B(i): STRICT EQUALITY until C7 -- any change (advance OR revert) or invalid revision
    # (unknown / None / non-int) on the live side fails closed; no prevalidated FULL.
    res = _attach(_packet(), _live_ctx(**over))
    assert res.status is AttachStatus.NONE and res.reason == reason


def test_acl_forget_strict_equality_pass():
    # source == live revisions -> the gate passes (FULL); C7 adds ref-level rights revalidation
    res = _attach(_packet(), _live_ctx(acl_revision=3, forget_revision=2))
    assert res.status is AttachStatus.FULL


def test_source_revision_invalid_fail_closed():
    # an INVALID revision on the SOURCE (packet) side fails closed even if live is valid
    src = _src_ctx(acl_revision=REVISION_UNKNOWN)
    pkt = _packet(src=src)
    res = _attach(pkt, _live_ctx(acl_revision=3))
    assert res.status is AttachStatus.NONE and res.reason == "acl_forget_revision_invalid_fail_closed"


# --- refs-only + hint hash (B4) ---------------------------------------------------------

def test_build_candidate_refs_refonly_and_hint_hashed():
    refs = build_candidate_refs(_events(2), "my secret hint snippet", limit=10)
    for r in refs:
        assert "SECRET_CONTENT_NOT_IN_REFS" not in str(r.meta)
        assert "my secret hint snippet" not in str(r.meta)      # raw hint NEVER in meta
        assert any(k == "hint_sha" for k, _ in r.meta)          # hash only
    expected_sha = hashlib.sha256("my secret hint snippet".encode()).hexdigest()[:12]
    assert refs[0].meta[-1] == ("hint_sha", expected_sha)


def test_build_candidate_refs_missing_and_limit():
    refs = build_candidate_refs([{"message_key": "mk"}, {"event_id": "ev1"}], "", limit=10)
    assert refs[0].missing is True and refs[1].missing is False
    assert len(build_candidate_refs(_events(10), "", limit=3)) == 3


# --- B4: AttachStatus is a plain Enum (members not equal) ------------------------------

def test_attach_status_members_all_unequal():
    members = [AttachStatus.FULL, AttachStatus.PARTIAL, AttachStatus.TAIL_ONLY, AttachStatus.NONE]
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            assert a != b, f"{a} must not equal {b}"
    # the materialization guard must actually exclude NONE/TAIL_ONLY
    assert AttachStatus.NONE not in (AttachStatus.FULL, AttachStatus.PARTIAL)
    assert AttachStatus.TAIL_ONLY not in (AttachStatus.FULL, AttachStatus.PARTIAL)


# --- materialization: validated subset only --------------------------------------------

def test_materialize_only_on_pass():
    pkt = _packet()
    full = _attach(pkt, _live_ctx())
    ov = materialize_override(pkt, [], full)
    assert ov is not None and ov["status"] == "full"
    assert ov["generation_id"] == full.generation and ov["durable_uid"] == "uid-N1"
    assert len(ov["refs"]) == 3
    # NONE / TAIL_ONLY never produce a canonical override
    assert materialize_override(pkt, [], AttachResult(AttachStatus.NONE, "x")) is None
    assert materialize_override(pkt, [], AttachResult(AttachStatus.TAIL_ONLY, "x")) is None
    assert materialize_override(pkt, [], AttachResult(AttachStatus.FULL, "x", attached_refs=())) is None


def test_materialize_uses_validated_subset_not_all_refs():
    # one valid + one missing + one valid -> PARTIAL attaches only the 2 valid refs
    pkt = _packet(events=[{"event_id": "ev0", "message_key": "mk0"},
                          {"message_key": "mkX"},
                          {"event_id": "ev2", "message_key": "mk2"}])
    res = _attach(pkt, _live_ctx())
    assert res.status is AttachStatus.PARTIAL
    assert res.attached_refs == ("ev0", "ev2")
    ov = materialize_override(pkt, [], res)
    assert [r["event_id"] for r in ov["refs"]] == ["ev0", "ev2"]   # subset, not all 3


# --- B(i): materialize rejects forged / cross-packet / unbound results ------------------

def test_materialize_rejects_forged_result():
    # a hand-crafted FULL result WITHOUT the packet's source fingerprint is rejected
    pkt = _packet()
    forged = AttachResult(AttachStatus.FULL, "ok", attached_refs=("ev0",),
                          generation="g", bound_uid="uid-N1")   # no source_fingerprint
    assert materialize_override(pkt, [], forged) is None


def test_materialize_rejects_cross_packet_result():
    # a result stamped for a DIFFERENT packet (different refs -> different fingerprint)
    pkt_a = _packet()
    pkt_b = _packet(events=[{"event_id": "evX", "message_key": "mkX"}])
    res_b = _attach(pkt_b, _live_ctx())
    assert materialize_override(pkt_a, [], res_b) is None        # cross-packet -> rejected
    assert materialize_override(pkt_b, [], res_b) is not None    # its own packet -> works


def test_materialize_rejects_missing_binding():
    # FULL result with the correct fingerprint but no bound_uid/generation is rejected
    pkt = _packet()
    fp = _attach(pkt, _live_ctx()).source_fingerprint            # genuine fingerprint
    bad = AttachResult(AttachStatus.FULL, "ok", attached_refs=("ev0",),
                       source_fingerprint=fp)                    # no generation/bound_uid
    assert materialize_override(pkt, [], bad) is None


def test_all_refs_missing_tail_only():
    pkt = _packet(events=[{"message_key": "mkX"}, {"message_key": "mkY"}])
    res = _attach(pkt, _live_ctx())
    assert res.status is AttachStatus.TAIL_ONLY and res.reason == "all_refs_missing_tail_only"


def test_no_refs_none():
    res = _attach(_packet(events=[]), _live_ctx())
    # heavy_done False fires readiness first; with refs but empty -> no_refs path via FULL gate
    pkt = _packet(events=[])
    pkt_ready = PreparedPacket(source=pkt.source, refs=(), heavy_done=True, created_at=pkt.created_at)
    res2 = _attach(pkt_ready, _live_ctx())
    assert res2.status is AttachStatus.NONE and res2.reason == "no_refs"


# --- prepare / generation ---------------------------------------------------------------

def test_prepare_refonly_snapshot_no_future_uid():
    src = _src_ctx()
    pkt = _packet(src=src)
    assert isinstance(pkt.source, SourceSnapshot)
    assert pkt.source.source_uid == "uid-N" and pkt.source.source_ordinal == 5
    assert not hasattr(pkt, "generation_id")               # generation bound at claim, not here
    assert pkt.heavy_done is True
    with pytest.raises(FrozenInstanceError):
        pkt.source.source_uid = "x"      # type: ignore[misc]


def test_generation_id_deterministic_and_turn_scoped():
    assert next_generation_id(SID, "t", 7) == next_generation_id(SID, "t", 7)
    assert next_generation_id(SID, "t", 7) != next_generation_id(SID, "t2", 7)
    assert next_generation_id(SID, "t", 7) != next_generation_id(SID, "t", 8)


def test_failed_attach_never_mutates_and_inputs_frozen():
    pkt = _packet()
    res = _attach(pkt, _live_ctx(model="other"))
    assert res.override is None and res.status is AttachStatus.NONE
    assert pkt.source.model == "qwen4"                     # packet untouched